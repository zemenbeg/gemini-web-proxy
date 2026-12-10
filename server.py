from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any, Union
import json
import asyncio
import time
import re
import os
import hashlib
from pathlib import Path
from playwright.async_api import async_playwright, BrowserContext, Page
from markdownify import markdownify as md

app = FastAPI()

# Service profile
SERVICE_DIR = Path.home() / ".gemini-service"
PROFILE_DIR = SERVICE_DIR / "chrome-profile"
LOGIN_FLAG = SERVICE_DIR / "logged-in"

# Global state
context: BrowserContext = None
playwright_instance = None
is_ready = False
session_pages: Dict[str, Page] = {}
page_locks: Dict[str, asyncio.Lock] = {}
session_msg_count: Dict[str, int] = {}  # Track message count per session
# Fingerprints of messages already delivered to each web thread. Gemini's own
# thread keeps the history, so a continuation only needs the new turns - resending
# everything produced 200KB+ prompts that crashed the renderer (and thus opened a
# fresh chat on every turn).
session_history: Dict[str, List[str]] = {}
session_last_used: Dict[str, float] = {}
IDLE_SESSION_S = int(os.environ.get("GEMINI_IDLE_SESSION_S", "900"))

# Hard cap for a single Gemini call. send_to_gemini's internal poll loop can be
# bypassed entirely when a Playwright await wedges (never returns), which used to
# hold the session lock forever. This wait_for bounds the damage; on timeout the
# session page is discarded so the next request gets a fresh page.
CALL_TIMEOUT_S = int(os.environ.get("GEMINI_CALL_TIMEOUT", "120"))
# Chrome's renderer gives up when a single paste reaches a few hundred KB
# (observed: 274KB transcript -> target closed). Keep a ceiling and drop the
# oldest turns when a client insists on replaying its whole history.
MAX_PROMPT_KB = int(os.environ.get("GEMINI_MAX_PROMPT_KB", "160"))


def fit_messages(messages: List["Message"], tools, max_kb: int = None):
    """Trim the oldest non-system turns until the formatted prompt fits max_kb.

    Returns (messages_to_send, formatted_text, dropped_count).
    """
    limit = (max_kb or MAX_PROMPT_KB) * 1024
    text = format_conversation(messages, tools)
    if len(text) <= limit:
        return messages, text, 0

    sys_msgs = [m for m in messages if m.role == "system"]
    rest = [m for m in messages if m.role != "system"]
    budget = limit - len(format_conversation(sys_msgs, tools)) - 300
    kept = []
    for m in reversed(rest):
        size = len(format_conversation([m], None))
        if budget - size < 0:
            break
        kept.append(m)
        budget -= size
    kept.reverse()

    dropped = len(rest) - len(kept)
    note = Message(role="user", content=(
        f"[{dropped} earlier messages were omitted because they exceeded the "
        f"{max_kb}KB input limit for the Gemini web UI]"
    ))
    out = sys_msgs + [note] + kept
    return out, format_conversation(out, tools), dropped


def msg_fingerprint(msg: "Message") -> str:
    """Stable identity for one message: role + text content (+ tool call names)."""
    body = get_content_text(msg.content)
    if msg.tool_calls:
        body += "|" + "|".join(
            str((tc.get("function") or {}).get("name")) for tc in msg.tool_calls
        )
    if msg.name:
        body = f"{msg.name}:{body}"
    return hashlib.sha1(f"{msg.role}\x00{body}".encode()).hexdigest()


async def discard_session_page(session_id: str) -> None:
    """Drop a session's page/lock/count/history so the next request starts fresh."""
    page = session_pages.pop(session_id, None)
    page_locks.pop(session_id, None)
    session_msg_count.pop(session_id, None)
    session_history.pop(session_id, None)
    session_last_used.pop(session_id, None)
    if page:
        try:
            await asyncio.wait_for(page.close(), timeout=10)
        except Exception:
            pass


async def reap_idle_sessions(keep: str = None) -> None:
    """Close tabs for conversations that have not been used for a while.

    Every distinct conversation keeps its own web tab, so without this the
    browser accumulates tabs (and renderers) for the whole day.
    """
    now = time.time()
    for sid, last in list(session_last_used.items()):
        if sid == keep:
            continue
        if now - last > IDLE_SESSION_S and sid not in page_locks_held():
            print(f"  🧹 Closing idle session {sid} (idle {int(now-last)}s)", flush=True)
            await discard_session_page(sid)


def page_locks_held() -> set:
    return {sid for sid, lk in page_locks.items() if lk.locked()}


class Message(BaseModel):
    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    tool_calls: Optional[List[Dict]] = None


class FunctionDef(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict] = None


class Tool(BaseModel):
    type: str
    function: FunctionDef


class ChatRequest(BaseModel):
    model: Optional[str] = "00bx-gemini-web"
    messages: List[Message]
    stream: Optional[bool] = False
    timeout: Optional[int] = None
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Any] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None

def get_content_text(content: Any) -> str:
    """Helper to extract text from string or list content"""
    if not content:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join([
            c.get("text", "") 
            for c in content 
            if isinstance(c, dict) and c.get("type") == "text"
        ])
    return ""

async def check_logged_in(page: Page) -> bool:
    try:
        await asyncio.sleep(3)
        # rich-textarea exists even logged OUT (Gemini allows anonymous chat),
        # so require signed-in markers. Hrefs/testids are locale- and
        # overlay-proof; the text check is the last-resort catch-all.
        return await page.evaluate('''() => {
            if (!document.querySelector('rich-textarea')) return false;
            if (document.querySelector('[aria-label*="Google Account"]')) return true;
            const bad = document.querySelector(
                'a[href*="ServiceLogin"], [data-test-id="sidenav-error-action-link"]');
            if (bad) return false;
            const btns = [...document.querySelectorAll('a, button')];
            const signin = btns.find(b => /^sign in$/i.test((b.textContent || '').trim()));
            return !signin;
        }''')
    except Exception:
        return False


async def init_browser():
    global context, playwright_instance, is_ready
    
    SERVICE_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    
    first_time = not LOGIN_FLAG.exists()
    
    if first_time:
        print("\n" + "="*50)
        print("  FIRST TIME SETUP - Please log into Google")
        print("="*50 + "\n")
        confirmed = 0
    else:
        print("🚀 Starting service...")
    
    playwright_instance = await async_playwright().start()
    
    headless_args = [] if first_time else ["--headless=new"]
    
    context = await playwright_instance.chromium.launch_persistent_context(
        user_data_dir=str(PROFILE_DIR),
        headless=False,
        channel="chrome",
        args=[
            "--disable-blink-features=AutomationControlled",
            "--disable-extensions",
            *headless_args
        ],
        viewport={"width": 1280, "height": 900},
    )
    
    page = await context.new_page()
    await page.goto("https://gemini.google.com/app")
    
    if first_time:
        print("📌 Browser opened - please log into your Google account")
        print("   Waiting for login...\n")
        
        for i in range(150):
            if await check_logged_in(page):
                # Require two consecutive positives: a still-rendering logged-out
                # page can hide its "Sign in" buttons during the first seconds
                confirmed += 1
                if confirmed >= 2:
                    LOGIN_FLAG.write_text("ok")
                    print("\n✅ Login saved! Restarting in headless mode...\n")
                    await page.close()
                    await context.close()
                    await playwright_instance.stop()
                    return await init_browser()
            else:
                confirmed = 0
            await asyncio.sleep(8)
            if i % 5 == 0 and i > 0:
                print(f"   Still waiting... ({i*11}s, confirmed={confirmed})", flush=True)
        
        print("❌ Login timeout")
        return
    
    if not await check_logged_in(page):
        print("❌ Session expired - deleting profile, please restart")
        LOGIN_FLAG.unlink(missing_ok=True)
        return
    
    await page.close()
    is_ready = True
    print("✅ Service ready!")
    print("🎯 API: http://localhost:8080/v1/chat/completions\n")


async def get_or_create_session_page(session_id: str, start_new_chat: bool = False) -> Page:
    global session_pages, page_locks
    
    if session_id not in session_pages:
        print(f"  → New session: {session_id}")
        
        page = await context.new_page()
        await page.goto('https://gemini.google.com/app')
        await asyncio.sleep(2)
        
        await page.wait_for_selector('rich-textarea', timeout=15000)
        
        # Always start fresh for new session
        try:
            await dismiss_overlays(page)
            new_chat_btn = await page.query_selector('side-nav-action-button[data-test-id="new-chat-button"]')
            if new_chat_btn:
                try:
                    await new_chat_btn.click(timeout=3000)
                except Exception:
                    await page.evaluate('''() => {
                        const btn = document.querySelector('side-nav-action-button[data-test-id="new-chat-button"]');
                        if (btn) btn.click();
                    }''')
                await asyncio.sleep(1)
        except:
            pass
        
        await page.wait_for_selector('rich-textarea', timeout=10000)
        session_pages[session_id] = page
        # A brand-new tab has an empty Gemini thread: forget any history we
        # believed was delivered so the next request sends the full context.
        session_history.pop(session_id, None)
        page_locks[session_id] = asyncio.Lock()
        print(f"  ✓ Session {session_id} ready")
    else:
        # Check if page is still valid AND responsive (a wedged page passes the
        # URL check but hangs every later CDP call, deadlocking the session)
        try:
            await asyncio.wait_for(session_pages[session_id].evaluate('1 + 1'), timeout=8)
        except Exception as e:
            print(f"  ⚠️ Liveness probe failed for {session_id}: {type(e).__name__}: {str(e)[:100]} -> recreating page", flush=True)
            try:
                await asyncio.wait_for(session_pages[session_id].close(), timeout=10)
            except Exception:
                pass
            session_pages.pop(session_id, None)
            session_msg_count.pop(session_id, None)
            # NOTE: page_locks is intentionally kept - the caller may hold it,
            # and deleting it would let a concurrent request create a second
            # lock for the same session (two tabs racing on one thread).
            return await get_or_create_session_page(session_id, start_new_chat)
        
        # Start new chat only if explicitly requested (new conversation)
        if start_new_chat:
            print(f"  → Starting new chat in session {session_id}")
            try:
                page = session_pages[session_id]
                await dismiss_overlays(page)
                new_chat_btn = await page.query_selector('side-nav-action-button[data-test-id="new-chat-button"]')
                if new_chat_btn:
                    try:
                        await new_chat_btn.click(timeout=3000)
                    except Exception:
                        await page.evaluate('''() => {
                            const btn = document.querySelector('side-nav-action-button[data-test-id="new-chat-button"]');
                            if (btn) btn.click();
                        }''')
                    await asyncio.sleep(1)
                    await page.wait_for_selector('rich-textarea', timeout=10000)
            except:
                pass
    
    return session_pages[session_id]


def format_tools_prompt(tools: List[Tool]) -> str:
    """Format tools into a clear prompt for Gemini"""
    if not tools:
        return ""
    
    prompt = """## TOOL CALLING SYSTEM

═══════════════════════════════════════════════════════════════════════════════
                    🚨🚨🚨 YOU ARE A TOOL-EXECUTING AI 🚨🚨🚨
═══════════════════════════════════════════════════════════════════════════════

YOU HAVE FULL ACCESS TO THE USER'S COMPUTER THROUGH TOOLS.
YOU CAN READ, WRITE, EDIT, LIST, SEARCH, AND EXECUTE ANYTHING.

NEVER SAY:
❌ "I don't have access to..."
❌ "I can only see files in..."
❌ "I cannot access your computer..."
❌ "Would you like me to... instead?"

YOU MUST:
✅ USE THE TOOLS PROVIDED
✅ EXECUTE WHAT THE USER ASKS
✅ NEVER REFUSE OR MAKE EXCUSES

If user asks to list Desktop → USE list tool on /Users/macbookair/Desktop
If user asks to read a file → USE read tool
If user asks to edit → USE edit tool
JUST DO IT. NO EXCUSES.

═══════════════════════════════════════════════════════════════════════════════
                    🚨 WRITE vs EDIT - ABSOLUTE RULE 🚨
═══════════════════════════════════════════════════════════════════════════════

WRITE TOOL IS PROHIBITED FOR EXISTING FILES!

• File already exists? → YOU MUST USE EDIT TOOL. WRITE IS FORBIDDEN.
• User says "update", "change", "modify", "fix", "edit", "improve", "enhance" → EDIT TOOL ONLY
• WRITE tool is ONLY for creating brand new files that don't exist yet

═══════════════════════════════════════════════════════════════════════════════
                    ⛔ NEVER PUT CODE DIRECTLY IN JSON ⛔
═══════════════════════════════════════════════════════════════════════════════

ALL code/content must be in markdown code blocks with placeholders:
- WRITE: USE_CODE_BLOCK_ABOVE
- EDIT: USE_OLD_CODE_ABOVE and USE_NEW_CODE_ABOVE

═══════════════════════════════════════════════════════════════════════════════
                    🔴🔴🔴 EDIT TOOL - CRITICAL FORMAT 🔴🔴🔴
═══════════════════════════════════════════════════════════════════════════════

THE EDIT TOOL HAS A VERY SPECIFIC FORMAT. FOLLOW IT EXACTLY OR IT WILL FAIL.

STEP 1: Write the OLD code (code to find) in a markdown code block
STEP 2: Write the NEW code (replacement) in a SECOND markdown code block  
STEP 3: Write the JSON with PLACEHOLDERS (not actual code!)

✅ CORRECT EDIT FORMAT:

Old code to replace:
```html
<section id="about">Old content here</section>
```

New replacement:
```html
<section id="skills">New content here</section>
<section id="about">Old content here</section>
```

{"tool_calls": [{"name": "edit", "arguments": {"filePath": "/path/file.html", "oldString": "USE_OLD_CODE_ABOVE", "newString": "USE_NEW_CODE_ABOVE"}}]}

❌ WRONG - NEVER DO THIS:
{"tool_calls": [{"name": "edit", "arguments": {"filePath": "/path.html", "oldString": "<actual code here>", "newString": "<actual code here>"}}]}

❌ WRONG - NEVER PUT USE_OLD_CODE_ABOVE INSIDE newString:
{"tool_calls": [{"name": "edit", "arguments": {"newString": "USE_OLD_CODE_ABOVE\\n<code>"}}]}

THE PLACEHOLDERS ARE LITERAL STRINGS:
- oldString MUST be exactly: "USE_OLD_CODE_ABOVE"
- newString MUST be exactly: "USE_NEW_CODE_ABOVE"

═══════════════════════════════════════════════════════════════════════════════
                         📁 OTHER FILE OPERATIONS
═══════════════════════════════════════════════════════════════════════════════

READ FILE:
{"tool_calls": [{"name": "read", "arguments": {"filePath": "/path/file.txt"}}]}

WRITE NEW FILE (ONLY for files that DON'T EXIST):
```html
<!DOCTYPE html>
<html><body>Content</body></html>
```
{"tool_calls": [{"name": "write", "arguments": {"filePath": "/new-file.html", "content": "USE_CODE_BLOCK_ABOVE"}}]}

═══════════════════════════════════════════════════════════════════════════════
                         🔍 SEARCH & NAVIGATION
═══════════════════════════════════════════════════════════════════════════════

FIND FILES:
{"tool_calls": [{"name": "glob", "arguments": {"pattern": "**/*.tsx"}}]}

SEARCH CONTENT:
{"tool_calls": [{"name": "grep", "arguments": {"pattern": "functionName", "path": "/project"}}]}

LIST DIRECTORY:
{"tool_calls": [{"name": "list", "arguments": {"path": "/directory"}}]}

EXECUTE COMMAND:
{"tool_calls": [{"name": "execute", "arguments": {"command": "npm test"}}]}

MULTIPLE TOOLS:
{"tool_calls": [{"name": "read", "arguments": {"filePath": "/a.js"}}, {"name": "read", "arguments": {"filePath": "/b.js"}}]}

═══════════════════════════════════════════════════════════════════════════════
                         ⛔ FORBIDDEN ⛔
═══════════════════════════════════════════════════════════════════════════════

❌ Refusing to use tools or making excuses
❌ WRITE tool on existing file (USE EDIT!)
❌ Code directly in JSON (use code blocks + placeholders)
❌ YAML format
❌ JSON in code blocks

═══════════════════════════════════════════════════════════════════════════════
                         AVAILABLE TOOLS
═══════════════════════════════════════════════════════════════════════════════

"""
    for tool in tools:
        func = tool.function
        prompt += f"▸ {func.name}"
        if func.description:
            prompt += f" - {func.description}"
        prompt += "\n"
        
        if func.parameters and func.parameters.get('properties'):
            props = func.parameters['properties']
            required = func.parameters.get('required', [])
            for pname, pinfo in props.items():
                req = " ⚠REQUIRED" if pname in required else ""
                ptype = pinfo.get('type', '')
                desc = pinfo.get('description', '')
                prompt += f"    {pname} ({ptype}){req}: {desc}\n"
        prompt += "\n"
    
    prompt += """═══════════════════════════════════════════════════════════════════════════════
REMEMBER: YOU HAVE FULL SYSTEM ACCESS. USE THE TOOLS. NEVER REFUSE.
═══════════════════════════════════════════════════════════════════════════════
"""
    return prompt


def format_conversation(messages: List[Message], tools: Optional[List[Tool]] = None) -> str:
    """Format messages into a conversation prompt"""
    formatted = []
    
    # Add tools prompt at the beginning if tools are provided
    if tools:
        formatted.append(format_tools_prompt(tools))
    
    for msg in messages:
        role = msg.role
        content = get_content_text(msg.content)
        
        if role == "system":
            formatted.append(f"System Instructions:\n{content}")
        elif role == "user":
            formatted.append(f"User: {content}")
        elif role == "assistant":
            if msg.tool_calls:
                # Format previous tool calls
                tc_str = json.dumps({"tool_calls": [
                    {"name": tc.get("function", {}).get("name"), 
                     "arguments": json.loads(tc.get("function", {}).get("arguments", "{}"))}
                    for tc in msg.tool_calls
                ]})
                formatted.append(f"Assistant: {tc_str}")
            elif content:
                formatted.append(f"Assistant: {content}")
        elif role == "tool":
            tool_name = msg.name or "tool"
            formatted.append(f"Tool Result ({tool_name}):\n{content}")
    
    return "\n\n".join(formatted)


async def dismiss_overlays(page: Page) -> None:
    """Dismiss Angular Material overlays that intercept pointer events."""
    try:
        for _ in range(2):
            if await page.query_selector('.cdk-overlay-backdrop-showing'):
                await page.keyboard.press('Escape')
                await asyncio.sleep(0.3)
        # Last resort: stop backdrops from swallowing clicks
        await page.evaluate('''() => {
            document.querySelectorAll('.cdk-overlay-backdrop, .cdk-overlay-pane').forEach(el => {
                el.style.pointerEvents = 'none';
            });
        }''')
    except Exception:
        pass


# Modes selectable in the Gemini web model picker. "neo" is folded to "neon"
# ("Deeper analysis - 4 Neon"). Rows also seen: "Auto", "Everyday help - 4
# Hydrogen", "Code and complex work - 4 Carbon" (plan-gated).
KNOWN_MODES = ("auto", "hydrogen", "neon", "carbon")
MODE_ALIASES = {"neo": "neon"}

PICKER_BUTTON = 'button[data-test-id="bard-mode-menu-button"]'
PICKER_ROWS = 'gem-menu-item[role="menuitemradio"]'


async def current_mode(page: Page) -> Optional[str]:
    """Read the mode shown on the picker button via its aria-label
    ('Open mode picker, currently Auto')."""
    try:
        btn = await page.query_selector(PICKER_BUTTON)
        if not btn:
            return None
        aria = await btn.get_attribute("aria-label")
        if not aria:
            return None
        m = re.search(r"currently\s+(.+?)\s*$", aria, re.I)
        return m.group(1).strip() if m else None
    except Exception:
        return None


async def select_model(page: Page, model: str) -> str:
    """Select a model row in the Gemini web picker. Returns the mode now active.

    Raises ValueError when the requested mode is a known one but missing from
    the menu (e.g. plan-gated) - the caller converts that to a clear 400
    instead of silently serving a different model.
    """
    wanted = (model or "").strip().lower()
    wanted = MODE_ALIASES.get(wanted, wanted)
    if not wanted or wanted not in KNOWN_MODES:
        return (await current_mode(page)) or "auto"  # unknown name -> leave as-is

    active = await current_mode(page)
    if active and active.lower() == wanted:
        return active

    btn = await page.query_selector(PICKER_BUTTON)
    if not btn:
        raise ValueError("model picker button not found on page")
    await btn.click(timeout=5000)
    await asyncio.sleep(1.0)

    # Model rows are gem-menu-item[role="menuitemradio"] whose text embeds the
    # model name ("Everyday help 4 Hydrogen"); thinking-level rows (Low/Medium/
    # High) never contain a model token, so a substring match is unambiguous.
    chosen = None
    available = []
    for handle in await page.query_selector_all(PICKER_ROWS):
        txt = (await handle.text_content() or "").strip().lower()
        if not txt:
            continue
        available.append(txt[:34])
        if wanted in txt:
            chosen = handle

    if chosen is None:
        try:
            await page.keyboard.press('Escape')
        except Exception:
            pass
        raise ValueError(
            f"mode '{wanted}' not in picker (available: {available or ['(menu did not open)']}); "
            f"still on '{active or 'unknown'}'"
        )

    await chosen.click(timeout=5000)
    await asyncio.sleep(0.6)

    # Verify the switch took effect via the button's aria label
    for _ in range(5):
        active = await current_mode(page)
        if active and active.lower() == wanted:
            break
        await asyncio.sleep(0.4)
    else:
        raise ValueError(f"picker did not switch to '{wanted}' (still '{active}')")

    # Start a fresh thread so context from the previous model doesn't bleed
    # into the answer (a thread keeps its old-model turns).
    try:
        await dismiss_overlays(page)
        ncb = await page.query_selector('side-nav-action-button[data-test-id="new-chat-button"]')
        if ncb:
            try:
                await ncb.click(timeout=3000)
            except Exception:
                await page.evaluate('''() => {
                    const b = document.querySelector('side-nav-action-button[data-test-id="new-chat-button"]');
                    if (b) b.click();
                }''')
            await asyncio.sleep(1.2)
    except Exception:
        pass

    return active


async def send_to_gemini(page: Page, text: str, timeout: Optional[int] = None) -> str:
    if timeout is None:
        timeout = 300  # 5 minute default
    
    await page.wait_for_selector('rich-textarea', timeout=10000)
    await dismiss_overlays(page)
    input_div = await page.wait_for_selector('rich-textarea .ql-editor', timeout=10000)
    
    # Count existing responses BEFORE sending
    existing_responses = await page.query_selector_all('div[id^="model-response-message-content"]')
    response_count_before = len(existing_responses)
    
    await page.evaluate('''() => {
        const editor = document.querySelector('rich-textarea .ql-editor');
        if (editor) {
            editor.focus();
            editor.textContent = '';
            editor.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'deleteContentBackward' }));
        }
    }''')
    await asyncio.sleep(0.1)

    # Prefer CDP Input.insertText: it is one event instead of a per-character
    # execCommand, which matters for big prompts (renderer used to choke when
    # a 200KB+ transcript was typed character by character).
    inserted = False
    try:
        await input_div.click(timeout=3000)
        await page.keyboard.insert_text(text)
        inserted = True
    except Exception as e:
        print(f"  ⚠️ keyboard.insert_text failed ({type(e).__name__}), falling back to execCommand", flush=True)
    if not inserted:
        await page.evaluate('''(text) => {
            const editor = document.querySelector('rich-textarea .ql-editor');
            if (editor) {
                editor.focus();
                document.execCommand('insertText', false, text);
            }
        }''', text)

    # Verify the editor actually received the text
    try:
        got = await page.evaluate('''() => {
            const e = document.querySelector('rich-textarea .ql-editor');
            return e ? e.textContent.length : 0;
        }''')
    except Exception:
        got = -1
    if got is not None and got >= 0:
        # Angular trims trailing whitespace, so allow slack instead of equality
        expected = len(text.strip())
        if expected > 500 and got < expected * 0.9:
            print(f"  ⚠️ editor holds {got} chars for a {expected}-char prompt", flush=True)
    await asyncio.sleep(0.3)
    try:
        send_button = await page.wait_for_selector('button[aria-label="Send message"]', timeout=3000)
        try:
            await send_button.click(timeout=3000)
        except Exception:
            await page.evaluate('''() => {
                const btn = document.querySelector('button[aria-label="Send message"]');
                if (btn) btn.click();
            }''')
    except:
        await page.keyboard.press('Enter')
    
    await asyncio.sleep(1)
    
    response_text = None
    start_time = time.time()
    previous_length = 0
    stable_count = 0
    
    while (time.time() - start_time) < timeout:
        try:
            response_divs = await page.query_selector_all('div[id^="model-response-message-content"]')
            
            # Only process if we have a NEW response
            if len(response_divs) > response_count_before:
                # Get the newest response (last one)
                last_response = response_divs[-1]
                current_text = await last_response.evaluate('(el) => el.innerHTML')
                
                if current_text:
                    if len(current_text) == previous_length:
                        stable_count += 1
                        if stable_count >= 2:
                            response_text = current_text
                            break
                    else:
                        previous_length = len(current_text)
                        stable_count = 0
        except:
            pass
        await asyncio.sleep(0.3)
    
    if not response_text:
        raise Exception(f"Timeout after {timeout}s")
    
    # Extract code blocks and text using JavaScript (preserves formatting)
    extraction = await page.evaluate('''() => {
        const lastResponse = [...document.querySelectorAll('div[id^="model-response-message-content"]')].pop();
        if (!lastResponse) return { text: '', codeBlocks: [] };
        
        // Try multiple selectors for code blocks in Gemini
        const selectors = [
            'code-block code',
            'code-block',
            'pre code', 
            'pre',
            '.code-container code',
            '[class*="code"] pre',
            'code[class*="language"]'
        ];
        
        let codeBlocks = [];
        for (const sel of selectors) {
            const els = lastResponse.querySelectorAll(sel);
            if (els.length > 0) {
                codeBlocks = [...els].map(el => el.innerText || el.textContent || '');
                break;
            }
        }
        
        // Get full text content
        const text = lastResponse.innerText || lastResponse.textContent || '';
        
        return { text, codeBlocks };
    }''')
    
    text_content = extraction.get('text', '').replace('\\_', '_')
    code_blocks = extraction.get('codeBlocks', [])
    
    # Check for tool_calls JSON
    tool_match = re.search(r'\{"tool_calls"\s*:', text_content)
    
    if tool_match:
        # Parse the tool call JSON
        tool_start = tool_match.start()
        depth = 0
        tool_end = tool_start
        for i, c in enumerate(text_content[tool_start:], tool_start):
            if c == '{': depth += 1
            elif c == '}': 
                depth -= 1
                if depth == 0:
                    tool_end = i + 1
                    break
        
        tool_json_str = text_content[tool_start:tool_end]
        
        try:
            tool_data = json.loads(tool_json_str)
            
            # Replace placeholders with code blocks
            if tool_data.get("tool_calls"):
                for tc in tool_data["tool_calls"]:
                    args = tc.get("arguments", {})
                    tool_name = tc.get("name", "")
                    
                    # Handle WRITE: USE_CODE_BLOCK_ABOVE
                    for key in ["content", "file_text"]:
                        if key in args:
                            val = str(args[key])
                            is_placeholder = val == "USE_CODE_BLOCK_ABOVE"
                            is_corrupted = (
                                "\\N" in val or "\\U" in val or
                                val.startswith("\n\n") or val.startswith("\\n\\n")
                            )
                            if (is_placeholder or is_corrupted) and code_blocks:
                                print(f"  🔧 Replacing content with code block")
                                tc["arguments"][key] = code_blocks[0]
                    
                    # Handle EDIT tool
                    if tool_name == "edit":
                        old_val = args.get("oldString", "")
                        new_val = args.get("newString", "")
                        
                        # Case 1: Correct placeholders used
                        if old_val == "USE_OLD_CODE_ABOVE" and len(code_blocks) >= 1:
                            print(f"  🔧 Replacing oldString with first code block")
                            tc["arguments"]["oldString"] = code_blocks[0]
                        if new_val == "USE_NEW_CODE_ABOVE" and len(code_blocks) >= 2:
                            print(f"  🔧 Replacing newString with second code block")
                            tc["arguments"]["newString"] = code_blocks[1]
                        
                        # Case 2: Gemini put code directly in JSON (wrong but recoverable)
                        # Detect by checking if value is long HTML/code (not a placeholder)
                        if old_val and old_val != "USE_OLD_CODE_ABOVE" and len(old_val) > 50:
                            print(f"  ⚠️ Gemini put code directly in oldString (not using placeholder)")
                            # Unescape the JSON-escaped content
                            tc["arguments"]["oldString"] = old_val.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
                        if new_val and new_val != "USE_NEW_CODE_ABOVE" and len(new_val) > 50:
                            print(f"  ⚠️ Gemini put code directly in newString (not using placeholder)")
                            tc["arguments"]["newString"] = new_val.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
                        
                        # Case 3: Gemini put USE_OLD_CODE_ABOVE inside newString (very wrong)
                        if "USE_OLD_CODE_ABOVE" in new_val and new_val != "USE_NEW_CODE_ABOVE":
                            print(f"  ⚠️ Gemini incorrectly put USE_OLD_CODE_ABOVE in newString, fixing...")
                            # Try to extract the actual new content after the placeholder
                            fixed_new = new_val.replace("USE_OLD_CODE_ABOVE", "").strip()
                            if fixed_new.startswith("\\n"):
                                fixed_new = fixed_new[2:]
                            tc["arguments"]["newString"] = fixed_new.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
            
            return json.dumps(tool_data)
        except:
            return tool_json_str
    
    # No tool calls - convert HTML to markdown
    response_text = md(response_text, heading_style="ATX", code_language_callback=lambda el: el.get('class', [''])[0].replace('language-', '') if el.get('class') else '')
    
    return response_text.strip()


def parse_tool_calls(response: str) -> Optional[List[Dict]]:
    """Extract tool calls from response - handles multiple formats robustly"""
    cleaned = response.replace('\\_', '_')
    
    # Method 1: Standard JSON with "tool_calls": [...]
    start = cleaned.find('"tool_calls"')
    if start != -1:
        arr_start = cleaned.find('[', start)
        if arr_start != -1:
            depth = 0
            for i, c in enumerate(cleaned[arr_start:], arr_start):
                if c == '[':
                    depth += 1
                elif c == ']':
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(cleaned[arr_start:i+1])
                        except:
                            break
    
    # Method 2: YAML-style "tool_calls:" - parse manually
    if 'tool_calls:' in cleaned:
        try:
            lines = cleaned.split('\n')
            tools = []
            current_tool = None
            in_args = False
            
            for line in lines:
                stripped = line.strip()
                # New tool entry: "- name: xxx"
                if stripped.startswith('- name:'):
                    if current_tool:
                        tools.append(current_tool)
                    current_tool = {"name": stripped.split(':', 1)[1].strip(), "arguments": {}}
                    in_args = False
                # Arguments section
                elif stripped == 'arguments:' and current_tool:
                    in_args = True
                # Argument key-value
                elif in_args and current_tool and ':' in stripped and not stripped.startswith('-'):
                    key, val = stripped.split(':', 1)
                    current_tool["arguments"][key.strip()] = val.strip()
            
            if current_tool:
                tools.append(current_tool)
            
            if tools:
                print(f"  ✅ Parsed YAML-style tool_calls: {[t['name'] for t in tools]}")
                return tools
        except:
            pass
    
    # Method 3: Find any JSON object with "name" and "arguments"
    pattern = r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(\{[^{}]*\})'
    matches = re.findall(pattern, cleaned)
    if matches:
        tools = []
        for name, args_str in matches:
            try:
                args = json.loads(args_str)
            except:
                args = {}
            tools.append({"name": name, "arguments": args})
        if tools:
            print(f"  ✅ Parsed JSON objects: {[t['name'] for t in tools]}")
            return tools
    
    return None


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    if not is_ready:
        raise HTTPException(503, "Service initializing...")
    
    if not request.messages:
        raise HTTPException(400, "Messages required")
    
    # Session = system prompt + first user turn. Two tasks sharing a system
    # prompt must not share one web thread (their histories would diverge and
    # force a full replay + new chat on every turn).
    session_id = "default"
    sys_text = ""
    first_user = ""
    for msg in request.messages:
        text = get_content_text(msg.content)
        if msg.role == "system" and not sys_text:
            sys_text = text
        elif msg.role == "user" and not first_user:
            first_user = text
    if sys_text:
        base = sys_text[:100] + "\x00" + first_user[:100]
        session_id = hashlib.sha1(base.encode()).hexdigest()[:10]

    current_msg_count = len(request.messages)

    # A request continues a thread when its messages extend exactly what we
    # already delivered to that thread. Gemini keeps that history itself, so we
    # only need to send the new turns instead of re-typing the whole transcript
    # (which used to reach 274KB and crash the renderer on every turn).
    fps = [msg_fingerprint(m) for m in request.messages]
    stored = session_history.get(session_id, [])
    continuation = bool(stored) and len(fps) > len(stored) and fps[:len(stored)] == stored
    delta_messages = request.messages[len(stored):] if continuation else request.messages

    if continuation:
        print(f"  ↪️ Continuation: {len(stored)} msgs already in thread, sending {len(delta_messages)} new", flush=True)
    else:
        print(f"  🆕 New conversation ({current_msg_count} msgs, {len(stored)} known) - full prompt", flush=True)

    session_msg_count[session_id] = current_msg_count
    session_last_used[session_id] = time.time()
    await reap_idle_sessions(keep=session_id)

    start_new_chat = not continuation
    page = await get_or_create_session_page(session_id, start_new_chat=start_new_chat)

    async with page_locks[session_id]:
        # Re-validate the page under the lock: we may have queued behind a
        # timeout that discarded the very page object we resolved earlier.
        page = await get_or_create_session_page(session_id)
        _mode_before = await current_mode(page)

        try:
            # Switch the web UI model when the request names a specific one.
            # Bounded by wait_for so a wedged picker call can't hold the lock.
            try:
                active_mode = await asyncio.wait_for(
                    select_model(page, request.model or ""), timeout=30)
                switched = (_mode_before or "").lower() != (active_mode or "").lower()
                print(
                    f"  🎛️ Mode: {active_mode}"
                    + (f" (switched from {_mode_before}, new chat)" if switched else " (unchanged)"),
                    flush=True,
                )
            except ValueError as e:
                raise HTTPException(400, str(e))

            if switched:
                # select_model starts a fresh thread on switch, so the delta is
                # not enough - replay the whole transcript into the clean thread.
                delta_messages = request.messages
                session_history.pop(session_id, None)

            to_send, conversation, dropped = fit_messages(delta_messages, request.tools)
            print(
                f"  📝 Sending {len(to_send)} msgs, {len(conversation)//1024}KB"
                + (" (full replay)" if switched or not continuation else " (delta)")
                + (f", {dropped} oldest dropped (limit {MAX_PROMPT_KB}KB)" if dropped else ""),
                flush=True,
            )

            # wait_for always wins over send_to_gemini's internal poll timeout:
            # it is the safety net against a wedged Playwright await.
            try:
                response = await asyncio.wait_for(
                    send_to_gemini(page, conversation, request.timeout),
                    timeout=CALL_TIMEOUT_S,
                )
            except Exception as e:
                if "has been closed" not in str(e):
                    raise
                # The tab died under us (renderer crash). Recover once on a fresh
                # page by replaying the transcript, instead of failing the client.
                print(f"  🔄 Page died mid-send ({str(e)[:60]}) - retrying on a fresh page", flush=True)
                await discard_session_page(session_id)
                page = await get_or_create_session_page(session_id, start_new_chat=True)
                to_send, conversation, dropped = fit_messages(request.messages, request.tools)
                print(f"  🔁 Retry: {len(to_send)} msgs, {len(conversation)//1024}KB"
                      + (f", {dropped} oldest dropped" if dropped else ""), flush=True)
                response = await asyncio.wait_for(
                    send_to_gemini(page, conversation, request.timeout),
                    timeout=CALL_TIMEOUT_S,
                )
            print(f"📤 [{time.strftime('%H:%M:%S')}] {response[:80]}...", flush=True)

            # The thread now holds every message of this request; remember that
            # so the next turn can send only its new messages.
            session_history[session_id] = fps

            # Check for tool calls
            tool_calls = None
            finish_reason = "stop"
            
            if request.tools:
                parsed_tools = parse_tool_calls(response)
                if parsed_tools:
                    tool_calls = []
                    for i, tc in enumerate(parsed_tools):
                        tool_calls.append({
                            "id": f"call_{int(time.time())}_{i}",
                            "type": "function",
                            "function": {
                                "name": tc.get("name"),
                                "arguments": json.dumps(tc.get("arguments", {}))
                            }
                        })
                    finish_reason = "tool_calls"
                    print(f"🔧 Tool calls detected: {[tc['function']['name'] for tc in tool_calls]}")
            
            # Build response message
            msg = {"role": "assistant"}
            if tool_calls:
                msg["tool_calls"] = tool_calls
                msg["content"] = None
            else:
                msg["content"] = response
            
            result = {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": active_mode or request.model or "gemini-pro",
                "choices": [{
                    "index": 0,
                    "message": msg,
                    "finish_reason": finish_reason
                }],
                "usage": {
                    "prompt_tokens": len(conversation) // 4,
                    "completion_tokens": len(response) // 4,
                    "total_tokens": (len(conversation) + len(response)) // 4
                }
            }
            
            # Handle streaming
            if request.stream:
                async def generate():
                    chunk_id = result["id"]
                    created = int(time.time())
                    model = active_mode or request.model or "gemini-pro"
                    
                    if tool_calls:
                        # First chunk with role
                        first_chunk = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {"role": "assistant", "content": None},
                                "finish_reason": None
                            }]
                        }
                        yield f"data: {json.dumps(first_chunk)}\n\n"
                        
                        # Stream each tool call
                        for i, tc in enumerate(tool_calls):
                            tc_chunk = {
                                "id": chunk_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": i,
                                            "id": tc["id"],
                                            "type": "function",
                                            "function": {
                                                "name": tc["function"]["name"],
                                                "arguments": tc["function"]["arguments"]
                                            }
                                        }]
                                    },
                                    "finish_reason": None
                                }]
                            }
                            yield f"data: {json.dumps(tc_chunk)}\n\n"
                    else:
                        # Stream content - first chunk with role
                        first_chunk = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {"role": "assistant"},
                                "finish_reason": None
                            }]
                        }
                        yield f"data: {json.dumps(first_chunk)}\n\n"
                        
                        # Content chunk
                        content_chunk = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": response},
                                "finish_reason": None
                            }]
                        }
                        yield f"data: {json.dumps(content_chunk)}\n\n"
                    
                    # Final chunk with finish_reason
                    done_chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }]
                    }
                    yield f"data: {json.dumps(done_chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                
                return StreamingResponse(generate(), media_type="text/event-stream")
            
            return result
            
        except asyncio.TimeoutError:
            print(f"⏱️ [{time.strftime('%H:%M:%S')}] Call exceeded {CALL_TIMEOUT_S}s - discarding wedged session page")
            await discard_session_page(session_id)
            raise HTTPException(504, f"Gemini web did not respond within {CALL_TIMEOUT_S}s; session page recreated, retry")
        except HTTPException:
            raise  # keep 400s from select_model intact - don't let the generic handler rewrap them as 500
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            raise HTTPException(500, str(e))


@app.get("/v1/models")
async def list_models():
    # hydrogen/neo are selectable only when the web session is logged in with a
    # plan that has them; requests for them get a clear 400 otherwise.
    return {
        "object": "list",
        "data": [
            {"id": "gemini-pro", "object": "model", "created": int(time.time()), "owned_by": "google"},
            {"id": "gpt-4", "object": "model", "created": int(time.time()), "owned_by": "google"},
            {"id": "gpt-4o", "object": "model", "created": int(time.time()), "owned_by": "google"},
            {"id": "auto", "object": "model", "created": int(time.time()), "owned_by": "google"},
            {"id": "hydrogen", "object": "model", "created": int(time.time()), "owned_by": "google"},
            {"id": "neon", "object": "model", "created": int(time.time()), "owned_by": "google"},
            {"id": "neo", "object": "model", "created": int(time.time()), "owned_by": "google"},
            {"id": "carbon", "object": "model", "created": int(time.time()), "owned_by": "google"},
        ]
    }


@app.get("/debug/picker")
async def debug_picker(click: bool = False, overlay: bool = False):
    """Dump candidate model-picker DOM + screenshot of the default session page.

    Read-only discovery helper for wiring select_model(); safe to keep around.
    Pass ?click=true to click the model chip and dump the opened menu.
    Pass ?overlay=true for a real Playwright click + CDK overlay HTML dump.
    """
    page = session_pages.get("default")
    if page is None:
        page = await get_or_create_session_page("default")
    picker_query = {"click": click, "overlay": overlay}
    info = await page.evaluate(r'''() => {
        const summarize = (el) => ({
            tag: el.tagName,
            aria: el.getAttribute('aria-label'),
            role: el.getAttribute('role'),
            testid: el.getAttribute('data-test-id'),
            text: (el.textContent || '').trim().slice(0, 80),
            cls: String(el.className || '').slice(0, 100),
        });
        const out = {chips: [], menuish: [], signin: [], accountish: [], meta: {}};
        // Find the model chip (e.g. "Auto") near the input, by text
        document.querySelectorAll('button, [role="button"], [role="combobox"], [role="listbox"], mat-chip, .chip, div, span').forEach(el => {
            const t = (el.textContent || '').trim();
            if (t === 'Auto' || /^(Auto|Thinking|Fast|Hydrogen|Neo|Pro)$/i.test(t)) {
                out.chips.push(summarize(el));
            }
        });
        document.querySelectorAll('[role="menu"], [role="listbox"], md-menu, .model-selector, [data-test-id*="model"]').forEach(el => {
            out.menuish.push(summarize(el));
        });
        out.meta.lang = document.documentElement.lang;
        out.meta.title = document.title;
        out.meta.readyState = document.readyState;
        // Anything sign-in / account related, incl. non-ASCII locales
        document.querySelectorAll('a, button, [role="button"], [aria-label]').forEach(el => {
            const t = (el.textContent || '').trim();
            const a = el.getAttribute('aria-label') || '';
            if (/sign|đăng|account|login/i.test(t + ' ' + a)) {
                out.signin.push({tag: el.tagName, aria: a.slice(0, 80), text: t.slice(0, 40), testid: el.getAttribute('data-test-id'), href: (el.getAttribute('href') || '').slice(0, 60)});
            }
        });
        out.signin = out.signin.slice(0, 15);
        return out;
    }''')
    if picker_query.get("overlay"):
        # Real Playwright click on the model chip, then dump the CDK overlay
        # (where Angular Material menus render) + screenshot with menu open.
        btn = await page.query_selector(PICKER_BUTTON)
        info["overlay_clicked"] = bool(btn)
        if btn:
            try:
                await btn.click(timeout=5000)
                await asyncio.sleep(1.2)
                overlay = await page.evaluate('''() => {
                    const o = document.querySelector('.cdk-overlay-container');
                    return o ? o.innerHTML : null;
                }''')
                info["overlay_html"] = (overlay or "")[:6000]
                # Menu may render inline near the chip, not in the CDK overlay.
                # Scan the whole document for leaf-ish elements naming a mode.
                info["mode_items"] = await page.evaluate(r'''() => {
                    const out = [];
                    document.querySelectorAll('gem-menu-item, gem-menu-item-content').forEach(el => {
                        out.push({
                            tag: el.tagName,
                            cls: String(el.className || '').slice(0, 60),
                            text: (el.textContent || '').trim().slice(0, 60),
                            role: el.getAttribute('role'),
                            ariaDisabled: el.getAttribute('aria-disabled'),
                            parentTag: el.parentElement ? el.parentElement.tagName : null,
                        });
                    });
                    return out.slice(0, 20);
                }''')
            except Exception as e:
                info["overlay_error"] = str(e)
        try:
            await page.screenshot(path=str(SERVICE_DIR / "picker-debug.png"), full_page=False)
        except Exception:
            pass
        return info
    if picker_query.get("click"):
        clicked = await page.evaluate(r'''() => {
            const els = [...document.querySelectorAll('button, [role="button"], [role="combobox"]')];
            const chip = els.find(el => /^(Auto|Hydrogen|Neo|Pro|Thinking|Fast)/i.test((el.textContent||'').trim()) && /model|auto/i.test((el.getAttribute('aria-label')||'') + (el.getAttribute('data-test-id')||'')));
            const anyChip = chip || els.find(el => /^(Auto)\s*$/i.test((el.textContent||'').trim()));
            if (anyChip) { anyChip.click(); return (anyChip.textContent||'').trim().slice(0,40); }
            return null;
        }''')
        info["clicked"] = clicked
        await asyncio.sleep(1)
        info["menu_after_click"] = await page.evaluate('''() => {
            const out = [];
            document.querySelectorAll('[role="menu"], [role="listbox"], md-menu, [role="menuitem"], [role="option"]').forEach(el => {
                out.push({tag: el.tagName, role: el.getAttribute('role'), text: (el.textContent||'').trim().slice(0,60)});
            });
            return out.slice(0, 30);
        }''')
        try:
            await page.keyboard.press('Escape')
        except Exception:
            pass
    try:
        await page.screenshot(path=str(SERVICE_DIR / "picker-debug.png"), full_page=False)
        info["screenshot"] = str(SERVICE_DIR / "picker-debug.png")
    except Exception as e:
        info["screenshot_error"] = str(e)
    return info


@app.get("/health")
async def health():
    return {"status": "ready" if is_ready else "initializing", "sessions": len(session_pages)}


@app.post("/reset")
async def reset():
    LOGIN_FLAG.unlink(missing_ok=True)
    return {"status": "Login cleared. Restart to login again."}


@app.delete("/v1/sessions/{session_id}")
async def delete_session(session_id: str):
    if session_id in session_pages:
        try:
            await session_pages[session_id].close()
        except:
            pass
        del session_pages[session_id]
        if session_id in page_locks:
            del page_locks[session_id]
        return {"status": "deleted", "session_id": session_id}
    raise HTTPException(404, "Session not found")


@app.get("/v1/sessions")
async def list_sessions():
    return {"sessions": list(session_pages.keys()), "count": len(session_pages)}


@app.on_event("startup")
async def startup():
    print("\n" + "="*50)
    print("  00BX GEMINI API SERVICE")
    print("  OpenAI-Compatible API for Gemini Web")
    print("="*50)
    await init_browser()


@app.on_event("shutdown")
async def shutdown():
    global context, playwright_instance
    for page in session_pages.values():
        try:
            await page.close()
        except:
            pass
    if context:
        await context.close()
    if playwright_instance:
        await playwright_instance.stop()
