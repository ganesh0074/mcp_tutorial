"""Local browser UI for observing Gemini and MCP chat activity."""

import asyncio
import json
import os
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from fastmcp import Client
from google import genai
from google.genai import types

import geminiaa


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemini + MCP Flow</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#121a2d;--line:#25314b;--muted:#91a0ba;--text:#e7edf7;--blue:#8bb4ff;--green:#69d6a5;--orange:#ffc77a;--red:#ff8f98}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 30% 0,#172545 0,transparent 48%),var(--bg);color:var(--text);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:34px 22px 50px}.header{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:24px}
h1{font-size:25px;letter-spacing:-.03em;margin:0}.subtitle{color:var(--muted);margin:5px 0 0}.badge{border:1px solid var(--line);border-radius:999px;padding:7px 12px;color:var(--muted);white-space:nowrap}.badge.ready{color:var(--green);border-color:#2b604d}.badge.busy{color:var(--orange);border-color:#72562c}
.layout{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(350px,.92fr);gap:18px}.panel{background:linear-gradient(180deg,#141d32,#10182a);border:1px solid var(--line);border-radius:16px;overflow:hidden;min-height:300px}.panel-head{padding:17px 19px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center}.panel-head h2{font-size:14px;text-transform:uppercase;letter-spacing:.1em;margin:0}.hint{font-size:12px;color:var(--muted)}.chat{height:min(64vh,650px);min-height:340px;overflow:auto;padding:18px}.message{margin:0 0 15px;max-width:94%}.message.user{margin-left:auto}.message .label{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:0 0 5px}.bubble{white-space:pre-wrap;overflow-wrap:anywhere;border:1px solid var(--line);background:#0d1424;border-radius:12px;padding:11px 13px}.user .bubble{background:#1b3153;border-color:#31517d}.assistant .bubble{border-color:#27513f}
.composer{display:flex;gap:10px;padding:14px;border-top:1px solid var(--line)}textarea{resize:vertical;min-height:48px;max-height:140px;flex:1;background:#0b1221;color:var(--text);border:1px solid var(--line);border-radius:10px;padding:12px;font:inherit;outline:none}textarea:focus{border-color:#5277b3}button{border:0;border-radius:10px;background:#4775c2;color:white;font:600 14px system-ui;padding:0 20px;cursor:pointer}button:disabled{opacity:.5;cursor:wait}
.flow{height:min(64vh,650px);min-height:340px;overflow:auto;padding:18px}.event{position:relative;padding:0 0 18px 26px;border-left:1px solid #33425f;margin-left:7px}.event:last-child{border-left-color:transparent;padding-bottom:0}.dot{position:absolute;left:-7px;top:3px;width:13px;height:13px;border-radius:50%;background:var(--blue);border:3px solid #17223b}.event.tool_start .dot{background:var(--orange)}.event.tool_result .dot,.event.assistant .dot{background:var(--green)}.event.error .dot{background:var(--red)}.event-title{font-weight:650}.time{float:right;color:var(--muted);font:11px ui-monospace,monospace}.event-body{font-size:13px;color:#c5d0e3;margin-top:3px;white-space:pre-wrap;overflow-wrap:anywhere}.event-body pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0b1221;border:1px solid var(--line);border-radius:8px;padding:10px;margin:8px 0 0;font:12px/1.5 ui-monospace,Consolas,monospace}.note{margin-top:16px;border:1px solid #51472e;background:#211e18;color:#d4c49e;padding:12px 14px;border-radius:10px;font-size:12px}.empty{color:var(--muted);font-size:13px}
@media(max-width:820px){.layout{grid-template-columns:1fr}.chat,.flow{height:430px}.header{align-items:flex-start;flex-direction:column}}
</style>
</head>
<body><main>
<header class="header"><div><h1>Gemini + MCP Flow</h1><p class="subtitle">Watch model requests, tool calls, results, and replies as they happen.</p></div><div id="status" class="badge">Connecting...</div></header>
<div class="layout">
<section class="panel"><div class="panel-head"><h2>Conversation</h2><span class="hint">Local session</span></div><div id="chat" class="chat"></div><form id="form" class="composer"><textarea id="prompt" placeholder="Ask something, e.g. What is the weather in Tokyo?" required></textarea><button id="send" type="submit">Send</button></form></section>
<section class="panel"><div class="panel-head"><h2>Live flow</h2><span class="hint">Newest events appear below</span></div><div id="flow" class="flow"><p class="empty">Waiting for the first message...</p></div></section>
</div>
<div class="note">Gemini does not provide its private chain-of-thought to this app. The timeline shows observable activity: model calls, returned text or tool requests, MCP arguments/results, and the final answer.</div>
</main>
<script>
const chat=document.querySelector("#chat"),flow=document.querySelector("#flow"),status=document.querySelector("#status"),form=document.querySelector("#form"),input=document.querySelector("#prompt"),send=document.querySelector("#send");
let lastEvent=0,lastMessage=0;
const escapeHtml=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const labels={model_start:"Gemini is processing",model_response:"Gemini response",tool_start:"MCP tool call",tool_result:"MCP tool result",assistant:"Final answer",error:"Error"};
function addMessage(m){const el=document.createElement("div");el.className="message "+(m.role==="user"?"user":"assistant");el.innerHTML='<div class="label">'+(m.role==="user"?"You":"Gemini")+'</div><div class="bubble">'+escapeHtml(m.text)+'</div>';chat.append(el);chat.scrollTop=chat.scrollHeight}
function addEvent(e){if(flow.querySelector(".empty"))flow.innerHTML="";const el=document.createElement("div");el.className="event "+e.type;const details={...e.data};let summary="";
if(e.type==="model_start")summary=(details.purpose?details.purpose+" - ":"")+"Model: "+(details.model||"Gemini")+(details.round?" (round "+details.round+")":"");
else if(e.type==="model_response")summary=details.purpose||((details.tool_calls||[]).length?"Requested "+details.tool_calls.map(x=>x.name).join(", "):"Returned text");
else if(e.type==="tool_start")summary=details.name+(details.retry?" (retry)":"");
else if(e.type==="tool_result")summary=details.name+(details.is_error?" failed":" completed");
else if(e.type==="location_choice")summary="Choose a city to continue";
else summary=details.text||details.message||"";
const content=(e.type==="model_response"&&details.text)?details.text:JSON.stringify(details,null,2);
const choices=e.type==="location_choice"?(details.candidates||[]).map(x=>'<button type="button" class="choice" data-location="'+escapeHtml(x)+'">'+escapeHtml(x)+'</button>').join("")+'<div class="choice-row"><input class="location-input" placeholder="Or type a city"><button type="button" class="location-send">Use city</button><button type="button" class="location-cancel">Cancel</button></div>':"";
el.innerHTML='<span class="dot"></span><span class="time">'+escapeHtml(new Date(e.time).toLocaleTimeString())+'</span><div class="event-title">'+escapeHtml(labels[e.type]||e.type)+' <span class="hint">'+escapeHtml(summary)+'</span></div><div class="event-body">'+(e.type==="location_choice"?choices:'<pre>'+escapeHtml(content)+'</pre>')+'</div>';flow.append(el);
el.querySelectorAll(".choice").forEach(b=>b.addEventListener("click",()=>chooseLocation(b.dataset.location)));
const entry=el.querySelector(".location-input");if(entry){el.querySelector(".location-send").addEventListener("click",()=>chooseLocation(entry.value.trim()));el.querySelector(".location-cancel").addEventListener("click",()=>chooseLocation(null))}
flow.scrollTop=flow.scrollHeight}
async function chooseLocation(location){try{const r=await fetch("/api/location",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({location})});if(!r.ok){const d=await r.json();throw new Error(d.error||"Could not select location")}}catch(error){status.textContent=error.message}}
async function refresh(){try{const r=await fetch("/api/state");const s=await r.json();status.textContent=s.error||(!s.ready?"Connecting to MCP...":s.busy?"Working...":"Ready");status.className="badge "+(s.busy?"busy":s.ready&&!s.error?"ready":"");send.disabled=!s.ready||s.busy;input.disabled=!s.ready||s.busy;
for(const m of s.messages){if(m.id>lastMessage){addMessage(m);lastMessage=m.id}}
for(const e of s.events){if(e.id>lastEvent){addEvent(e);lastEvent=e.id}}
}catch{status.textContent="UI connection lost";status.className="badge"}}
form.addEventListener("submit",async e=>{e.preventDefault();const text=input.value.trim();if(!text)return;send.disabled=true;try{const r=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt:text})});const data=await r.json();if(!r.ok)throw new Error(data.error||"Request failed");input.value="";await refresh()}catch(error){status.textContent=error.message;status.className="badge" }});
refresh();setInterval(refresh,600);
</script></body></html>"""


class FlowState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ready_event = threading.Event()
        self.ready = False
        self.busy = False
        self.error: str | None = None
        self.events: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []
        self.event_id = 0
        self.message_id = 0
        self.loop: asyncio.AbstractEventLoop | None = None
        self.prompt_queue: asyncio.Queue[str] | None = None
        self.location_future: asyncio.Future[str | None] | None = None

    def add_event(self, event_type: str, data: dict[str, Any]) -> None:
        with self.lock:
            self.event_id += 1
            self.events.append(
                {
                    "id": self.event_id,
                    "type": event_type,
                    "time": datetime.now().astimezone().isoformat(),
                    "data": data,
                }
            )

    def add_message(self, role: str, text: str) -> None:
        with self.lock:
            self.message_id += 1
            self.messages.append(
                {"id": self.message_id, "role": role, "text": text}
            )

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "ready": self.ready,
                "busy": self.busy,
                "error": self.error,
                "events": list(self.events),
                "messages": list(self.messages),
            }


STATE = FlowState()


async def _chat_service() -> None:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set the GOOGLE_API_KEY environment variable before starting the UI."
        )

    history: list[types.Content] = []
    saved_summary = geminiaa.load_saved_summary()
    if saved_summary:
        history.append(
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=f"Saved summary of an earlier chat:\n{saved_summary}"
                    )
                ],
            )
        )

    with genai.Client(api_key=api_key) as google_client:
        async with google_client.aio as gemini:
            async with Client(geminiaa.MCP_SERVER_URL) as mcp:
                tools = geminiaa.get_mcp_tools(await mcp.list_tools())
                STATE.prompt_queue = asyncio.Queue()
                with STATE.lock:
                    STATE.ready = True
                    STATE.error = None
                STATE.ready_event.set()

                while True:
                    prompt = await STATE.prompt_queue.get()
                    try:
                        answer = await geminiaa.run_chat_turn(
                            prompt,
                            history,
                            mcp,
                            gemini,
                            tools,
                            on_event=STATE.add_event,
                            select_location=_select_location,
                        )
                        STATE.add_message("assistant", answer)
                        STATE.add_event("assistant", {"text": answer})
                    except Exception as error:
                        STATE.add_event("error", {"message": str(error)})
                    finally:
                        with STATE.lock:
                            STATE.busy = False


async def _select_location(candidates: list[str]) -> str | None:
    future = asyncio.get_running_loop().create_future()
    with STATE.lock:
        STATE.location_future = future
    try:
        return await future
    finally:
        with STATE.lock:
            STATE.location_future = None


async def _resolve_location(location: str | None) -> None:
    with STATE.lock:
        future = STATE.location_future
    if future is not None and not future.done():
        future.set_result(location)


def _worker() -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    STATE.loop = loop
    try:
        loop.run_until_complete(_chat_service())
    except Exception as error:
        with STATE.lock:
            STATE.error = str(error)
            STATE.ready = False
        STATE.add_event("error", {"message": str(error)})
        STATE.ready_event.set()
    finally:
        loop.close()


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        payload = json.dumps(data, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            payload = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif path == "/api/state":
            self._send_json(200, STATE.snapshot())
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in {"/api/chat", "/api/location"}:
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 100_000:
                raise ValueError("Request body must be between 1 and 100000 bytes.")
            body = json.loads(self.rfile.read(length))
            prompt = body.get("prompt") if isinstance(body, dict) else None
            if not isinstance(prompt, str) or not prompt.strip():
                if path == "/api/chat":
                    raise ValueError("Enter a message before sending.")
            if path == "/api/chat":
                prompt = prompt.strip()
            else:
                location = body.get("location") if isinstance(body, dict) else None
                if location is not None and (
                    not isinstance(location, str) or not location.strip()
                ):
                    raise ValueError("Choose a candidate, type a city, or cancel.")
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json(400, {"error": str(error)})
            return

        if path == "/api/location":
            with STATE.lock:
                if STATE.loop is None or STATE.location_future is None:
                    self._send_json(409, {"error": "There is no location choice pending."})
                    return
                loop = STATE.loop
            try:
                asyncio.run_coroutine_threadsafe(
                    _resolve_location(location.strip() if isinstance(location, str) else None),
                    loop,
                ).result(timeout=2)
            except Exception as error:
                self._send_json(503, {"error": f"Could not select location: {error}"})
                return
            self._send_json(200, {"accepted": True})
            return

        with STATE.lock:
            if not STATE.ready or STATE.loop is None or STATE.prompt_queue is None:
                self._send_json(503, {"error": STATE.error or "Chat is still starting."})
                return
            if STATE.busy:
                self._send_json(409, {"error": "A message is already being processed."})
                return
            STATE.busy = True
            STATE.error = None
            loop = STATE.loop
            prompt_queue = STATE.prompt_queue

        STATE.add_message("user", prompt)
        try:
            asyncio.run_coroutine_threadsafe(prompt_queue.put(prompt), loop).result(
                timeout=2
            )
        except Exception as error:
            with STATE.lock:
                STATE.busy = False
            with STATE.lock:
                STATE.messages = [
                    message
                    for message in STATE.messages
                    if not (
                        message["role"] == "user"
                        and message["text"] == prompt
                        and message["id"] == STATE.message_id
                    )
                ]
            self._send_json(503, {"error": f"Could not queue message: {error}"})
            return

        self._send_json(202, {"accepted": True})

    def log_message(self, format: str, *args: Any) -> None:
        return


def run() -> None:
    threading.Thread(target=_worker, name="gemini-mcp-service", daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    url = "http://127.0.0.1:8765"
    print(f"Gemini + MCP flow UI: {url}")
    print("Press Ctrl+C to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping flow UI.")
    finally:
        server.server_close()
