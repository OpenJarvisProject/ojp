#!/usr/bin/env python3
# Stand-in for llama-server, for tests and screenshots: answers at once with a set reply chosen by
# words in the last user message ("slow" streams for 10 s, "dark" asks to run a command, "phonetool" calls
# phone_test). Takes llama-server's arguments and ignores most.
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[sys.argv.index("--port") + 1])

REPLIES = {
    "list": "Here is a test of my capabilities:\n\n1. `get_time`: returned the date: **Tuesday, December 22, 2026, 11:52 AM**.\n\n2. `calculate`: computed **2 + 2 = 4**.\n\n3. `system_status`: memory, disk space, processor load and uptime.\n\n4. `check_command`: ran `df -h` to check disk use.\n\nI left out `volume`, `mute`, `open_app` and `media` because they change things.",
    "long": "The command was `ffprobe -v error -show_entries format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate -of default=noprint_wrappers=1 '/home/someone/Videos/Some-Folder/7e30035cb616f6d963ba7134c620c04e7e30035cb616f6d963ba.mp4'` and the page was https://example.com/a/very/long/address/that/does/not/break/anywhere/at/all/because/it/has/no/spaces/in/it/whatsoever.html",
    "code": "Run this:\n\n```\nsudo pacman -S ffmpeg mediainfo\nsystemctl --user restart ojpd\n```\n\n> Quoted text here.\n\n### A heading\n\nSome **bold** and *italic* text, and a [link](https://example.com).",
}

def reply_for(body):
    last = next((m for m in reversed(body.get("messages", [])) if m.get("role") == "user"), {})
    text = last.get("content") if isinstance(last.get("content"), str) else json.dumps(last.get("content"))
    for word, reply in REPLIES.items():
        if word in (text or "").lower():
            return reply
    return "Hello! This is a stand-in model: say list, long or code for sample replies."

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not self.path.startswith("/v1/chat/completions"):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}"); return
        text = reply_for(body)
        msgs = body.get("messages", [])
        last = msgs[-1] if msgs else {}
        if last.get("role") == "user" and "phonetool" in json.dumps(last).lower():
            call = {"index": 0, "id": "p1", "type": "function", "function": {"name": "phone_test", "arguments": "{}"}}
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [call]}, 'finish_reason': None}]})}\n\n".encode())
            self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n'); return
        if last.get("role") == "user" and "slow" in json.dumps(last).lower() and body.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            try:
                for i in range(40):
                    chunk = {"choices": [{"delta": {"content": f"word{i} "}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode()); self.wfile.flush(); time.sleep(0.25)
                self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if last.get("role") == "user" and "flashlight" in json.dumps(last).lower():
            call = {"index": 0, "id": "f1", "type": "function", "function": {"name": "flashlight", "arguments": json.dumps({"state": "on"})}}
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [call]}, 'finish_reason': None}]})}\n\n".encode())
            self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n'); return
        if last.get("role") == "tool":
            text = "Result: " + str(last.get("content"))[:200]
        if "dark" in text.lower() or ("dark" in json.dumps(msgs[-1:]).lower() and msgs and msgs[-1].get("role") == "user"):
            call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "plasma-apply-colorscheme BreezeDark"})}}
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [call]}, 'finish_reason': None}]})}\n\n".encode())
            self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n'); return
        if not body.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}).encode()); return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for i in range(0, len(text), 24):
            chunk = {"choices": [{"delta": {"content": text[i:i + 24]}, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode()); self.wfile.flush(); time.sleep(0.01)
        self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
