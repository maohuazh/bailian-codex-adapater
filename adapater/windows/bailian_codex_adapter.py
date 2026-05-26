#!/usr/bin/env python3
# Bailian Coding Plan Codex Adapter v0.13
# Translates OpenAI Responses API -> Bailian Chat Completions API
#
# Changes in v0.13:
#   - Model name mapping: auto-remap unsupported model names (e.g. gpt-5.4) to default
#
# Changes in v0.12:
#   - Log auto-cleanup: keep only last 3 days (TimedRotatingFileHandler + startup cleanup)
#   - Fix: filter non-function tools (web_search, namespace) and empty-name tools
#
# Changes in v0.11:
#   - Tool calling support: forward tools with format conversion,
#     parse tool_calls in response (streaming + non-streaming),
#     handle function_call / function_call_output in input
#
# Changes in v0.10:
#   - Log full request & response payloads
#
# Changes in v0.9:
#   - CRITICAL: rename event "response.done" -> "response.completed"
#
# Fixes in v0.3:
#   - Proper SSE sequence: response.created -> output_item.added -> output_text.delta -> output_item.done -> response.done
#   - Skip reasoning_content (thinking tokens), only emit content deltas
#   - Pure ASCII source, no encoding issues

import glob
import json
import logging
import logging.handlers
import os
import re
import time
import uuid
import urllib.request
import urllib.error
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"
PORT = 18667
UPSTREAM = "https://coding.dashscope.aliyuncs.com/v1/chat/completions"
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
LOG_FILE = os.path.join(LOG_DIR, "adapter.log")
LOG_RETENTION_DAYS = 3

# Model name mapping: Codex may send OpenAI model names unknown to Bailian.
# Map them to Bailian-supported models. The default fallback is applied
# when the model is not in BAILIAN_MODELS and no explicit mapping matches.
MODEL_MAP = {
    "gpt-5.4": "qwen3.6-plus",
    "gpt-5.5": "qwen3.6-plus",
    "gpt-5":   "qwen3.6-plus",
    "gpt-4o":  "qwen3.6-plus",
    "gpt-4.1": "qwen3.6-plus",
}
DEFAULT_MODEL = "qwen3.6-plus"

# Known Bailian-supported models — anything not in this set will be remapped.
BAILIAN_MODELS = {"qwen3.6-plus", "glm-5", "kimi-k2.5"}

os.makedirs(LOG_DIR, exist_ok=True)


def cleanup_old_logs():
    """Delete rotated log files older than LOG_RETENTION_DAYS days."""
    cutoff = datetime.now() - timedelta(days=LOG_RETENTION_DAYS)
    # Match rotated files like adapter.log.2026-05-24
    pattern = os.path.join(LOG_DIR, "adapter.log.*")
    removed = 0
    for path in glob.glob(pattern):
        try:
            # Extract date suffix from filename: adapter.log.YYYY-MM-DD
            basename = os.path.basename(path)
            m = re.match(r"adapter\.log\.(\d{4}-\d{2}-\d{2})$", basename)
            if not m:
                continue
            file_date = datetime.strptime(m.group(1), "%Y-%m-%d")
            if file_date < cutoff:
                os.remove(path)
                removed += 1
        except (ValueError, OSError):
            pass
    if removed:
        # Use print here because logger is not set up yet
        print(f"[cleanup] removed {removed} old log file(s) older than {cutoff.date()}")


# Clean up old logs BEFORE setting up the logger (so old files are gone)
cleanup_old_logs()

# Use TimedRotatingFileHandler: rotate at midnight, keep 2 backups = 3 days total
file_handler = logging.handlers.TimedRotatingFileHandler(
    LOG_FILE,
    when="midnight",
    interval=1,
    backupCount=LOG_RETENTION_DAYS - 1,  # current + (N-1) backups = N days
    encoding="utf-8",
)
file_handler.suffix = "%Y-%m-%d"  # adapter.log.2026-05-26

stream_handler = logging.StreamHandler()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[file_handler, stream_handler],
    force=True,  # override any existing config
)
logger = logging.getLogger("bailian-adapter")


def gen_id(prefix="resp"):
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _truncate(text, limit=4096):
    """Truncate text for logging. Shows full text if <= limit, else head+tail."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n... [truncated {len(text)-limit} chars] ...\n" + text[-half:]


def _log_payload(prefix, data, limit=4096):
    """Log a payload, converting to string and truncating if needed."""
    if isinstance(data, (dict, list)):
        text = json.dumps(data, ensure_ascii=False, indent=2)
    else:
        text = str(data)
    if len(text) <= limit:
        logger.info(f"[{prefix}]\n{text}")
    else:
        logger.info(f"[{prefix}]  (len={len(text)})\n{_truncate(text, limit)}")


def _flush_pending_tool_calls(pending, messages):
    """Flush collected function_call items as a single assistant message with tool_calls."""
    if pending:
        messages.append({"role": "assistant", "content": None, "tool_calls": pending})


def convert_input_to_messages(input_data):
    """Convert Responses API 'input' field to Chat Completions 'messages' list.

    Handles:
      - role-based messages (developer->system, user, assistant)
      - function_call items -> assistant message with tool_calls
      - function_call_output items -> tool message
    """
    if isinstance(input_data, str):
        return [{"role": "user", "content": input_data}]
    if isinstance(input_data, list):
        messages = []
        pending_tool_calls = []  # consecutive function_call items to group

        for item in input_data:
            if not isinstance(item, dict):
                _flush_pending_tool_calls(pending_tool_calls, messages)
                pending_tool_calls = []
                messages.append({"role": "user", "content": str(item)})
                continue

            item_type = item.get("type", "")

            # --- function_call_output -> tool message ---
            if item_type == "function_call_output":
                _flush_pending_tool_calls(pending_tool_calls, messages)
                pending_tool_calls = []
                messages.append({
                    "role": "tool",
                    "tool_call_id": item.get("call_id", ""),
                    "content": item.get("output", ""),
                })
                continue

            # --- function_call -> collect for grouping ---
            if item_type == "function_call":
                pending_tool_calls.append({
                    "id": item.get("call_id", ""),
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", ""),
                    },
                })
                continue

            # --- regular role-based message ---
            _flush_pending_tool_calls(pending_tool_calls, messages)
            pending_tool_calls = []

            role = item.get("role", "user")
            # OpenAI developer role -> system (Bailian only accepts system/assistant/user/tool/function)
            if role == "developer":
                role = "system"
            content = item.get("content", "")
            if isinstance(content, list):
                texts = []
                for c in content:
                    if c.get("type") == "input_text":
                        texts.append(c.get("text", ""))
                content = "\n".join(texts)
            messages.append({"role": role, "content": content})

        # flush any remaining tool calls
        _flush_pending_tool_calls(pending_tool_calls, messages)
        return messages
    return [{"role": "user", "content": str(input_data)}]


def convert_tools(tools):
    """Convert Responses API tools format to Chat Completions format.

    Codex (Responses API): {"type":"function","name":"bash","description":"...","parameters":{...}}
    Bailian (Chat API):   {"type":"function","function":{"name":"bash","description":"...","parameters":{...}}}
    If already in Chat format (has "function" key), pass through unchanged.

    Filters out:
      - web_search (no function name, not a chat tool)
      - namespace (not a callable function)
      - Anything with empty function name
    """
    if not tools:
        return None
    SUPPORTED_TYPES = {"function"}
    converted = []
    skipped = []
    for tool in tools:
        tool_type = tool.get("type", "")
        if tool_type not in SUPPORTED_TYPES:
            # namespace, web_search, etc. — not supported by Chat Completions
            fn_name = tool.get("name", tool_type)
            skipped.append(f"skip {tool_type}:{fn_name}")
            continue

        if "function" in tool:
            # Already in Chat Completions format
            fn = tool["function"]
            if not fn.get("name", "").strip():
                skipped.append("skip empty function name")
                continue
            converted.append(tool)
        else:
            # Convert from Responses API flat format
            name = tool.get("name", "").strip()
            if not name:
                skipped.append("skip empty name")
                continue
            fn = {"name": name}
            for key in ("description", "parameters", "strict"):
                if key in tool:
                    fn[key] = tool[key]
            converted.append({
                "type": "function",
                "function": fn,
            })

    if skipped:
        logger.info(f"[tools] filtered out: {skipped}")
    return converted if converted else None


def build_bailian_request(body):
    """Build request payload for Bailian Chat Completions API."""
    model = body.get("model", DEFAULT_MODEL)

    # --- Model name mapping ---
    original_model = model
    if model not in BAILIAN_MODELS:
        if model in MODEL_MAP:
            model = MODEL_MAP[model]
            logger.info(f"[model] mapped '{original_model}' -> '{model}' (explicit)")
        else:
            # Pattern-based fallback: any gpt-* or unknown model -> default
            model = DEFAULT_MODEL
            logger.warning(
                f"[model] unknown model '{original_model}', "
                f"falling back to default '{model}'"
            )

    messages = convert_input_to_messages(body.get("input", "Hello"))
    stream = body.get("stream", False)

    req = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }

    # --- DEBUG: log all top-level keys ---
    logger.info(f"[debug] top-level keys: {sorted(body.keys())}")

    # --- Tools (with format conversion) ---
    raw_tools = body.get("tools")
    logger.info(f"[tools] raw_tools type={type(raw_tools).__name__}  is_none={raw_tools is None}  len={len(raw_tools) if isinstance(raw_tools, list) else 'N/A'}")
    if raw_tools and isinstance(raw_tools, list) and len(raw_tools) > 0:
        logger.info(f"[tools] first tool keys: {list(raw_tools[0].keys())}  value preview: {json.dumps(raw_tools[0], ensure_ascii=False)[:200]}")
    tools = convert_tools(raw_tools)
    if tools:
        req["tools"] = tools
        logger.info(f"[tools]  forwarded {len(tools)} tool(s): {[t['function']['name'] for t in tools]}")
    else:
        # ALSO check if tools are embedded in input
        input_data = body.get("input", [])
        if isinstance(input_data, list):
            embedded_tools = [item for item in input_data if isinstance(item, dict) and item.get("type") == "function"]
            if embedded_tools:
                logger.info(f"[tools] found {len(embedded_tools)} tools embedded in input! Extracting...")
                converted = convert_tools(embedded_tools)
                if converted:
                    req["tools"] = converted
                    logger.info(f"[tools] forwarded {len(converted)} embedded tool(s): {[t['function']['name'] for t in converted]}")

    # --- Tool choice ---
    tool_choice = body.get("tool_choice")
    if tool_choice is not None:
        req["tool_choice"] = tool_choice

    # --- Parallel tool calls ---
    if "parallel_tool_calls" in body:
        req["parallel_tool_calls"] = body["parallel_tool_calls"]

    max_tokens = body.get("max_output_tokens")
    if max_tokens:
        req["max_tokens"] = max_tokens

    temperature = body.get("temperature")
    if temperature is not None:
        req["temperature"] = temperature

    top_p = body.get("top_p")
    if top_p is not None:
        req["top_p"] = top_p

    return req


def handle_non_stream(auth_header, bailian_req):
    """Handle non-streaming request. Returns (status_code, body_string)."""
    t0 = time.time()
    model = bailian_req.get("model", "?")
    msg_count = len(bailian_req.get("messages", []))
    logger.info(f"[non-stream] -> upstream  model={model}  messages={msg_count}")

    data = json.dumps(bailian_req).encode("utf-8")
    http_req = urllib.request.Request(UPSTREAM, data=data, method="POST")
    http_req.add_header("Content-Type", "application/json")
    http_req.add_header("Authorization", auth_header)

    try:
        with urllib.request.urlopen(http_req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        logger.error(f"[non-stream] upstream HTTP {e.code}  ({time.time()-t0:.1f}s)")
        return 502, json.dumps({"error": f"Upstream error {e.code}: {error_body}"})
    except Exception as e:
        logger.error(f"[non-stream] exception: {e}  ({time.time()-t0:.1f}s)")
        return 502, json.dumps({"error": str(e)})

    result = json.loads(raw)
    _log_payload("upstream_resp", result)
    choices = result.get("choices", [])
    content = ""
    tool_calls = []
    if choices:
        msg = choices[0].get("message", {})
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

    usage = result.get("usage", {})
    model = result.get("model", "")

    # Build output items: message (if text) + function_call items
    output = []
    if content:
        output.append({
            "id": gen_id("msg"),
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": content}],
        })
    for tc in tool_calls:
        fn = tc.get("function", {})
        output.append({
            "id": gen_id("fc"),
            "type": "function_call",
            "call_id": tc.get("id", ""),
            "name": fn.get("name", ""),
            "arguments": fn.get("arguments", ""),
            "status": "completed",
        })

    response = {
        "id": gen_id("resp"),
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": model,
        "output": output,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }
    dt = time.time() - t0
    logger.info(
        f"[non-stream] <- done  status=200  tokens={usage.get('total_tokens',0)}  "
        f"({dt:.1f}s)  text_len={len(content)}  tool_calls={len(tool_calls)}"
    )
    _log_payload("response", response, limit=2048)
    return 200, json.dumps(response, ensure_ascii=False)


def handle_stream(auth_header, bailian_req, wfile):
    """Handle streaming request: Bailian SSE -> OpenAI Responses API SSE.

    Supports both text output and function_call (tool call) output items.
    Uses a state machine to track content vs tool call streaming.
    """
    t0 = time.time()
    model = bailian_req.get("model", "?")
    msg_count = len(bailian_req.get("messages", []))
    logger.info(f"[stream] -> upstream  model={model}  messages={msg_count}")

    data = json.dumps(bailian_req).encode("utf-8")
    http_req = urllib.request.Request(UPSTREAM, data=data, method="POST")
    http_req.add_header("Content-Type", "application/json")
    http_req.add_header("Authorization", auth_header)
    http_req.add_header("Accept", "text/event-stream")

    response_id = gen_id("resp")
    model = bailian_req.get("model", "")

    # --- State machine ---
    next_output_index = 0               # shared output_index counter
    full_text = ""                      # accumulated text content
    content_output_index = None         # output_index of the text message item
    content_emitted = False             # have we sent output_item.added for text?
    content_done = False                # have we sent output_item.done for text?

    # tool_call_state: tc_index -> {id, name, call_id, output_index, arguments, started, done}
    tool_call_state = {}

    # --- Helper: send SSE event ---
    def write_event(event_name, obj):
        payload = json.dumps(obj, ensure_ascii=False)
        line = f"event: {event_name}\ndata: {payload}\n\n"
        wfile.write(line.encode("utf-8"))
        wfile.flush()

    # --- Helper: finalize text content item ---
    def finalize_content():
        nonlocal content_done
        if content_emitted and not content_done:
            content_done = True
            write_event("response.output_item.done", {
                "type": "response.output_item.done",
                "output_index": content_output_index,
                "item": {
                    "id": gen_id("msg"),
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": full_text}],
                },
            })

    # --- Helper: start emitting a tool call item ---
    def start_tool_call(tc_index):
        nonlocal next_output_index
        tc = tool_call_state[tc_index]
        if tc.get("started"):
            return
        # If content is in progress, finalize it first
        finalize_content()
        tc["output_index"] = next_output_index
        tc["started"] = True
        next_output_index += 1
        write_event("response.output_item.added", {
            "type": "response.output_item.added",
            "output_index": tc["output_index"],
            "item": {
                "id": gen_id("fc"),
                "type": "function_call",
                "call_id": tc.get("call_id", ""),
                "name": tc.get("name", ""),
                "arguments": "",
                "status": "in_progress",
            },
        })

    # --- Helper: finalize a tool call item ---
    def finalize_tool_call(tc_index):
        tc = tool_call_state[tc_index]
        if tc.get("done") or not tc.get("started"):
            return
        tc["done"] = True
        oi = tc["output_index"]
        args = tc.get("arguments", "")
        write_event("response.function_call_arguments.done", {
            "type": "response.function_call_arguments.done",
            "output_index": oi,
            "arguments": args,
        })
        write_event("response.output_item.done", {
            "type": "response.output_item.done",
            "output_index": oi,
            "item": {
                "id": gen_id("fc"),
                "type": "function_call",
                "call_id": tc.get("call_id", ""),
                "name": tc.get("name", ""),
                "arguments": args,
                "status": "completed",
            },
        })

    try:
        with urllib.request.urlopen(http_req, timeout=120) as resp:
            # 1. response.created
            write_event("response.created", {
                "type": "response.created",
                "response": {
                    "id": response_id,
                    "object": "response",
                    "created_at": int(time.time()),
                    "status": "in_progress",
                    "model": model,
                    "output": [],
                }
            })

            # --- SSE loop ---
            buffer = b""
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith(b"data: "):
                        line = line[6:]
                    if line == b"[DONE]":
                        break

                    try:
                        sse_data = json.loads(line.decode("utf-8"))
                    except json.JSONDecodeError:
                        continue

                    choices = sse_data.get("choices", [])
                    if not choices:
                        continue

                    delta = choices[0].get("delta", {})
                    finish_reason = choices[0].get("finish_reason")

                    # -- Text content --
                    content_delta = delta.get("content")
                    if content_delta:
                        if not content_emitted:
                            content_emitted = True
                            content_output_index = next_output_index
                            next_output_index += 1
                            write_event("response.output_item.added", {
                                "type": "response.output_item.added",
                                "output_index": content_output_index,
                                "item": {
                                    "id": gen_id("msg"),
                                    "type": "message",
                                    "role": "assistant",
                                    "status": "in_progress",
                                    "content": [],
                                },
                            })
                        full_text += content_delta
                        write_event("response.output_text.delta", {
                            "type": "response.output_text.delta",
                            "output_index": content_output_index,
                            "content_index": 0,
                            "delta": content_delta,
                        })

                    # -- Tool calls --
                    tool_calls = delta.get("tool_calls") or []
                    for tc in tool_calls:
                        tc_index = tc.get("index", 0)
                        if tc_index not in tool_call_state:
                            tool_call_state[tc_index] = {
                                "id": "",
                                "name": "",
                                "call_id": "",
                                "output_index": -1,
                                "arguments": "",
                                "started": False,
                                "done": False,
                            }
                        ts = tool_call_state[tc_index]

                        # Update id / call_id
                        if tc.get("id"):
                            ts["id"] = tc["id"]
                            ts["call_id"] = tc["id"]

                        # Update function name
                        fn = tc.get("function", {})
                        if fn.get("name"):
                            ts["name"] = fn["name"]

                        # Accumulate arguments
                        if fn.get("arguments"):
                            arg_delta = fn["arguments"]
                            ts["arguments"] += arg_delta
                            # Start the item if this is the first chunk
                            if not ts["started"]:
                                start_tool_call(tc_index)
                            # Emit argument delta
                            write_event("response.function_call_arguments.delta", {
                                "type": "response.function_call_arguments.delta",
                                "output_index": ts["output_index"],
                                "delta": arg_delta,
                            })

                    # -- Finish reason --
                    if finish_reason == "tool_calls":
                        for idx in sorted(tool_call_state.keys()):
                            finalize_tool_call(idx)
                    elif finish_reason == "stop":
                        finalize_content()

            # --- Post-loop: finalize anything still open ---
            finalize_content()
            for idx in sorted(tool_call_state.keys()):
                if tool_call_state[idx]["started"] and tool_call_state[idx].get("name"):
                    finalize_tool_call(idx)

            # --- Build output for response.completed ---
            output = []
            if full_text:
                output.append({
                    "id": gen_id("msg"),
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": full_text}],
                })
            for idx in sorted(tool_call_state.keys()):
                ts = tool_call_state[idx]
                if ts.get("name"):
                    output.append({
                        "id": gen_id("fc"),
                        "type": "function_call",
                        "call_id": ts.get("call_id", ""),
                        "name": ts["name"],
                        "arguments": ts.get("arguments", ""),
                        "status": "completed",
                    })

            # 4. response.completed
            write_event("response.completed", {
                "type": "response.completed",
                "response": {
                    "id": response_id,
                    "object": "response",
                    "created_at": int(time.time()),
                    "status": "completed",
                    "status_details": None,
                    "model": model,
                    "output": output,
                    "parallel_tool_calls": len(tool_call_state) > 1,
                    "previous_response_id": None,
                    "incomplete_details": None,
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    },
                }
            })

            wfile.flush()
            time.sleep(0.3)

            dt = time.time() - t0
            tc_names = [tool_call_state[idx].get("name", "?") for idx in sorted(tool_call_state.keys())]
            logger.info(
                f"[stream] <- done  text_len={len(full_text)}  "
                f"tool_calls={len(tool_call_state)} {tc_names}  ({dt:.1f}s)"
            )
            if full_text:
                _log_payload("stream_output", full_text, limit=2048)

    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        dt = time.time() - t0
        logger.error(f"[stream] upstream HTTP {e.code}  ({dt:.1f}s): {error_body[:200]}")
        write_event("error", {"type": "error", "error": f"Upstream error {e.code}: {error_body}"})
    except Exception as e:
        dt = time.time() - t0
        logger.error(f"[stream] exception: {e}  ({dt:.1f}s)")
        write_event("error", {"type": "error", "error": str(e)})


class BailianHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        """Redirect HTTP server logs to file logger."""
        logger.debug("%s - %s", self.client_address[0], format % args)

    def do_POST(self):
        t0 = time.time()
        if self.path != "/v1/responses":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":"Not Found"}')
            logger.warning(f"[req] 404 {self.path}  from {self.client_address[0]}")
            return

        content_length = int(self.headers.get("Content-Length", 0))
        body_raw = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            body = json.loads(body_raw.decode("utf-8"))
        except json.JSONDecodeError as e:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":"Invalid JSON"}')
            logger.warning(f"[req] 400 invalid JSON from {self.client_address[0]}: {e}")
            return

        auth_header = self.headers.get("Authorization", "")
        bailian_req = build_bailian_request(body)
        stream = bailian_req.get("stream", False)

        _log_payload("incoming", body)
        _log_payload("upstream_req", bailian_req)

        if not stream:
            status, body_str = handle_non_stream(auth_header, bailian_req)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(body_str.encode("utf-8"))
            dt = time.time() - t0
            logger.info(f"[req] POST /v1/responses  non-stream  status={status}  total={dt:.1f}s")
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            handle_stream(auth_header, bailian_req, self.wfile)
            dt = time.time() - t0
            logger.info(f"[req] POST /v1/responses  stream  total={dt:.1f}s")

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok","service":"bailian-codex-adapter","version":"0.13"}')


def main():
    logger.info("=" * 50)
    logger.info(f"Bailian Codex Adapter v0.13 starting on http://{HOST}:{PORT}")
    logger.info(f"Upstream: {UPSTREAM}")
    logger.info(f"Log file: {LOG_FILE}")
    logger.info("=" * 50)
    server = ThreadingHTTPServer((HOST, PORT), BailianHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
