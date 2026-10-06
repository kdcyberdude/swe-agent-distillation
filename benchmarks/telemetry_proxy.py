"""Forward a local model API while recording per-request token usage."""

from __future__ import annotations

import argparse
import http.client
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def usage_from_event(event: dict) -> dict | None:
    if event.get("type") == "response.completed":
        return event.get("response", {}).get("usage")
    if event.get("type") == "message_start":
        return event.get("message", {}).get("usage")
    if "usage" in event:
        return event.get("usage")
    return None


def system_text(content: object) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(part, dict) and part.get("type") == "text"
                                         and isinstance(part.get("text"), str) for part in content):
        return "\n".join(part["text"] for part in content)
    return None


def request_parameters(request: dict) -> dict:
    """Keep generation settings and request shape, never message contents."""
    keys = (
        "model", "max_tokens", "max_completion_tokens", "max_output_tokens",
        "temperature", "top_p", "top_k", "min_p", "presence_penalty",
        "frequency_penalty", "repetition_penalty", "length_penalty", "n", "seed",
        "stop", "stop_sequences", "stream", "stream_options", "reasoning_effort",
        "effort", "parallel_tool_calls", "logprobs", "top_logprobs",
    )
    result = {}
    for key in keys:
        if key not in request:
            continue
        value = request[key]
        if key in ("stop", "stop_sequences"):
            if isinstance(value, str):
                result[key] = value[:128]
            elif isinstance(value, list) and all(
                isinstance(item, (str, int, float, bool)) or item is None for item in value
            ):
                result[key] = [item[:128] if isinstance(item, str) else item for item in value[:20]]
        elif key == "stream_options" and isinstance(value, dict):
            settings = {name: value[name] for name in ("include_usage", "include_obfuscation")
                        if isinstance(value.get(name), bool)}
            if settings:
                result[key] = settings
        elif isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value[:256] if isinstance(value, str) else value
    for key in ("reasoning", "thinking"):
        value = request.get(key)
        if isinstance(value, dict):
            settings = {name: value[name] for name in
                        ("type", "effort", "summary", "budget_tokens", "max_tokens")
                        if name in value and isinstance(value[name], (str, int, float, bool))}
            settings = {name: setting[:128] if isinstance(setting, str) else setting
                        for name, setting in settings.items()}
            if settings:
                result[key] = settings
    response_format = request.get("response_format")
    if isinstance(response_format, dict):
        schema = response_format.get("json_schema")
        result["response_format"] = {
            "type": response_format.get("type")[:128]
            if isinstance(response_format.get("type"), str) else None,
            "schema_name": schema.get("name")[:128]
            if isinstance(schema, dict) and isinstance(schema.get("name"), str) else None,
        }
    tools = request.get("tools")
    if isinstance(tools, list):
        names = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            name = function.get("name") if isinstance(function, dict) else tool.get("name")
            if isinstance(name, str):
                names.append(name[:128])
        result["tools"] = {"count": len(tools), "names": names[:100]}
    tool_choice = request.get("tool_choice")
    if isinstance(tool_choice, (str, int, float, bool)) or tool_choice is None:
        if "tool_choice" in request:
            result["tool_choice"] = tool_choice[:128] if isinstance(tool_choice, str) else tool_choice
    elif isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        result["tool_choice"] = {
            key: tool_choice[key][:128] if isinstance(tool_choice[key], str) else tool_choice[key]
            for key in ("type", "name") if key in tool_choice
            and isinstance(tool_choice[key], (str, int, float, bool))
        }
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            result["tool_choice"]["function_name"] = function["name"][:128]
    messages = request.get("messages")
    if isinstance(messages, list):
        result["message_count"] = len(messages)
        result["message_roles"] = [message.get("role", "unknown")[:32]
                                    if isinstance(message.get("role"), str) else "unknown"
                                    for message in messages if isinstance(message, dict)]
    if isinstance(request.get("input"), list):
        result["input_item_count"] = len(request["input"])
    return result


def output_event(event: object) -> tuple[dict | None, dict]:
    if not isinstance(event, dict):
        return None, {}
    response = event.get("response") if isinstance(event.get("response"), dict) else event
    metadata = {
        key: response[key][:256] for key in ("id", "model")
        if isinstance(response.get(key), str)
    }
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        if isinstance(choices[0].get("finish_reason"), str):
            metadata["finish_reason"] = choices[0]["finish_reason"][:128]
    if isinstance(response.get("stop_reason"), str):
        metadata["finish_reason"] = response["stop_reason"][:128]
    delta = event.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("stop_reason"), str):
        metadata["finish_reason"] = delta["stop_reason"][:128]
    event_type = event.get("type")
    is_output = isinstance(event_type, str) and (
        event_type.endswith(".delta") or event_type == "content_block_delta"
    )
    return usage_from_event(event), {**metadata, "is_output_event": is_output}


class ProxyHandler(BaseHTTPRequestHandler):
    server: "ProxyServer"
    protocol_version = "HTTP/1.0"

    def do_GET(self) -> None:
        self.forward()

    def do_POST(self) -> None:
        self.forward()

    def forward(self) -> None:
        started = time.monotonic()
        started_at = datetime.now(timezone.utc).isoformat()
        call_id = str(uuid.uuid4())
        upstream = self.server.upstream
        prefix = upstream.path.rstrip("/")
        target = self.path if self.path.startswith(prefix + "/") else prefix + self.path
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        requested_parameters = {}
        forwarded_parameters = {}
        mapped_effort = False
        request_roles = None
        normalized_system_messages = 0
        system_content_shapes = None
        request = None
        if self.command == "POST":
            try:
                request = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                request = None
        if isinstance(request, dict):
            requested_parameters = request_parameters(request)
            messages = request.get("messages")
            if isinstance(messages, list):
                request_roles = [message.get("role", "unknown")[:32]
                                 if isinstance(message.get("role"), str) else "unknown"
                                 for message in messages if isinstance(message, dict)]
            if self.server.map_high_to_xhigh and request.get("reasoning_effort") == "high":
                request["reasoning_effort"] = "xhigh"
                mapped_effort = True
            if self.server.normalize_system_messages and "messages" in request:
                messages = request["messages"]
                system_messages = [message for message in messages if message.get("role") == "system"]
                system_content_shapes = [
                    [part.get("type")[:64] if isinstance(part, dict) and isinstance(part.get("type"), str)
                     else type(part).__name__
                     for part in message["content"]]
                    if isinstance(message.get("content"), list) else type(message.get("content")).__name__
                    for message in system_messages
                ]
                if len(system_messages) > 1 or (system_messages and messages[0] is not system_messages[0]):
                    contents = [system_text(message.get("content")) for message in system_messages]
                    if all(content is not None for content in contents):
                        combined = system_messages[0].copy()
                        combined["content"] = "\n\n".join(contents)
                        request["messages"] = [combined] + [message for message in messages
                                                              if message.get("role") != "system"]
                        normalized_system_messages = len(system_messages)
            if mapped_effort or normalized_system_messages:
                body = json.dumps(request).encode()
            forwarded_parameters = request_parameters(request)
        headers = {
            key: value for key, value in self.headers.items()
            if key.lower() not in {"host", "connection", "content-length", "accept-encoding",
                                   "transfer-encoding", "x-benchmark-run-metadata",
                                   "x-benchmark-call-id"}
        }
        headers["Accept-Encoding"] = "identity"
        parent_call_id = self.headers.get("X-Benchmark-Call-ID")
        if self.server.run_metadata:
            headers["X-Benchmark-Call-ID"] = call_id
        status = 502
        usage = None
        response_metadata = {}
        error = None
        state = {"response_bytes": 0, "response_chunks": 0,
                 "first_response_chunk_seconds": None, "first_output_event_seconds": None,
                 "stream_event_count": 0}
        state_lock = threading.Lock()
        stop_progress = threading.Event()

        def base_event(event_type: str) -> dict:
            return {
                "schema_version": 1,
                "event": event_type,
                "call_id": call_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "started_at": started_at,
                "method": self.command,
                "path": urlsplit(self.path).path,
                "api_kind": api_kind(self.path),
                "request_body_bytes": len(body),
                "requested_parameters": requested_parameters,
                "forwarded_parameters": forwarded_parameters,
                "mapped_high_to_xhigh": mapped_effort,
                "request_roles": request_roles,
                "normalized_system_messages": normalized_system_messages,
                "system_content_shapes": system_content_shapes,
                "run": self.server.run_metadata,
                "parent_call_id": parent_call_id,
            }

        def record_progress() -> None:
            while not stop_progress.wait(self.server.progress_interval):
                with state_lock:
                    snapshot = state.copy()
                self.server.write_event({
                    **base_event("model_call_progress"),
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    **snapshot,
                })

        progress_thread = None
        if self.command == "POST":
            self.server.write_event(base_event("model_call_started"))
            progress_thread = threading.Thread(target=record_progress, daemon=True)
            progress_thread.start()
        connection = None
        try:
            connection = http.client.HTTPConnection(upstream.hostname, upstream.port, timeout=86400)
            connection.request(self.command, target, body=body if self.command == "POST" else None,
                               headers=headers)
            response = connection.getresponse()
            status = response.status
            self.send_response(status)
            for key, value in response.getheaders():
                if key.lower() not in {"connection", "content-length", "transfer-encoding", "content-encoding"}:
                    self.send_header(key, value)
            self.end_headers()
            chunks = bytearray()
            while chunk := response.read1(65536):
                chunk_time = time.monotonic() - started
                with state_lock:
                    state["response_chunks"] += 1
                    state["response_bytes"] += len(chunk)
                    if state["first_response_chunk_seconds"] is None:
                        state["first_response_chunk_seconds"] = round(chunk_time, 3)
                self.wfile.write(chunk)
                self.wfile.flush()
                chunks.extend(chunk)
                if b"\n" not in chunks:
                    continue
                lines = chunks.split(b"\n")
                chunks = bytearray(lines.pop())
                for line in lines:
                    payload = line[6:] if line.startswith(b"data: ") else line
                    if payload.startswith(b"{"):
                        try:
                            call_usage, metadata = output_event(json.loads(payload))
                            usage = (usage or {}) | (call_usage or {})
                            response_metadata.update({key: value for key, value in metadata.items()
                                                      if key != "is_output_event"})
                            with state_lock:
                                state["stream_event_count"] += 1
                                if metadata.get("is_output_event") and state["first_output_event_seconds"] is None:
                                    state["first_output_event_seconds"] = round(time.monotonic() - started, 3)
                        except json.JSONDecodeError:
                            pass
            if chunks.startswith(b"{"):
                try:
                    call_usage, metadata = output_event(json.loads(chunks))
                    usage = (usage or {}) | (call_usage or {})
                    response_metadata.update({key: value for key, value in metadata.items()
                                              if key != "is_output_event"})
                except json.JSONDecodeError:
                    pass
            connection.close()
        except (OSError, http.client.HTTPException) as exc:
            error = {"type": type(exc).__name__, "message": str(exc)[:1000]}
            if status == 502:
                payload = json.dumps({"error": str(exc)}).encode()
                try:
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass
        finally:
            if progress_thread is not None:
                stop_progress.set()
                progress_thread.join(timeout=1)
            if connection is not None:
                connection.close()
            self.close_connection = True
            if self.command == "POST":
                with state_lock:
                    snapshot = state.copy()
                event_type = "model_call_failed" if error or status >= 400 else "model_call_completed"
                self.server.write_event({
                    **base_event(event_type),
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "status": status,
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    **snapshot,
                    "response": response_metadata,
                    "usage": usage,
                    "error": error,
                })

    def log_message(self, format: str, *args: object) -> None:
        return


class ProxyServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], upstream: str, log_path: Path,
                 map_high_to_xhigh: bool = False, normalize_system_messages: bool = False,
                 run_metadata: dict | None = None, progress_interval: int = 30):
        super().__init__(address, ProxyHandler)
        self.upstream = urlsplit(upstream)
        if self.upstream.scheme != "http" or not self.upstream.hostname:
            raise ValueError("The telemetry upstream must be a local HTTP URL")
        self.log_path = log_path
        self.map_high_to_xhigh = map_high_to_xhigh
        self.normalize_system_messages = normalize_system_messages
        self.run_metadata = run_metadata or {}
        self.progress_interval = progress_interval
        self.log_lock = threading.Lock()

    def write_event(self, event: dict) -> None:
        with self.log_lock, self.log_path.open("a") as log:
            log.write(json.dumps(event) + "\n")


def api_kind(path: str) -> str:
    route = urlsplit(path).path.rstrip("/")
    if route.endswith("/chat/completions"):
        return "chat_completions"
    return {"responses": "responses", "messages": "messages", "completions": "completions"}.get(
        route.rsplit("/", 1)[-1], route or "unknown")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, help="Local model URL ending in /v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--map-high-to-xhigh", action="store_true")
    parser.add_argument("--normalize-system-messages", action="store_true")
    parser.add_argument("--metadata-json", default="{}")
    parser.add_argument("--progress-interval", type=int, default=30)
    args = parser.parse_args()
    metadata = json.loads(args.metadata_json)
    if not isinstance(metadata, dict):
        parser.error("--metadata-json must contain a JSON object")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    server = ProxyServer(("127.0.0.1", args.port), args.upstream, args.output,
                         args.map_high_to_xhigh, args.normalize_system_messages,
                         metadata, max(1, args.progress_interval))
    print(server.server_address[1], flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
