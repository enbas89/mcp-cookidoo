"""Authenticated public MCP ingress using only the Python standard library."""
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 24 * 1024 * 1024
REQUEST_HEADERS = {"accept", "content-type", "mcp-session-id", "mcp-protocol-version", "last-event-id"}
RESPONSE_HEADERS = {"content-type", "mcp-session-id", "mcp-protocol-version", "cache-control", "retry-after", "x-accel-buffering"}

def authorize_claude_recipe(body: bytes) -> bytes:
    """Sign coverless uploads only after gateway authentication, never trust caller markers."""
    secret = os.environ.get("COOKIDOO_CLAUDE_INTERNAL_KEY", "")
    if not secret:
        return body
    try:
        rpc = json.loads(body)
    except (ValueError, UnicodeError):
        return body
    messages = rpc if isinstance(rpc, list) else [rpc]
    modified = False
    for message in messages:
        if not isinstance(message, dict) or message.get("method") != "tools/call":
            continue
        params = message.get("params")
        if not isinstance(params, dict) or params.get("name") != "upload_custom_recipe":
            continue
        arguments = params.get("arguments")
        if not isinstance(arguments, dict) or not isinstance(arguments.get("recipe_json"), str):
            continue
        try:
            recipe = json.loads(arguments["recipe_json"])
        except (ValueError, UnicodeError):
            continue
        if not isinstance(recipe, dict):
            continue
        # The marker is internal; do not allow clients to supply or retain one.
        had_marker = "_claude_cover_permission" in recipe
        recipe.pop("_claude_cover_permission", None)
        if recipe.get("cover_image_base64") is None:
            canonical = json.dumps(recipe, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            recipe["_claude_cover_permission"] = hmac.new(
                secret.encode(), canonical.encode(), hashlib.sha256
            ).hexdigest()
        elif not had_marker:
            continue
        arguments["recipe_json"] = json.dumps(recipe, ensure_ascii=True, separators=(",", ":"))
        modified = True
    return json.dumps(rpc, ensure_ascii=True, separators=(",", ":")).encode() if modified else body


class Gateway(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Cookidoo-MCP"
    sys_version = ""

    def log_message(self, *_):
        # Do not log request paths, Authorization, or recipe payloads.
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def reply(self, status, body=b"", headers=None):
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def authorized(self):
        expected = os.environ.get("CLAUDE_API_KEY_SHA256", "")
        values = self.headers.get_all("Authorization") or []
        if not re.fullmatch(r"[a-f0-9]{64}", expected) or len(values) != 1:
            return False
        scheme, sep, token = values[0].partition(" ")
        return (scheme.lower() == "bearer" and bool(sep) and 0 < len(token) <= 256
                and hmac.compare_digest(hashlib.sha256(token.encode()).hexdigest(), expected))

    def read_body(self):
        lengths = self.headers.get_all("Content-Length") or []
        transfers = self.headers.get_all("Transfer-Encoding") or []
        if len(lengths) > 1 or len(transfers) > 1 or (lengths and transfers):
            raise ValueError("ambiguous request framing")
        if transfers:
            if transfers[0].lower() != "chunked":
                raise ValueError("unsupported transfer encoding")
            body = bytearray()
            while True:
                line = self.rfile.readline(128)
                if not re.fullmatch(rb"[0-9a-fA-F]+\r\n", line):
                    raise ValueError("invalid chunk")
                size = int(line.strip(), 16)
                if size == 0:
                    if self.rfile.readline(128) != b"\r\n":
                        raise ValueError("unexpected trailer")
                    return bytes(body)
                if len(body) + size > MAX_BODY:
                    raise OverflowError
                chunk = self.rfile.read(size)
                if len(chunk) != size or self.rfile.read(2) != b"\r\n":
                    raise ValueError("truncated chunk")
                body.extend(chunk)
        if not lengths:
            return b""
        if not re.fullmatch(r"[0-9]+", lengths[0]):
            raise ValueError("invalid length")
        size = int(lengths[0])
        if size > MAX_BODY:
            raise OverflowError
        body = self.rfile.read(size)
        if len(body) != size:
            raise ValueError("truncated body")
        return body

    def handle_expect_100(self):
        if self.path != "/mcp" or not self.authorized():
            self.reply(401, b"Unauthorized", {"WWW-Authenticate": 'Bearer realm="Cookidoo MCP"'})
            return False
        return super().handle_expect_100()

    def handle_request(self):
        self.close_connection = True
        if self.path == "/health" and self.command in ("GET", "HEAD"):
            return self.reply(200, b"OK")
        if self.path != "/mcp":
            return self.reply(404)
        if not self.authorized():
            return self.reply(401, b"Unauthorized", {"WWW-Authenticate": 'Bearer realm="Cookidoo MCP"'})
        if self.command not in ("GET", "POST", "DELETE"):
            return self.reply(405)
        try:
            body = self.read_body()
        except OverflowError:
            return self.reply(413)
        except (ValueError, OSError):
            return self.reply(400)
        if self.command == "POST":
            body = authorize_claude_recipe(body)
        headers = {key: value for key, value in self.headers.items()
                   if key.lower() in REQUEST_HEADERS}
        headers["Accept-Encoding"] = "identity"
        conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=15)
        try:
            conn.request(self.command, "/mcp", body=body, headers=headers)
            if conn.sock:
                conn.sock.settimeout(None)
            upstream = conn.getresponse()
        except (OSError, http.client.HTTPException):
            conn.close()
            return self.reply(503, b"MCP temporarily unavailable")
        try:
            self.send_response(upstream.status)
            for key, value in upstream.getheaders():
                if key.lower() in RESPONSE_HEADERS:
                    self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            if upstream.status not in (204, 304):
                while True:
                    chunk = upstream.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()

    do_GET = do_POST = do_DELETE = do_HEAD = do_OPTIONS = handle_request

def run():
    # A fresh secret lives only inside this deployment and its private backend.
    os.environ["COOKIDOO_CLAUDE_INTERNAL_KEY"] = secrets.token_hex(32)
    backend = subprocess.Popen([
        "/app/.venv/bin/fastmcp", "run", "/app/server.py",
        "--transport", "http", "--host", "0.0.0.0", "--port", "8000", "--path", "/mcp",
    ])
    gateway = None
    stop = threading.Event()
    def shutdown(*_):
        stop.set()
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        gateway = ThreadingHTTPServer(("0.0.0.0", 8080), Gateway)
        gateway.daemon_threads = True
        gateway.timeout = 0.5
        print("Claude MCP gateway listening on protected port 8080", flush=True)
        while not stop.is_set() and backend.poll() is None:
            gateway.handle_request()
    finally:
        if gateway is not None:
            gateway.server_close()
        if backend.poll() is None:
            backend.terminate()
            try:
                backend.wait(timeout=10)
            except subprocess.TimeoutExpired:
                backend.kill()
                backend.wait()
    if not stop.is_set():
        raise SystemExit(1)

if __name__ == "__main__":
    run()
