"""Authenticated public MCP ingress; preserve the existing private MCP listener."""
import asyncio
import hashlib
import hmac
import os
import re
import signal
import subprocess
import sys
from contextlib import asynccontextmanager

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

UPSTREAM = "http://127.0.0.1:8000/mcp"
MAX_BODY = 24 * 1024 * 1024
REQUEST_HEADERS = {"accept", "content-type", "mcp-session-id", "mcp-protocol-version", "last-event-id"}
RESPONSE_HEADERS = {"content-type", "mcp-session-id", "mcp-protocol-version", "cache-control", "retry-after", "x-accel-buffering"}

def authorized(request: Request) -> bool:
    expected = os.environ.get("CLAUDE_API_KEY_SHA256", "")
    values = request.headers.getlist("authorization")
    if not re.fullmatch(r"[a-f0-9]{64}", expected) or len(values) != 1:
        return False
    scheme, sep, token = values[0].partition(" ")
    if scheme.lower() != "bearer" or not sep or not token or len(token) > 256:
        return False
    actual = hashlib.sha256(token.encode()).hexdigest()
    return hmac.compare_digest(actual, expected)

@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5, read=None, write=60, pool=10),
                                 trust_env=False, follow_redirects=False) as client:
        app.state.client = client
        yield

async def proxy(request: Request):
    if not authorized(request):
        return Response("Unauthorized", status_code=401,
                        headers={"WWW-Authenticate": 'Bearer realm="Cookidoo MCP"'})
    # Explicit, fixed upstream; never forward client credentials or proxy headers.
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY:
            return Response("Payload too large", status_code=413)
        body.extend(chunk)
    headers = {k: v for k, v in request.headers.items() if k.lower() in REQUEST_HEADERS}
    headers["accept-encoding"] = "identity"
    client = request.app.state.client
    try:
        upstream = await client.send(client.build_request(
            request.method, UPSTREAM, headers=headers, content=bytes(body)
        ), stream=True)
    except httpx.HTTPError:
        return Response("MCP temporarily unavailable", status_code=503)
    response_headers = {k: v for k, v in upstream.headers.items() if k.lower() in RESPONSE_HEADERS}
    async def stream():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()
    return StreamingResponse(stream(), status_code=upstream.status_code, headers=response_headers)

async def health(request: Request):
    return Response("OK", media_type="text/plain")

app = Starlette(routes=[
    Route("/mcp", proxy, methods=["GET", "POST", "DELETE"]),
    Route("/health", health, methods=["GET"]),
], lifespan=lifespan)

async def run():
    # Keep the original CLI invocation and private address unchanged.
    backend = subprocess.Popen([
        os.path.join(os.path.dirname(sys.executable), "fastmcp"), "run", "/app/server.py",
        "--transport", "http", "--host", "0.0.0.0", "--port", "8000", "--path", "/mcp",
    ])
    config = uvicorn.Config(app, host="0.0.0.0", port=8080, access_log=False,
                            log_level="info", proxy_headers=False)
    server = uvicorn.Server(config)
    async def monitor():
        while backend.poll() is None and not server.should_exit:
            await asyncio.sleep(.5)
        if backend.poll() is not None:
            server.should_exit = True
    task = asyncio.create_task(monitor())
    try:
        await server.serve()
    finally:
        task.cancel()
        if backend.poll() is None:
            backend.terminate()
            try:
                await asyncio.to_thread(backend.wait, 10)
            except subprocess.TimeoutExpired:
                backend.kill()
                backend.wait()
    if backend.returncode not in (0, -signal.SIGTERM, None):
        raise SystemExit(1)

if __name__ == "__main__":
    asyncio.run(run())
