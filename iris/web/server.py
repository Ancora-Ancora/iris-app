"""The local HTTP server between one live Conversation and its page.

Only this computer may reach it, and only its own page may act: another page open in the same
browser can send requests here too, and they are refused.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocketClose

from iris.live_conversation import Busy, Closed, LiveConversation
from iris.web.view import page

_STATIC = Path(__file__).parent / "static"
_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
        "img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class _Protection:
    """Refuses who may not reach the application, and puts the security headers on every answer."""

    def __init__(self, app: ASGIApp, port: int) -> None:
        self._app = app
        self._hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":
            await WebSocketClose()(scope, receive, send)
            return

        async def send_protected(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(_SECURITY_HEADERS)
            await send(message)

        app = self._app if self._allowed(scope) else Response(status_code=403)
        await app(scope, receive, send_protected)

    def _allowed(self, scope: Scope) -> bool:
        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        if len(hosts) != 1 or hosts[0] not in self._hosts:
            return False
        if scope["method"] in ("GET", "HEAD"):
            return True
        return headers.getlist("origin") == [f"http://{hosts[0]}"]


class _ProtectedApp(FastAPI):
    """The application inside its protection.

    `add_middleware` would leave outside the handler of unexpected errors, whose answers would
    then go without the security headers.
    """

    def __init__(self, port: int) -> None:
        super().__init__(openapi_url=None, docs_url=None, redoc_url=None)
        self._port = port

    def build_middleware_stack(self) -> ASGIApp:
        return _Protection(super().build_middleware_stack(), self._port)


class _Body(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _NewRequest(_Body):
    conversation: str
    text: str
    keep: bool


class _NewConversation(_Body):
    conversation: str


def _refusal(status: int, code: str) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status)


def create_app(live: LiveConversation, port: int) -> FastAPI:
    """The application that serves the page of `live` at `port` of this computer."""
    app = _ProtectedApp(port)
    app.mount("/static", StaticFiles(directory=_STATIC))

    @app.exception_handler(Busy)
    def busy(request: Request, error: Exception) -> JSONResponse:
        return _refusal(409, "busy")

    @app.exception_handler(Closed)
    def closed(request: Request, error: Exception) -> JSONResponse:
        return _refusal(409, "closed")

    @app.exception_handler(400)  # a body that cannot even be decoded
    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, error: Exception) -> JSONResponse:
        return _refusal(422, "invalid")  # the error would repeat the received text

    @app.get("/")
    def start() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    @app.get("/api/conversation")
    def state() -> JSONResponse:
        return JSONResponse(page(live.state()))

    @app.post("/api/requests")
    def ask(body: _NewRequest) -> JSONResponse:
        try:
            live.ask(body.conversation, body.text, protected=body.keep)
        except ValueError:
            return _refusal(422, "blank")
        return state()

    @app.post("/api/conversation")
    def restart(body: _NewConversation) -> JSONResponse:
        live.restart(body.conversation)
        return state()

    return app
