"""The local HTTP server between one live Conversation and its page.

Only this computer may reach it, and only its own page may act: another page open in the same
browser can send requests here too, and they are refused.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import socket
import threading
import traceback
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.convertors import PathConvertor, register_url_convertor
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocketClose

from iris.config import ConfigError, Settings
from iris.files import LARGEST, Files, NotAttachable
from iris.harness.database import DatabaseError
from iris.live_conversation import Busy, Closed, LiveConversation, NotOpen, NotSaved, Unsaved
from iris.modes import list_modes, open_mode
from iris.runtime import reports
from iris.web.view import page, report_cases, report_list, settings_of, trace
from iris.workspace.workspace import Listing, Workspace, WorkspaceError

_log = logging.getLogger(__name__)

_ADDRESS = "127.0.0.1"  # never another: only this computer may reach the page
_DEFAULT_PORT = 8700
_LOWEST_PORT, _HIGHEST_PORT = 1024, 65535
_PORT = re.compile(r"[0-9]{1,5}")
_REPORTS = 20  # shown in the page
_FILES = 200  # of the Workspace, as the page says
_REFUSED_WITH = {"size": 413}  # an Attachment; for any other reason 422
_SECONDS_TO_END = 2  # for the answers in progress, once interrupted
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
    "Cross-Origin-Resource-Policy": "same-origin",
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
    attachments: list[str] = []  # the names given by `/api/attachments`


class _Decision(_Body):
    conversation: str
    number: int
    approve: bool


class _NewConversation(_Body):
    conversation: str
    saved: str | None = None  # the id of a saved one to open, in place of a new one


class _OtherMode(_Body):
    conversation: str
    mode: str  # its name


def _refusal(status: int, code: str) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status)


async def _body_within(request: Request, most: int) -> bytes | None:
    """The body, or None as soon as it is known to be longer."""
    declared = request.headers.get("content-length", "")
    if declared.isdecimal() and int(declared) > most:
        return None
    body = bytearray()
    async for piece in request.stream():
        body += piece
        if len(body) > most:
            return None
    return bytes(body)


def _listing(workspace: Workspace, logged: set[str]) -> Listing | None:
    """The newest files, or None: whatever keeps them from being read must not hide the Conversation.

    `logged` holds the faults already logged: the page asks again and again.
    """
    try:
        return workspace.files(_FILES)
    except WorkspaceError:  # no fault of the program: the page says it
        return None
    except Exception as error:
        fault = type(error).__name__
        if fault not in logged:
            logged.add(fault)
            _log.warning("the files of the workspace could not be listed: %s", fault)
        return None


def _hidden(parts: Iterable[str]) -> bool:
    return any(part.startswith(".") for part in parts)


def _file_at(workspace: Workspace | None, path: str) -> Path | None:
    """The file the page may give at `path`; None for all the rest, with no reason why."""
    if workspace is None or _hidden(path.split("/")):
        return None
    try:
        found = workspace.resolve(path)
        inside = found.relative_to(workspace.folder.resolve())  # a hidden folder above it hides nothing
    except (WorkspaceError, ValueError):  # the second when the folder was moved meanwhile
        return None
    if _hidden(inside.parts):  # where a link leads
        return None
    return found if os.path.isfile(found) else None  # unlike `Path.is_file`, never an error


class _AnyPath(PathConvertor):
    """Also one with line breaks, which a name can hold and `path` leaves to no route."""

    regex = "(?s:.*)"


register_url_convertor("any_path", _AnyPath())


class _Download(FileResponse):
    """A file that is opened only once the handler has returned: one that cannot be opened then is not there."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        started = False

        async def send_noting(message: Message) -> None:
            nonlocal started
            started = True
            await send(message)

        try:
            await super().__call__(scope, receive, send_noting)
        except (OSError, RuntimeError):  # the second is how a file gone meanwhile is told
            if started:
                raise
            raise LookupError("no file") from None


def create_app(
    live: LiveConversation,
    port: int,
    files: Files | None = None,
    workspace: Workspace | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """The application that serves the page of `live` at `port` of this computer.

    `files` keeps what the page attaches, `workspace` holds the files IRIS reads and writes, the
    documents it creates among them: both must be those `live` was given. `settings` say where the Modes are: without them none can be chosen.
    """
    app = _ProtectedApp(port)
    app.mount("/static", StaticFiles(directory=_STATIC))
    logged: set[str] = set()  # the faults of the listing

    @app.exception_handler(Busy)
    def busy(request: Request, error: Exception) -> JSONResponse:
        return _refusal(409, "busy")

    @app.exception_handler(Closed)
    def closed(request: Request, error: Exception) -> JSONResponse:
        return _refusal(409, "closed")

    @app.exception_handler(Unsaved)
    def unsaved(request: Request, error: Exception) -> JSONResponse:
        return _refusal(409, "unsaved")

    @app.exception_handler(NotOpen)
    def not_open(request: Request, error: Exception) -> JSONResponse:
        return _refusal(409, "not_open")

    @app.exception_handler(NotSaved)
    def not_saved(request: Request, error: Exception) -> JSONResponse:
        return _refusal(404, "not_saved")

    @app.exception_handler(NotAttachable)
    def not_attachable(request: Request, error: NotAttachable) -> JSONResponse:
        return _refusal(_REFUSED_WITH.get(error.code, 422), f"attachment_{error.code}")

    @app.exception_handler(LookupError)
    def not_there(request: Request, error: Exception) -> JSONResponse:
        if type(error) is not LookupError:
            raise error  # a fault of the program, e.g. a KeyError
        return _refusal(404, "not_there")

    @app.exception_handler(DatabaseError)
    def unreadable(request: Request, error: Exception) -> JSONResponse:
        return _refusal(503, "memory")

    @app.exception_handler(400)  # a body that cannot even be decoded
    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, error: Exception) -> JSONResponse:
        return _refusal(422, "invalid")  # the error would repeat the received text

    @app.get("/")
    def start() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    @app.get("/api/conversation")
    def state() -> JSONResponse:
        shown = report_list(reports.latest(reports.REPORTS, _REPORTS))
        now = page(
            live.state(),
            live.known(),
            folder=None if workspace is None else workspace.folder,
            listing=None if workspace is None else _listing(workspace, logged),
            there=lambda path: _file_at(workspace, path) is not None,
        )
        modes = None if settings is None else settings_of(live.mode(), list_modes(settings), settings)
        return JSONResponse({**now, "reports": shown, "settings": modes})

    @app.get("/api/runs/{run_id}")
    def one_run(run_id: str) -> JSONResponse:
        return JSONResponse(trace(live.trace(run_id)))

    @app.get("/api/reports/{name}")
    def one_report(name: str) -> JSONResponse:
        return JSONResponse(report_cases(reports.named(reports.REPORTS, name)))

    @app.get("/api/files/{path:any_path}")
    def download(path: str) -> _Download:
        found = _file_at(workspace, path)
        if found is None:
            raise LookupError("no file")
        # The name asked, not that of where a link leads; no type the browser would open.
        return _Download(found, media_type="application/octet-stream", filename=PurePosixPath(path).name)

    @app.post("/api/attachments")
    async def attach(request: Request, name: str) -> Response:
        if files is None:
            raise NotAttachable("no file can be attached here", "missing")
        try:
            data = await _body_within(request, LARGEST)
        except ClientDisconnect:
            return Response(status_code=400)  # nobody is there to read it
        if data is None:
            raise NotAttachable("the file is too large", "size")
        try:
            return JSONResponse({"name": await run_in_threadpool(files.attach, name, data)})
        except OSError:
            return _refusal(503, "attachment_failed")

    @app.post("/api/requests")
    def ask(body: _NewRequest) -> JSONResponse:
        try:
            live.ask(body.conversation, body.text, protected=body.keep, attachments=body.attachments)
        except ValueError:
            return _refusal(422, "blank")
        return state()

    @app.post("/api/decisions")
    def decide(body: _Decision) -> JSONResponse:
        live.decide(body.conversation, body.number, approve=body.approve)
        return state()

    @app.post("/api/conversation")
    def restart(body: _NewConversation) -> JSONResponse:
        live.restart(body.conversation, body.saved)
        return state()

    @app.post("/api/mode")
    def change_mode(body: _OtherMode) -> JSONResponse:
        if settings is None:
            return _refusal(422, "mode")
        # Before the files are read: a page no longer open is told so, whatever it asks for.
        if body.conversation != live.state().id:
            raise Closed
        try:
            mode = open_mode(settings, body.mode)
        except ConfigError:
            return _refusal(422, "mode")
        live.change_mode(body.conversation, mode)
        return state()

    return app


def parse_port(value: str | None) -> int:
    """The port an option asks for, or the default one without the option."""
    if value is None:
        return _DEFAULT_PORT
    if not _PORT.fullmatch(value) or not _LOWEST_PORT <= int(value) <= _HIGHEST_PORT:
        raise ConfigError(f"--port must be a whole number from {_LOWEST_PORT} to {_HIGHEST_PORT}")
    return int(value)


def open_socket(port: int) -> socket.socket:
    """A socket that already listens, so that a busy port is known before anything is served."""
    try:
        return socket.create_server((_ADDRESS, port))
    except OSError as error:
        reason = os.strerror(error.errno) if error.errno else str(error)
        raise ConfigError(f"port {port} is not available: {reason}") from None


@contextmanager
def _faults_only(server: uvicorn.Server) -> Iterator[None]:
    """Of what uvicorn logs, let through only the faults met while it serves.

    Its warnings are about what others send, e.g. an upgrade to WebSocket, and the requests cut at
    the end are no fault. The text of an error is left out: it may repeat a request or an answer.
    """

    def wanted(record: logging.LogRecord) -> bool:
        if record.levelno < logging.ERROR or server.should_exit:
            return False
        if record.exc_info and (error := record.exc_info[1]):
            frames = "".join(traceback.format_tb(error.__traceback__))
            record.exc_text = f"{frames}{type(error).__name__}"  # used in place of `exc_info`
        return True

    logger = logging.getLogger("uvicorn.error")
    logger.addFilter(wanted)
    try:
        yield
    finally:
        logger.removeFilter(wanted)


def serve(
    live: LiveConversation,
    listener: socket.socket,
    port: int,
    files: Files | None = None,
    workspace: Workspace | None = None,
    settings: Settings | None = None,
) -> None:
    """Print the address of the page and serve it on `listener` until interrupted.

    From the main thread it takes over SIGINT, and does not give it back: an interruption ends the
    server, and any other, also after the return, does nothing, so that the caller can end in
    peace. Restoring the handler is up to the caller.
    """
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(live, port, files, workspace, settings),
            access_log=False,
            log_config=None,
            lifespan="off",
            ws="none",  # or it depends on which packages are installed
            timeout_graceful_shutdown=_SECONDS_TO_END,
        )
    )

    def end(signum: int, frame: object) -> None:
        # uvicorn has a handler of its own while it serves; this one covers the moments before
        # and after, and receives the interruptions that uvicorn raises again when it ends.
        server.should_exit = True

    with listener, _faults_only(server):
        if threading.current_thread() is threading.main_thread():  # no other thread may set it
            signal.signal(signal.SIGINT, end)
        print(f"http://localhost:{port}", flush=True)
        server.run(sockets=[listener])
