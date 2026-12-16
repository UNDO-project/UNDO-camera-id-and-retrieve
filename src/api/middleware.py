"""ASGI middleware for the API."""

from fastapi import HTTPException
from loguru import logger
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.api.config import settings, video_settings
from src.api.uploads import BYTES_PER_MB, TOO_LARGE_STATUS, too_large_detail

VIDEO_UPLOAD_PATH = "/api/v1/process-video"
IMAGE_UPLOAD_PATH = "/api/v1/identify"

#: Room for the multipart envelope (boundaries and form fields) on top of the
#: file itself. The routes check the exact file size afterwards.
ENVELOPE_BYTES = BYTES_PER_MB


def _upload_limit_mb(method: str, path: str) -> int | None:
    r"""Look up the size limit that applies to a request.

    The settings are read on every call, not copied at start-up, so a changed
    (or patched) setting takes effect at once.

    :param method: HTTP method of the request
    :param path: Request path
    :return: Limit in megabytes, or ``None`` for requests that are not uploads
    """
    if method != "POST":
        return None
    if path == VIDEO_UPLOAD_PATH:
        return video_settings.max_upload_size_mb
    if path == IMAGE_UPLOAD_PATH:
        return settings.max_upload_size_mb
    return None


def _declared_length(scope: Scope) -> int | None:
    r"""Read the ``Content-Length`` header of a request.

    :param scope: ASGI connection scope
    :return: Declared body size in bytes, or ``None`` when the header is
        missing or not a number
    """
    for name, value in scope["headers"]:
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


class UploadSizeLimitMiddleware:
    r"""Refuse oversized uploads before their body is received.

    FastAPI receives a whole multipart body and spools it to disk before a
    route runs, so a size check inside the route comes after the bandwidth and
    disk space have been spent. This middleware looks only at
    ``POST /api/v1/process-video`` and ``POST /api/v1/identify``:

    - With a ``Content-Length`` over the limit it answers ``413`` at once and
      the body is never read.
    - Without ``Content-Length`` (chunked transfer) it counts the bytes as
      they arrive and raises ``HTTPException(413)`` once the limit is passed.
      FastAPI re-raises an ``HTTPException`` that comes out of body parsing,
      so the client gets a normal ``413``.

    It is pure ASGI on purpose: it needs only the scope and ``receive``, and
    every other request passes through after one lookup.

    Register it *before* ``CORSMiddleware`` (Starlette puts the middleware
    added last on the outside), so the ``413`` still carries CORS headers.

    :ivar app: The wrapped ASGI application
    """

    def __init__(self, app: ASGIApp) -> None:
        r"""Wrap an ASGI application.

        :param app: The ASGI application to protect
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        r"""Handle one ASGI connection.

        :param scope: ASGI connection scope
        :param receive: ASGI receive callable
        :param send: ASGI send callable
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit_mb = _upload_limit_mb(scope["method"], scope["path"])
        if limit_mb is None:
            await self.app(scope, receive, send)
            return

        max_bytes = limit_mb * BYTES_PER_MB + ENVELOPE_BYTES
        declared = _declared_length(scope)

        if declared is not None:
            if declared > max_bytes:
                logger.warning(
                    f"Refused upload to {scope['path']}: declared "
                    f"{declared / BYTES_PER_MB:.1f} MB, limit {limit_mb} MB"
                )
                response = JSONResponse(
                    status_code=TOO_LARGE_STATUS,
                    content={"detail": too_large_detail(limit_mb, declared)},
                )
                await response(scope, receive, send)
                return
            # The server enforces a declared length, so there is nothing to count.
            await self.app(scope, receive, send)
            return

        received = 0

        async def counting_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > max_bytes:
                    logger.warning(
                        f"Cut off upload to {scope['path']}: no declared size, "
                        f"passed the {limit_mb} MB limit"
                    )
                    raise HTTPException(
                        status_code=TOO_LARGE_STATUS,
                        detail=too_large_detail(limit_mb),
                    )
            return message

        await self.app(scope, counting_receive, send)
