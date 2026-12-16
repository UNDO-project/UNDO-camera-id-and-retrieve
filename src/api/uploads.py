"""Shared upload size checks for the API.

The same limit is enforced in two places: by
:class:`src.api.middleware.UploadSizeLimitMiddleware` before a request body
is received, and by the upload routes on the exact file size. Both build
their ``413`` answer here so the message is identical.
"""

from fastapi import HTTPException, UploadFile

BYTES_PER_MB = 1024 * 1024

#: Status code for an upload that is over the size limit.
TOO_LARGE_STATUS = 413


def too_large_detail(limit_mb: int, size_bytes: int | None = None) -> str:
    r"""Build the message for an upload that is over the size limit.

    :param limit_mb: Maximum allowed size in megabytes
    :param size_bytes: Size of the upload in bytes, or ``None`` when it is
        not known (a request sent without ``Content-Length``)
    :return: Plain-text message suitable for an error ``detail``
    """
    if size_bytes is None:
        return f"File exceeds the maximum allowed size ({limit_mb} MB)"
    size_mb = size_bytes / BYTES_PER_MB
    return (
        f"File size ({size_mb:.1f} MB) exceeds the maximum allowed size ({limit_mb} MB)"
    )


def upload_size(file: UploadFile) -> int:
    r"""Get the size of an uploaded file without reading it into memory.

    Starlette has already spooled the upload to a temporary file and counted
    its bytes, so this is normally a lookup.

    :param file: The uploaded file
    :return: Size of the file in bytes
    """
    if file.size is not None:
        return file.size
    file.file.seek(0, 2)
    size = file.file.tell()
    file.file.seek(0)
    return size


def ensure_within_limit(size_bytes: int, limit_mb: int) -> None:
    r"""Reject an upload that is larger than the limit.

    :param size_bytes: Size of the upload in bytes
    :param limit_mb: Maximum allowed size in megabytes
    :raises HTTPException: ``413`` when ``size_bytes`` is over the limit
    """
    if size_bytes > limit_mb * BYTES_PER_MB:
        raise HTTPException(
            status_code=TOO_LARGE_STATUS,
            detail=too_large_detail(limit_mb, size_bytes),
        )
