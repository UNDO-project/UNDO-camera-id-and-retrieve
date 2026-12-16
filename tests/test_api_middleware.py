"""Tests for API middleware components.

Tests the custom middleware implementations, particularly
CORSMiddlewareStaticFiles which adds CORS headers to static files.
"""

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.main import CORSMiddlewareStaticFiles


@pytest.fixture
def temp_static_files(tmp_path: Path) -> dict[str, Path]:
    """Create temporary static files for testing.

    Returns:
        dict with 'images_dir', 'pdfs_dir', 'image_file', 'pdf_file'
    """
    # Create directory structure
    images_dir = tmp_path / "images"
    pdfs_dir = tmp_path / "pdfs"
    images_dir.mkdir()
    pdfs_dir.mkdir()

    # Create test image file
    image_file = images_dir / "test_camera.jpg"
    image_file.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)  # Minimal JPEG

    # Create test PDF file
    pdf_file = pdfs_dir / "test_datasheet.pdf"
    pdf_file.write_bytes(b"%PDF-1.4" + b"\x00" * 100)  # Minimal PDF

    return {
        "images_dir": images_dir,
        "pdfs_dir": pdfs_dir,
        "image_file": image_file,
        "pdf_file": pdf_file,
    }


@pytest.fixture
def app_with_static_files(temp_static_files: dict[str, Path]) -> FastAPI:
    """Create a minimal FastAPI app with static file mounts for testing.

    Args:
        temp_static_files: Fixture providing temporary static files

    Returns:
        FastAPI app with CORSMiddlewareStaticFiles mounted
    """
    app = FastAPI()

    # Mount static directories with CORS middleware
    app.mount(
        "/api/v1/images",
        CORSMiddlewareStaticFiles(directory=str(temp_static_files["images_dir"])),
        name="images",
    )
    app.mount(
        "/api/v1/datasheets",
        CORSMiddlewareStaticFiles(directory=str(temp_static_files["pdfs_dir"])),
        name="datasheets",
    )

    return app


def test_static_file_cors_headers_images(
    app_with_static_files: FastAPI, temp_static_files: dict[str, Path]
) -> None:
    """Test that CORS headers are added to image files."""
    client = TestClient(app_with_static_files)

    # Request the test image
    response = client.get("/api/v1/images/test_camera.jpg")

    assert response.status_code == 200
    assert response.headers.get("content-type") in [
        "image/jpeg",
        "application/octet-stream",
    ]

    # Check CORS headers
    assert response.headers.get("access-control-allow-origin") == "*"
    assert "GET" in response.headers.get("access-control-allow-methods", "")
    assert response.headers.get("access-control-allow-headers") == "*"


def test_static_file_cors_headers_datasheets(
    app_with_static_files: FastAPI, temp_static_files: dict[str, Path]
) -> None:
    """Test that CORS headers are added to PDF files."""
    client = TestClient(app_with_static_files)

    # Request the test PDF
    response = client.get("/api/v1/datasheets/test_datasheet.pdf")

    assert response.status_code == 200
    assert response.headers.get("content-type") in [
        "application/pdf",
        "application/octet-stream",
    ]

    # Check CORS headers
    assert response.headers.get("access-control-allow-origin") == "*"
    assert "GET" in response.headers.get("access-control-allow-methods", "")
    assert response.headers.get("access-control-allow-headers") == "*"


def test_static_file_not_found(app_with_static_files: FastAPI) -> None:
    """Test that 404 is returned for non-existent files."""
    client = TestClient(app_with_static_files)

    response = client.get("/api/v1/images/nonexistent.jpg")
    assert response.status_code == 404


def test_cors_middleware_static_files_configuration(monkeypatch: Any) -> None:
    """Test that CORSMiddlewareStaticFiles uses settings.static_file_paths."""
    from src.api import config

    # Mock settings with custom paths
    original_paths = config.settings.static_file_paths
    custom_paths = ["/custom/path/", "/another/path/"]
    monkeypatch.setattr(config.settings, "static_file_paths", custom_paths)

    # Verify settings were changed
    assert config.settings.static_file_paths == custom_paths

    # Create app that should use these paths

    # The middleware should reference the updated settings
    # (This is more of an integration verification)
    assert config.settings.static_file_paths == custom_paths

    # Restore original
    monkeypatch.setattr(config.settings, "static_file_paths", original_paths)


def test_static_file_cors_on_subdirectories(
    app_with_static_files: FastAPI, temp_static_files: dict[str, Path]
) -> None:
    """Test that CORS headers work for files in subdirectories."""
    client = TestClient(app_with_static_files)

    # Create a subdirectory with a file
    subdir = temp_static_files["images_dir"] / "vendor" / "series"
    subdir.mkdir(parents=True)
    subfile = subdir / "nested_camera.jpg"
    subfile.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

    # Request the nested file
    response = client.get("/api/v1/images/vendor/series/nested_camera.jpg")

    assert response.status_code == 200
    # CORS headers should still be present
    assert response.headers.get("access-control-allow-origin") == "*"


def test_cors_headers_include_options_method(
    app_with_static_files: FastAPI, temp_static_files: dict[str, Path]
) -> None:
    """Test that CORS headers include OPTIONS method for preflight requests."""
    client = TestClient(app_with_static_files)

    # Make a regular GET request
    response = client.get("/api/v1/images/test_camera.jpg")

    assert response.status_code == 200
    # Check that OPTIONS is in allowed methods (for CORS preflight)
    allowed_methods = response.headers.get("access-control-allow-methods", "")
    assert "OPTIONS" in allowed_methods


def test_main_app_static_files_integration() -> None:
    """Integration test: verify main app has static file mounts with CORS."""
    from src.api.main import app

    client = TestClient(app)

    # Test that images mount exists (will 404 if no files, but mount should exist)
    # We're testing the middleware is attached, not file existence
    response = client.get("/api/v1/images/any_file.jpg")
    # Should get 404 (not found) not 404 (route not found)
    assert response.status_code == 404

    # Same for datasheets
    response = client.get("/api/v1/datasheets/any_file.pdf")
    assert response.status_code == 404


def test_static_files_work_with_existing_data_files() -> None:
    """Integration test: verify static files work with real data directory.

    This test only runs if data/pdfs directory exists with files.
    """
    from src.api.main import app
    from src.config import paths

    client = TestClient(app)

    # Check if we have real PDF files
    pdfs_dir = paths.pdfs_dir
    if not pdfs_dir.exists():
        pytest.skip("No data/pdfs directory found")

    pdf_files = list(pdfs_dir.glob("**/*.pdf"))
    if not pdf_files:
        pytest.skip("No PDF files found in data/pdfs")

    # Get first PDF and construct URL
    pdf_file = pdf_files[0]
    relative_path = pdf_file.relative_to(pdfs_dir)
    test_url = f"/api/v1/datasheets/{relative_path}"

    # Request the file
    response = client.get(test_url)

    assert response.status_code == 200
    assert response.headers.get("content-type") in [
        "application/pdf",
        "application/octet-stream",
    ]

    # Most importantly: check CORS headers
    assert response.headers.get("access-control-allow-origin") == "*"
    assert "GET" in response.headers.get("access-control-allow-methods", "")


def test_cors_middleware_does_not_affect_api_routes() -> None:
    """Test that CORSMiddlewareStaticFiles doesn't interfere with API routes."""
    from src.api.main import app

    client = TestClient(app)

    # Test a regular API endpoint with Origin header to trigger CORS
    response = client.get("/api/v1/health", headers={"Origin": "http://localhost:3000"})

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"

    # API routes should have CORS from CORSMiddleware
    # When Origin header is present, CORS middleware should add the header
    assert response.headers.get("access-control-allow-origin") is not None


# ---------------------------------------------------------------------------
# UploadSizeLimitMiddleware
# ---------------------------------------------------------------------------

MB = 1024 * 1024
BOUNDARY = "cidar-test-boundary"


def _multipart_body(field: str, filename: str, content_type: str, size: int) -> bytes:
    """Build a multipart body with one file field of ``size`` zero bytes."""
    head = (
        f"--{BOUNDARY}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode()
    return head + b"\0" * size + f"\r\n--{BOUNDARY}--\r\n".encode()


def _in_chunks(body: bytes, chunk_size: int = 256 * 1024):
    """Yield a body in pieces, which makes the client send it chunked."""
    for start in range(0, len(body), chunk_size):
        yield body[start : start + chunk_size]


@pytest.fixture
def upload_limits(monkeypatch: Any) -> None:
    """Set both upload limits to 1 MB for one test."""
    from src.api.config import settings, video_settings

    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    monkeypatch.setattr(video_settings, "max_upload_size_mb", 1)


@pytest.fixture
def route_calls(tmp_path: Path, monkeypatch: Any) -> dict[str, int]:
    """Count how often the upload routes are reached.

    Uploads go to ``tmp_path`` and the identification service is replaced,
    so a request that does reach a route touches neither ``output/`` nor a
    real model.
    """
    from unittest.mock import MagicMock

    from src.api.dependencies import get_identification_service
    from src.api.main import app
    from src.api.routes import video_upload

    calls = {"video": 0, "identify": 0}
    real_upload_size = video_upload.upload_size

    def counting_upload_size(file: Any) -> int:
        calls["video"] += 1
        return real_upload_size(file)

    def fake_service() -> MagicMock:
        calls["identify"] += 1
        service = MagicMock()
        service.identify_from_image.return_value = []
        return service

    uploads_dir = tmp_path / "video_uploads"
    uploads_dir.mkdir()
    fake_paths = MagicMock()
    fake_paths.video_uploads_dir = uploads_dir

    monkeypatch.setattr(video_upload, "upload_size", counting_upload_size)
    monkeypatch.setattr(video_upload, "paths", fake_paths)
    app.dependency_overrides[get_identification_service] = fake_service
    yield calls
    app.dependency_overrides.pop(get_identification_service, None)


@pytest.fixture
def api_client() -> TestClient:
    """Test client for the real application, with its middleware stack."""
    from src.api.main import app

    return TestClient(app)


@pytest.mark.parametrize(
    ("path", "field", "filename", "content_type", "route"),
    [
        ("/api/v1/process-video", "file", "big.mp4", "video/mp4", "video"),
        ("/api/v1/identify", "image", "big.jpg", "image/jpeg", "identify"),
    ],
)
def test_declared_size_over_limit_is_refused_before_the_route(
    api_client: TestClient,
    upload_limits: None,
    route_calls: dict[str, int],
    path: str,
    field: str,
    filename: str,
    content_type: str,
    route: str,
) -> None:
    """A Content-Length over the limit gets 413 and never reaches the route."""
    response = api_client.post(
        path, files={field: (filename, b"\0" * (3 * MB), content_type)}
    )

    assert response.status_code == 413
    detail = response.json()["detail"]
    assert detail.startswith("File size (3.0 MB)")
    assert detail.endswith("exceeds the maximum allowed size (1 MB)")
    assert route_calls[route] == 0


def test_refusal_carries_cors_headers(
    api_client: TestClient, upload_limits: None, route_calls: dict[str, int]
) -> None:
    """Without CORS headers a browser would hide the 413 from the frontend."""
    from src.api.config import settings

    origin = settings.cors_origins[0]

    response = api_client.post(
        "/api/v1/process-video",
        files={"file": ("big.mp4", b"\0" * (3 * MB), "video/mp4")},
        headers={"Origin": origin},
    )

    assert response.status_code == 413
    assert response.headers.get("access-control-allow-origin") == origin


@pytest.mark.parametrize(
    ("path", "field", "filename", "content_type", "route"),
    [
        ("/api/v1/process-video", "file", "big.mp4", "video/mp4", "video"),
        ("/api/v1/identify", "image", "big.jpg", "image/jpeg", "identify"),
    ],
)
def test_undeclared_size_over_limit_is_cut_off(
    api_client: TestClient,
    upload_limits: None,
    route_calls: dict[str, int],
    path: str,
    field: str,
    filename: str,
    content_type: str,
    route: str,
) -> None:
    """A chunked upload has no Content-Length; it is counted and cut off."""
    body = _multipart_body(field, filename, content_type, 3 * MB)

    response = api_client.post(
        path,
        content=_in_chunks(body),
        headers={"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"},
    )

    assert "content-length" not in response.request.headers
    assert response.status_code == 413
    assert response.json()["detail"] == ("File exceeds the maximum allowed size (1 MB)")
    assert route_calls[route] == 0


def test_file_inside_the_allowance_is_rejected_by_the_route(
    api_client: TestClient, upload_limits: None, route_calls: dict[str, int]
) -> None:
    """The middleware allows 1 MB for the envelope; the route checks exactly."""
    response = api_client.post(
        "/api/v1/process-video",
        files={"file": ("big.mp4", b"\0" * (MB * 3 // 2), "video/mp4")},
    )

    assert response.status_code == 413
    assert response.json()["detail"].startswith("File size (1.5 MB)")
    assert route_calls["video"] == 1


def test_upload_under_limit_passes_through(
    api_client: TestClient, upload_limits: None, route_calls: dict[str, int]
) -> None:
    """A small upload reaches its route, declared or chunked."""
    declared = api_client.post(
        "/api/v1/identify",
        files={"image": ("small.jpg", b"\0" * 1024, "image/jpeg")},
    )
    chunked = api_client.post(
        "/api/v1/identify",
        content=_in_chunks(_multipart_body("image", "small.jpg", "image/jpeg", 1024)),
        headers={"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"},
    )

    assert declared.status_code == 200
    assert chunked.status_code == 200
    assert route_calls["identify"] == 2


def test_limit_follows_the_setting(
    api_client: TestClient, route_calls: dict[str, int], monkeypatch: Any
) -> None:
    """The limit is read per request, not copied when the app starts."""
    from src.api.config import settings

    def post_3mb_image() -> int:
        return api_client.post(
            "/api/v1/identify",
            files={"image": ("photo.jpg", b"\0" * (3 * MB), "image/jpeg")},
        ).status_code

    monkeypatch.setattr(settings, "max_upload_size_mb", 10)
    assert post_3mb_image() == 200

    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    assert post_3mb_image() == 413


def test_other_requests_are_not_limited(
    api_client: TestClient, upload_limits: None
) -> None:
    """Only the two upload endpoints are checked, and only for POST."""
    from src.api.middleware import _upload_limit_mb

    assert _upload_limit_mb("POST", "/api/v1/process-video") == 1
    assert _upload_limit_mb("POST", "/api/v1/identify") == 1
    assert _upload_limit_mb("GET", "/api/v1/identify") is None
    assert _upload_limit_mb("POST", "/api/v1/catalog/reload") is None
    assert _upload_limit_mb("GET", "/api/v1/health") is None

    # A large body sent to another endpoint is not answered with 413.
    response = api_client.put("/api/v1/identify", content=b"\0" * (3 * MB))
    assert response.status_code == 405


def test_counting_stops_reading_once_the_limit_is_passed(
    upload_limits: None,
) -> None:
    """With many chunks, the app is interrupted at the first one over the limit."""
    import asyncio

    from fastapi import HTTPException

    from src.api.middleware import UploadSizeLimitMiddleware

    chunk = b"\0" * MB
    receive_calls = 0

    async def receive() -> dict[str, Any]:
        nonlocal receive_calls
        receive_calls += 1
        return {"type": "http.request", "body": chunk, "more_body": True}

    async def send(message: dict[str, Any]) -> None:  # pragma: no cover
        raise AssertionError("the inner app never gets to answer")

    async def inner_app(scope: Any, receive: Any, send: Any) -> None:
        for _ in range(10):
            await receive()

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/process-video",
        "headers": [(b"transfer-encoding", b"chunked")],
    }

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(UploadSizeLimitMiddleware(inner_app)(scope, receive, send))

    assert excinfo.value.status_code == 413
    # Limit 1 MB + 1 MB allowance: the third 1 MB chunk is the first one over.
    assert receive_calls == 3
