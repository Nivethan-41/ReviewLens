"""FastAPI application entry point for ReviewLens.

Provides endpoints for review deception analysis and service health checks,
with CORS support, lifespan model management, and request timing instrumentation.
"""

from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
import logging
import threading
import time
from typing import Deque, Dict, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
)
from ml.config import (
    APP_ENV,
    CORS_ALLOWED_ORIGIN_REGEX,
    CORS_ALLOWED_ORIGINS,
    IS_VERCEL,
    MAX_REQUEST_BODY_BYTES,
    MODEL_PATH,
    MODEL_VERSION,
    RATE_LIMIT_MAX_REQUESTS,
    RATE_LIMIT_WINDOW_SECONDS,
)
from ml.predict import ModelService


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter for single-process deployment."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}

    def allow(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets.get(client_key)
            if q is None:
                q = deque()
                self._buckets[client_key] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def _sanitize_url_for_log(raw_url: Optional[str]) -> Optional[str]:
    """Strip query parameters, fragments, and userinfo before writing page_url to logs."""
    if not raw_url or not isinstance(raw_url, str):
        return None
    try:
        parsed = urlsplit(raw_url.strip())
        if parsed.scheme in ("http", "https") and parsed.hostname:
            port_part = f":{parsed.port}" if parsed.port else ""
            return f"{parsed.scheme}://{parsed.hostname}{port_part}{parsed.path}"
        if parsed.scheme == "file":
            return f"file://{parsed.path}"
    except Exception:
        return None
    return None

# Configure logger
logger = logging.getLogger("api.main")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


_MODEL_INIT_LOCK = threading.Lock()
_CACHED_MODEL_SERVICE: Optional[ModelService] = None


def _get_or_init_rate_limiter(target_app: FastAPI) -> SlidingWindowRateLimiter:
    """Return the app-scoped SlidingWindowRateLimiter, creating it lazily if needed."""
    limiter = getattr(target_app.state, "rate_limiter", None)
    if limiter is None:
        limiter = SlidingWindowRateLimiter(
            max_requests=RATE_LIMIT_MAX_REQUESTS,
            window_seconds=RATE_LIMIT_WINDOW_SECONDS,
        )
        target_app.state.rate_limiter = limiter
    return limiter


def _ensure_model_initialized(target_app: FastAPI) -> Optional[ModelService]:
    """Initialize ModelService once per warm process/container without resetting explicit test overrides."""
    global _CACHED_MODEL_SERVICE
    if getattr(target_app.state, "_model_init_attempted", False):
        return getattr(target_app.state, "model_service", None)

    with _MODEL_INIT_LOCK:
        if getattr(target_app.state, "_model_init_attempted", False):
            return getattr(target_app.state, "model_service", None)

        if _CACHED_MODEL_SERVICE is None:
            try:
                _CACHED_MODEL_SERVICE = ModelService(MODEL_PATH)
                logger.info("ModelService initialized successfully with artifact at '%s'.", MODEL_PATH)
            except FileNotFoundError as exc:
                logger.warning(
                    "Model artifact not found at startup (%s). "
                    "Inference requests will return 503 until `make train` is executed.",
                    exc,
                )
            except Exception as exc:
                logger.error("Failed to initialize ModelService at startup: %s", exc)

        target_app.state.model_service = _CACHED_MODEL_SERVICE
        target_app.state._model_init_attempted = True
        return getattr(target_app.state, "model_service", None)


def _extract_client_ip(request: Request) -> str:
    """Resolve client IP safely across local sockets and Vercel edge proxy headers."""
    if IS_VERCEL:
        vercel_ip = (request.headers.get("x-vercel-forwarded-for") or "").split(",")[0].strip()
        if vercel_ip:
            return vercel_ip
        real_ip = (request.headers.get("x-real-ip") or "").strip()
        if real_ip:
            return real_ip
        fwd_ip = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        if fwd_ip:
            return fwd_ip
    return request.client.host if request.client and request.client.host else "unknown"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle by initializing ModelService once at startup.

    Args:
        app: FastAPI application instance.
    """
    _get_or_init_rate_limiter(app)
    app.state._model_init_attempted = False
    _ensure_model_initialized(app)

    yield


app = FastAPI(
    title="ReviewLens API",
    description="AI service for detecting potentially fake and deceptive product reviews.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)

# Configure CORS middleware (browser-origin restriction only; CORS is not authentication)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_origin_regex=CORS_ALLOWED_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def security_body_limit_and_timing_middleware(request: Request, call_next):
    """Enforce bounded request body size, attach security headers, and log request latency."""
    if request.method in ("POST", "PUT", "PATCH"):
        content_len_hdr = request.headers.get("content-length")
        if content_len_hdr is not None:
            try:
                if int(content_len_hdr) > MAX_REQUEST_BODY_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": f"Request payload exceeds maximum allowed {MAX_REQUEST_BODY_BYTES} bytes."},
                    )
            except ValueError:
                pass
        body_bytes = await request.body()
        if len(body_bytes) > MAX_REQUEST_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Request payload exceeds maximum allowed {MAX_REQUEST_BODY_BYTES} bytes."},
            )

    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    logger.info(
        "%s %s finished with status %d in %.2f ms",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.get(
    "/",
    status_code=status.HTTP_200_OK,
    summary="Service info",
)
def root_info(request: Request) -> dict[str, object]:
    """Return non-sensitive service metadata and available endpoints."""
    service = _ensure_model_initialized(request.app)
    return {
        "service": "ReviewLens API",
        "status": "ok" if service is not None else "degraded",
        "environment": APP_ENV,
        "model_version": getattr(service, "model_version", MODEL_VERSION) if service else MODEL_VERSION,
        "endpoints": ["/health", "/ready", "/analyze"],
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Service health check",
)
def health_check(request: Request) -> HealthResponse:
    """Return service health status, environment mode, and model readiness."""
    service: Optional[ModelService] = _ensure_model_initialized(request.app)
    loaded = service is not None
    artifact_bytes: Optional[int] = None
    if loaded and getattr(service, "model_path", None) and service.model_path.exists():
        try:
            artifact_bytes = service.model_path.stat().st_size
        except OSError:
            artifact_bytes = None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_version=getattr(service, "model_version", MODEL_VERSION) if loaded else MODEL_VERSION,
        model_loaded=loaded,
        environment=APP_ENV,
        model_artifact_bytes=artifact_bytes,
    )


@app.get(
    "/ready",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Container readiness probe",
)
def readiness_check(request: Request) -> HealthResponse:
    """Return 200 only when the ML model artifact is loaded and ready for inference, else 503."""
    service: Optional[ModelService] = _ensure_model_initialized(request.app)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact not loaded. Run `make train` or verify REVIEWLENS_MODEL_PATH.",
        )
    return health_check(request)


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyze reviews for deception and calculate reliability score",
)
def analyze_reviews(payload: AnalyzeRequest, request: Request) -> AnalyzeResponse:
    """Analyze a collection of reviews for deceptive patterns and compute reliability score."""
    start_time = time.perf_counter()

    limiter = _get_or_init_rate_limiter(request.app)
    if limiter is not None:
        client_host = _extract_client_ip(request)
        allowed, retry_after = limiter.allow(client_host)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for /analyze. Please retry shortly.",
                headers={"Retry-After": str(retry_after)},
            )

    service: Optional[ModelService] = _ensure_model_initialized(request.app)
    if service is None:
        # Check if model was trained after startup
        if MODEL_PATH.exists():
            try:
                service = ModelService(MODEL_PATH)
                request.app.state.model_service = service
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Model artifact failed to load: {exc}. Please run `make train`.",
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model file is missing. Please run `make train` to train the model.",
            )

    try:
        raw_reviews = [
            {
                "id": rev.id,
                "text": rev.text,
                "rating": rev.rating,
                "date": rev.date,
                "has_images": getattr(rev, "has_images", None),
                "has_video": getattr(rev, "has_video", None),
                "verified_purchase": getattr(rev, "verified_purchase", None),
            }
            for rev in payload.reviews
        ]
        result = service.analyze(
            raw_reviews,
            seller_info=getattr(payload, "seller_info", None),
            available_total=getattr(payload, "available_total", None),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
            if hasattr(status, "HTTP_422_UNPROCESSABLE_ENTITY")
            else 422,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception("Inference error during review analysis: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal inference error: {exc}",
        )

    processing_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    logger.info(
        "Analysis complete: evaluated %d reviews in %.2f ms (page_url=%s)",
        len(payload.reviews),
        processing_ms,
        _sanitize_url_for_log(payload.page_url),
    )

    return AnalyzeResponse(
        results=result["results"],
        summary=result["summary"],
        processing_ms=processing_ms,
    )
