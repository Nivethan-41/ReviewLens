"""Tests for W6.6: Production deployment artifacts, dev/prod config separation, /ready probe, and lockfile check."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import os
import shutil
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from api.main import app
from ml.config import PROJECT_ROOT, get_runtime_settings, resolve_cors_allowed_origins


def test_w6_6_deployment_files_and_pinned_lockfile() -> None:
    """Verify Dockerfile, render.yaml, .env.example, DEPLOYMENT.md, and exact pinned requirements-prod.txt."""
    for rel in (
        "Dockerfile",
        "render.yaml",
        ".env.example",
        "requirements-prod.txt",
        "docs/DEPLOYMENT.md",
    ):
        assert (PROJECT_ROOT / rel).exists(), f"Missing deployment artifact: {rel}"

    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for key in (
        "REVIEWLENS_ENV",
        "PORT",
        "REVIEWLENS_MODEL_PATH",
        "REVIEWLENS_CORS_ORIGINS",
        "REVIEWLENS_CORS_ORIGIN_REGEX",
    ):
        assert key in env_example

    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "requirements-prod.txt" in dockerfile
    assert "uvicorn api.main:app" in dockerfile
    assert "/ready" in dockerfile

    # Every pinned version in requirements-prod.txt must match installed runtime package
    lines = [
        ln.strip()
        for ln in (PROJECT_ROOT / "requirements-prod.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(lines) >= 15
    for spec in lines:
        pkg, ver = spec.split("==", 1)
        assert importlib_metadata.version(pkg) == ver


def test_w6_6_dev_vs_prod_separation_and_env_overrides() -> None:
    """Verify dev vs prod host/CORS defaults and env var overrides in isolated Python process."""
    dev_origins = resolve_cors_allowed_origins("development", "")
    prod_origins = resolve_cors_allowed_origins("production", "")
    assert "http://localhost:8000" in dev_origins
    assert prod_origins == []
    assert resolve_cors_allowed_origins("production", "https://api.example.com") == ["https://api.example.com"]

    local_settings = get_runtime_settings()
    assert local_settings["environment"] == "development"

    env = os.environ.copy()
    env["REVIEWLENS_ENV"] = "production"
    env["PORT"] = "9090"
    env["REVIEWLENS_MODEL_PATH"] = str(PROJECT_ROOT / "models" / "model.joblib")
    proc = subprocess.run(
        [sys.executable, "-c", "import json; from ml.config import get_runtime_settings; print(json.dumps(get_runtime_settings()))"],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
    )
    prod_settings = json.loads(proc.stdout.strip())
    assert prod_settings["environment"] == "production"
    assert prod_settings["is_production"] is True
    assert prod_settings["api_host"] == "0.0.0.0"
    assert prod_settings["api_port"] == 9090
    assert prod_settings["cors_allowed_origins"] == []


def test_w6_6_health_and_readiness_endpoints_and_extension_config_environments() -> None:
    """Verify /health and /ready reflect model readiness and extension/config.js separates dev vs prod HTTPS."""
    with TestClient(app) as client:
        h_ok = client.get("/health")
        assert h_ok.status_code == 200
        h_data = h_ok.json()
        assert h_data["status"] == "ok"
        assert h_data["model_loaded"] is True
        assert h_data["model_artifact_bytes"] > 0

        r_ok = client.get("/ready")
        assert r_ok.status_code == 200
        assert r_ok.json()["model_loaded"] is True

        # Simulate unready service (no loaded model)
        orig_svc = getattr(app.state, "model_service", None)
        app.state.model_service = None
        try:
            h_deg = client.get("/health")
            assert h_deg.status_code == 200
            assert h_deg.json()["status"] == "degraded"
            assert h_deg.json()["model_loaded"] is False

            r_fail = client.get("/ready")
            assert r_fail.status_code == 503
        finally:
            app.state.model_service = orig_svc

    if not shutil.which("node"):
        pytest.skip("Node.js required to inspect extension/config.js")
    res = subprocess.run(
        [
            "node",
            "-e",
            "const cfg = require('./extension/config.js'); console.log(JSON.stringify({env: cfg.ACTIVE_ENV, dev: cfg.getApiBaseUrl('development'), prod: cfg.getApiBaseUrl('production'), active: cfg.API_BASE_URL}));",
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        check=True,
    )
    cfg_out = json.loads(res.stdout.strip())
    assert cfg_out["env"] == "production"
    assert cfg_out["dev"] == "http://localhost:8000"
    assert cfg_out["prod"] == "https://reviewlens-api.vercel.app"
    assert cfg_out["active"] == "https://reviewlens-api.vercel.app"
    assert cfg_out["active"].startswith("https://")

    for rel in ("pyproject.toml", "vercel.json", ".vercelignore"):
        assert (PROJECT_ROOT / rel).exists(), f"Missing Vercel deployment file: {rel}"

    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'entrypoint = "api.main:app"' in pyproject
    assert "pandas" not in pyproject

    vjson = json.loads((PROJECT_ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert vjson.get("regions") == ["bom1"]

    vignore = (PROJECT_ROOT / ".vercelignore").read_text(encoding="utf-8")
    assert "!models/model.joblib" in vignore
    assert "!nltk_data/" in vignore
    assert "data/" in vignore

    https_check = subprocess.run(
        [
            "node",
            "-e",
            "const bg = require('./extension/background.js'); console.log(JSON.stringify({prodHttps: bg.isAllowedBackendUrl('https://reviewlens-api.vercel.app', 'production'), prodHttpRemote: bg.isAllowedBackendUrl('http://reviewlens-api.vercel.app', 'production'), devHttpLocal: bg.isAllowedBackendUrl('http://localhost:8000', 'development')}));",
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        check=True,
    )
    url_checks = json.loads(https_check.stdout.strip())
    assert url_checks["prodHttps"] is True
    assert url_checks["prodHttpRemote"] is False
    assert url_checks["devHttpLocal"] is True


def test_w6_6_vercel_root_endpoint_and_proxy_ip_extraction() -> None:
    """Verify GET / returns non-sensitive metadata and _extract_client_ip respects x-vercel-forwarded-for."""
    from starlette.requests import Request as StarletteRequest
    import api.main as api_main

    with TestClient(app) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        body = root_res.json()
        assert body["service"] == "ReviewLens API"
        assert body["status"] == "ok"
        assert "/analyze" in body["endpoints"]

    orig_vercel = api_main.IS_VERCEL
    api_main.IS_VERCEL = True
    try:
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/analyze",
            "headers": [(b"x-vercel-forwarded-for", b"203.0.113.42, 10.0.0.1")],
            "client": ("127.0.0.1", 12345),
        }
        req = StarletteRequest(scope)
        assert api_main._extract_client_ip(req) == "203.0.113.42"
    finally:
        api_main.IS_VERCEL = orig_vercel
