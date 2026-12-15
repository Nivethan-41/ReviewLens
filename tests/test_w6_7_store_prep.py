"""Tests for W6.7: Chrome Web Store release audit, clean ZIP packaging, store listing, and privacy policy."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

from PIL import Image

from ml.config import PROJECT_ROOT
from scripts.package_extension import RUNTIME_ALLOWLIST, audit_extension_release, package_extension


def test_w6_7_audit_and_clean_release_zip_packaging(tmp_path: Path) -> None:
    """Verify release audit passes and ZIP contains manifest at root with zero dev/test files."""
    audit = audit_extension_release(PROJECT_ROOT / "extension")
    assert audit["version"] == "0.1.0"
    assert audit["name"] == "ReviewLens"
    assert "https://reviewlens-api.vercel.app/*" in audit["host_permissions"]

    pkg_info = package_extension(ext_dir=PROJECT_ROOT / "extension", dist_dir=tmp_path)
    zip_path = Path(pkg_info["zip_path"])
    assert zip_path.exists()
    assert zip_path.name == "reviewlens-extension-v0.1.0.zip"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        assert names == sorted(RUNTIME_ALLOWLIST)
        assert "manifest.json" in names
        assert not any(n.startswith("test/") or n.endswith(".py") or n.endswith(".md") for n in names)

        manifest_in_zip = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest_in_zip["manifest_version"] == 3
        assert all(h.startswith("https://") for h in manifest_in_zip["host_permissions"])

    store_icon = Path(pkg_info["store_icon_path"])
    assert store_icon.exists()
    with Image.open(store_icon) as im:
        assert im.format == "PNG"
        assert im.size == (128, 128)
        assert im.mode == "RGBA"


def test_w6_7_store_docs_match_manifest_and_privacy_flows() -> None:
    """Verify store listing and privacy policy docs match manifest permissions and actual behavior."""
    privacy_doc = PROJECT_ROOT / "docs" / "PRIVACY_POLICY.md"
    listing_doc = PROJECT_ROOT / "docs" / "CHROME_WEB_STORE_LISTING.md"
    assert privacy_doc.exists()
    assert listing_doc.exists()

    privacy_text = privacy_doc.read_text(encoding="utf-8")
    listing_text = listing_doc.read_text(encoding="utf-8")

    manifest = json.loads((PROJECT_ROOT / "extension" / "manifest.json").read_text(encoding="utf-8"))
    for perm in manifest["permissions"]:
        assert perm in listing_text
    for host in manifest["host_permissions"]:
        assert host in listing_text

    assert "https://reviewlens-api.vercel.app" in privacy_text
    assert "chrome.storage.session" in privacy_text
    assert "no persistent database" in privacy_text.lower()
    assert "NOT PUBLISHED" in listing_text
