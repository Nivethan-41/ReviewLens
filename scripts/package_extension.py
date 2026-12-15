"""Audit and package ReviewLens Chrome extension for Chrome Web Store release.

Strictly bundles runtime MV3 assets into dist/reviewlens-extension-v<version>.zip
with manifest.json at the archive root and verifies absence of dev/test files and secrets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Iterable, List
import zipfile

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTENSION_DIR = PROJECT_ROOT / "extension"
DEFAULT_DIST_DIR = PROJECT_ROOT / "dist"

RUNTIME_ALLOWLIST: tuple[str, ...] = (
    "manifest.json",
    "background.js",
    "config.js",
    "content.js",
    "popup.html",
    "popup.js",
    "popup.css",
    "icons/icon16.png",
    "icons/icon48.png",
    "icons/icon128.png",
)

FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"(?:api_key|secret_key|password|bearer)\s*[:=]\s*['\"][^'\"]{8,}['\"]", re.I),
    re.compile(r"example\.com", re.I),
)


def audit_extension_release(ext_dir: Path = EXTENSION_DIR) -> dict[str, object]:
    """Validate release manifest, CSP, icons, config.js environment, and secret absence."""
    manifest_path = ext_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json at {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != 3:
        raise ValueError("manifest_version must be 3")

    version = str(manifest.get("version", "")).strip()
    if not re.fullmatch(r"\d+(?:\.\d+){0,3}", version):
        raise ValueError(f"Invalid Chrome Web Store version format: {version!r}")

    name = str(manifest.get("name", "")).strip()
    if not name or len(name) > 75:
        raise ValueError(f"Invalid manifest name length (1..75): {name!r}")

    if "content_scripts" in manifest:
        raise ValueError("Static content_scripts must not be declared; use activeTab + scripting.")

    hosts = manifest.get("host_permissions", [])
    if "https://*/*" in hosts or "<all_urls>" in hosts:
        raise ValueError("Wildcard host_permissions forbidden in Chrome Web Store release.")
    if not any(h.startswith("https://") for h in hosts) or any(h.startswith("http://") for h in hosts):
        raise ValueError("Production manifest host_permissions must use HTTPS only.")

    csp = manifest.get("content_security_policy", {}).get("extension_pages", "")
    if "script-src 'self'" not in csp or "object-src 'none'" not in csp:
        raise ValueError("Manifest CSP must enforce script-src 'self' and object-src 'none'.")

    cfg_text = (ext_dir / "config.js").read_text(encoding="utf-8")
    if 'ACTIVE_ENV = "production"' not in cfg_text:
        raise ValueError('extension/config.js must set ACTIVE_ENV = "production" for release packaging.')

    # Verify icons exist and match declared sizes
    icons = manifest.get("icons", {})
    for size_str in ("16", "48", "128"):
        rel = icons.get(size_str)
        icon_file = ext_dir / str(rel)
        if not icon_file.exists():
            raise FileNotFoundError(f"Missing icon for size {size_str}: {icon_file}")
        with Image.open(icon_file) as im:
            if im.format != "PNG" or im.size != (int(size_str), int(size_str)):
                raise ValueError(f"Icon {icon_file} has format={im.format}, size={im.size}; expected PNG {size_str}x{size_str}")

    for rel in RUNTIME_ALLOWLIST:
        target = ext_dir / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing required runtime asset: {target}")
        if rel.endswith((".js", ".html", ".css", ".json")):
            text = target.read_text(encoding="utf-8")
            for pat in FORBIDDEN_PATTERNS:
                if pat.search(text):
                    raise ValueError(f"Forbidden pattern {pat.pattern!r} found in {rel}")

    return {
        "name": name,
        "version": version,
        "permissions": manifest.get("permissions", []),
        "host_permissions": hosts,
        "files": list(RUNTIME_ALLOWLIST),
    }


def generate_store_display_icon(output_path: Path) -> Path:
    """Create 128x128 PNG store listing icon with 96x96 artwork + 16px transparent margin."""
    size = 128
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    margin = 16
    box = [margin, margin, size - margin, size - margin]
    draw.rounded_rectangle(box, radius=20, fill=(30, 41, 59, 255))

    cx, cy = 58, 58
    radius = 25
    stroke = 9
    cyan = (14, 165, 233, 255)
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=cyan, width=stroke)
    draw.line([cx + 17, cy + 17, 100, 100], fill=cyan, width=stroke)
    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(255, 255, 255, 235))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, "PNG")
    return output_path


def package_extension(
    ext_dir: Path = EXTENSION_DIR,
    dist_dir: Path = DEFAULT_DIST_DIR,
    files: Iterable[str] = RUNTIME_ALLOWLIST,
) -> dict[str, object]:
    """Audit runtime files, build clean root-manifest ZIP, and verify unpacked contents."""
    audit = audit_extension_release(ext_dir)
    version = str(audit["version"])
    dist_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dist_dir / f"reviewlens-extension-v{version}.zip"

    allowlist = list(files)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in allowlist:
            src = ext_dir / rel
            zf.write(src, arcname=rel)

    # Verify archive structure and unpacked integrity
    with zipfile.ZipFile(zip_path, "r") as zf:
        namelist: List[str] = sorted(zf.namelist())
        if "manifest.json" not in namelist:
            raise AssertionError("manifest.json must be at archive root.")
        if any(
            name.startswith("test/")
            or name.startswith("extension/")
            or name.endswith(".py")
            or name.endswith(".md")
            for name in namelist
        ):
            raise AssertionError(f"Non-runtime asset leaked into ZIP: {namelist}")

        with tempfile.TemporaryDirectory() as tmpdir:
            zf.extractall(tmpdir)
            unpacked_manifest = Path(tmpdir) / "manifest.json"
            if not unpacked_manifest.exists():
                raise AssertionError("Unpacked directory missing manifest.json at root.")
            for rel in allowlist:
                if not (Path(tmpdir) / rel).is_file():
                    raise AssertionError(f"Missing unpacked runtime file: {rel}")

    store_icon_path = generate_store_display_icon(dist_dir / "store_assets" / "store_icon_128.png")
    shutil.copy2(ext_dir / "icons" / "icon16.png", dist_dir / "store_assets" / "icon16.png")
    shutil.copy2(ext_dir / "icons" / "icon48.png", dist_dir / "store_assets" / "icon48.png")
    shutil.copy2(ext_dir / "icons" / "icon128.png", dist_dir / "store_assets" / "icon128.png")

    return {
        "zip_path": str(zip_path),
        "zip_bytes": zip_path.stat().st_size,
        "entries": namelist,
        "store_icon_path": str(store_icon_path),
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package ReviewLens Chrome extension for Chrome Web Store.")
    parser.add_argument("--dist-dir", type=Path, default=DEFAULT_DIST_DIR)
    args = parser.parse_args()
    result = package_extension(dist_dir=args.dist_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
