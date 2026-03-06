"""
ssl_corp_fix.py — Corporate SSL proxy certificate fix.

Problem:
  Corporate proxy uses a self-signed CA not in the standard certifi bundle.
  Both `requests` and `httpx` (used by huggingface_hub, fastembed) fail
  with SSL CERTIFICATE_VERIFY_FAILED.

Solution:
  1. Export macOS keychain certs → /tmp/corp_certs.pem  (done once)
  2. Append corporate CA to the certifi bundle in-memory (monkey-patch)
  3. Set env vars that requests/httpx/ssl read for CA paths
  4. Patch ssl.create_default_context to always include corporate CA

Usage (MUST be the very first import in any script or notebook cell):
    import sys
    sys.path.insert(0, "src")
    from src.ssl_corp_fix import apply_corp_ssl_fix
    apply_corp_ssl_fix()   # call before ANY network library import
"""

from __future__ import annotations
import os
import shutil
import ssl
from pathlib import Path


CORP_CERT_PATH   = Path("/tmp/corp_certs.pem")     # exported from macOS keychain
COMBINED_CERT_PATH = Path("/tmp/combined_ca.pem")   # certifi + corporate


def _export_macos_keychain_certs(dest: Path) -> bool:
    """Export macOS system + root keychain to a PEM file. Returns True on success."""
    import subprocess
    result = subprocess.run(
        [
            "security", "find-certificate", "-p", "-a",
            "/Library/Keychains/System.keychain",
            "/System/Library/Keychains/SystemRootCertificates.keychain",
        ],
        capture_output=True,
    )
    if result.returncode == 0 and result.stdout:
        dest.write_bytes(result.stdout)
        return True
    return False


def _build_combined_bundle(corp_cert: Path, combined: Path) -> None:
    """Append corporate CA certs to the certifi bundle → combined PEM."""
    import certifi
    shutil.copy(certifi.where(), combined)
    with open(combined, "ab") as dst, open(corp_cert, "rb") as src:
        dst.write(b"\n")
        dst.write(src.read())


def apply_corp_ssl_fix(
    corp_cert: Path | None = None,
    verbose: bool = True,
) -> Path:
    """
    Apply corporate SSL fix so that httpx, requests, and ssl all use the
    combined CA bundle (certifi + corporate proxy CA).

    Must be called before importing fastembed, huggingface_hub, requests, httpx.

    Returns path to combined CA bundle.
    """
    corp_cert = Path(corp_cert) if corp_cert else CORP_CERT_PATH

    # ── Step 1: ensure corp cert exists ──────────────────────────────────────
    if not corp_cert.exists():
        if verbose:
            print(f"Corp cert not found at {corp_cert} — exporting from macOS keychain ...")
        ok = _export_macos_keychain_certs(corp_cert)
        if not ok:
            if verbose:
                print("  ⚠️  Could not export macOS keychain. Proceeding without corp cert.")
            return Path(os.environ.get("SSL_CERT_FILE", ""))
    
    # ── Step 2: build combined bundle (certifi + corporate) ──────────────────
    combined = COMBINED_CERT_PATH
    _build_combined_bundle(corp_cert, combined)
    combined_str = str(combined)

    # ── Step 3: set all env vars that network libraries consult ──────────────
    os.environ["SSL_CERT_FILE"]         = combined_str   # Python ssl module
    os.environ["REQUESTS_CA_BUNDLE"]    = combined_str   # requests
    os.environ["CURL_CA_BUNDLE"]        = combined_str   # curl / libcurl
    os.environ["HTTPX_CA_BUNDLE"]       = combined_str   # httpx 0.24+
    os.environ["NODE_EXTRA_CA_CERTS"]   = combined_str   # node.js (if any)

    # ── Step 4: monkey-patch certifi.where() ─────────────────────────────────
    # httpx and requests call certifi.where() when constructing their SSL
    # contexts — override it to return our combined bundle.
    try:
        import certifi
        certifi.where = lambda: combined_str
        # Also patch the module-level constant if it exists
        if hasattr(certifi, "core"):
            certifi.core.where = lambda: combined_str
    except ImportError:
        pass

    # ── Step 5: patch ssl.create_default_context ─────────────────────────────
    # httpx creates ssl contexts directly. Ensure the combined bundle is loaded
    # in any new context.
    _orig_ctx = ssl.create_default_context

    def _patched_ctx(*args, **kwargs):
        ctx = _orig_ctx(*args, **kwargs)
        try:
            ctx.load_verify_locations(combined_str)
        except ssl.SSLError as e:
            if verbose:
                print(f"  ⚠️  ssl.create_default_context patch: load_verify_locations failed: {e}")
        return ctx

    ssl.create_default_context = _patched_ctx

    # ── Step 6: patch httpx directly if already imported ─────────────────────
    # httpx caches its SSL context in httpx._config; patch it so that any
    # Client/AsyncClient created after this call uses the combined bundle.
    # This handles huggingface_hub / fastembed which use httpx internally.
    try:
        import httpx
        # httpx 0.20+ exposes create_ssl_context in _config
        try:
            import httpx._config as _httpx_cfg
            _orig_httpx_ssl = _httpx_cfg.create_ssl_context

            def _patched_httpx_ssl(*a, **kw):
                ctx = _orig_httpx_ssl(*a, **kw)
                try:
                    ctx.load_verify_locations(combined_str)
                except ssl.SSLError as e:
                    if verbose:
                        print(f"  ⚠️  httpx SSL patch: load_verify_locations failed: {e}")
                return ctx

            _httpx_cfg.create_ssl_context = _patched_httpx_ssl
        except (AttributeError, ImportError):
            pass  # older httpx version — env var HTTPX_CA_BUNDLE is the fallback
    except ImportError:
        pass

    if verbose:
        import certifi as c
        print(f"✅ SSL fix applied")
        print(f"   Combined CA bundle : {combined_str}")
        print(f"   certifi.where()    : {c.where()}")

    return combined


if __name__ == "__main__":
    apply_corp_ssl_fix()
