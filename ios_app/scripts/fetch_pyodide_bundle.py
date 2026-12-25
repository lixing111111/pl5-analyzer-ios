#!/usr/bin/env python3
"""Download and prune an offline Pyodide v0.29.5 bundle for iOS PL5 Analyzer."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PYODIDE_VERSION = "0.29.5"
ROOT_PACKAGES = [
    "numpy",
    "scipy",
    "scikit-learn",
    "pandas",
    "joblib",
    "threadpoolctl",
    "python-dateutil",
    "pytz",
]
CORE_FILES = [
    "pyodide.js",
    "pyodide.asm.js",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
]
USER_AGENT = "PL5-Analyzer-iOS-Bundler/1.0"


def _normalize_pkg_name(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def compute_dependency_closure(lockfile: dict[str, Any], root_packages: list[str]) -> set[str]:
    """Compute exact transitive dependency keys in pyodide-lock.json for root_packages."""
    packages: dict[str, Any] = lockfile.get("packages", {})
    by_norm: dict[str, str] = {}
    for key, meta in packages.items():
        by_norm[_normalize_pkg_name(key)] = key
        pkg_name = meta.get("name")
        if isinstance(pkg_name, str) and pkg_name:
            by_norm[_normalize_pkg_name(pkg_name)] = key

    resolved: set[str] = set()
    queue: list[str] = []
    for root in root_packages:
        norm = _normalize_pkg_name(root)
        if norm not in by_norm:
            raise KeyError(f"Package '{root}' not found in pyodide-lock.json")
        key = by_norm[norm]
        if key not in resolved:
            resolved.add(key)
            queue.append(key)

    while queue:
        cur = queue.pop()
        deps = packages[cur].get("depends") or []
        for dep in deps:
            norm = _normalize_pkg_name(dep)
            if norm not in by_norm:
                raise KeyError(f"Dependency '{dep}' (required by '{cur}') not found in pyodide-lock.json")
            dep_key = by_norm[norm]
            if dep_key not in resolved:
                resolved.add(dep_key)
                queue.append(dep_key)

    return resolved


def prune_lockfile(lockfile: dict[str, Any], keep_keys: set[str]) -> dict[str, Any]:
    """Return a copy of pyodide-lock.json containing only packages in keep_keys."""
    packages = lockfile.get("packages", {})
    pruned_pkgs = {k: v for k, v in packages.items() if k in keep_keys}
    return {
        "info": lockfile.get("info", {}),
        "packages": pruned_pkgs,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, expected_sha256: str | None = None, retries: int = 4) -> int:
    if dest.is_file() and dest.stat().st_size > 0:
        if not expected_sha256 or _sha256_file(dest).lower() == expected_sha256.lower():
            return dest.stat().st_size

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if expected_sha256:
                actual = hashlib.sha256(data).hexdigest()
                if actual.lower() != expected_sha256.lower():
                    raise ValueError(
                        f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
                    )
            tmp.write_bytes(data)
            tmp.replace(dest)
            return len(data)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_exc = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed downloading {url}: {last_exc}")


def fetch_bundle(out_dir: Path, version: str = PYODIDE_VERSION, base_url: str | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cdn_base = (base_url or f"https://cdn.jsdelivr.net/pyodide/v{version}/full").rstrip("/")

    lock_url = f"{cdn_base}/pyodide-lock.json"
    req = urllib.request.Request(lock_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        full_lock = json.loads(resp.read().decode("utf-8"))

    keep_keys = compute_dependency_closure(full_lock, ROOT_PACKAGES)
    pruned = prune_lockfile(full_lock, keep_keys)

    download_jobs: list[tuple[str, Path, str | None]] = []
    for fname in CORE_FILES:
        download_jobs.append((f"{cdn_base}/{fname}", out_dir / fname, None))

    expected_files: set[str] = set(CORE_FILES) | {"pyodide-lock.json"}
    for key in sorted(keep_keys):
        meta = pruned["packages"][key]
        fname = meta["file_name"]
        sha = meta.get("sha256")
        expected_files.add(fname)
        download_jobs.append((f"{cdn_base}/{fname}", out_dir / fname, sha))

    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(_download_file, url, dest, sha): dest.name
            for url, dest, sha in download_jobs
        }
        for fut in concurrent.futures.as_completed(futures):
            fname = futures[fut]
            size = fut.result()
            total_bytes += size
            print(f"  [ok] {fname} ({size / 1048576:.2f} MB)")

    lock_dest = out_dir / "pyodide-lock.json"
    lock_bytes = json.dumps(pruned, ensure_ascii=False, indent=2).encode("utf-8")
    lock_dest.write_bytes(lock_bytes)
    total_bytes += len(lock_bytes)

    # Remove stale files not in expected_files
    for existing in out_dir.iterdir():
        if existing.is_file() and existing.name not in expected_files:
            existing.unlink()

    summary = {
        "version": version,
        "packages": sorted(keep_keys),
        "file_count": len(expected_files),
        "total_mb": round(total_bytes / 1048576, 2),
    }
    print(
        f"Pyodide v{version} offline bundle ready in {out_dir}: "
        f"{summary['file_count']} files, {summary['total_mb']} MB, "
        f"packages={summary['packages']}"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch pruned offline Pyodide bundle for iOS")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "Resources" / "pyodide",
    )
    parser.add_argument("--version", default=PYODIDE_VERSION)
    parser.add_argument("--base-url", default=None)
    args = parser.parse_args(argv)
    fetch_bundle(args.out_dir, version=args.version, base_url=args.base_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
