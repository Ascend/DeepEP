# Copyright (c) 2026, Lu Lu
"""Install the public daily x86_64 toolkit and Ascend 950 ops in a disposable Nightly job container."""

import argparse
from http.client import IncompleteRead
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from urllib.error import ContentTooShortError, HTTPError, URLError
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

OBS = "https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com/"
PREFIX = "version_combo_snapshot/9.3.0/latest/run/x86_64-linux/"
PACKAGE = re.compile(r"Ascend-cann-(toolkit|950-ops)_([0-9][A-Za-z0-9.+-]*)_linux-x86_64\.run")


def _retryable(error):
    if isinstance(error, HTTPError):
        return error.code in (408, 429, 500, 502, 503, 504)
    if isinstance(error, ContentTooShortError):
        return True
    if isinstance(error, URLError):
        error = error.reason
    if isinstance(error, socket.gaierror):
        return error.errno == socket.EAI_AGAIN
    return isinstance(error, (TimeoutError, ConnectionError, IncompleteRead))


def _fetch_with_retry(label, fetch, *args):
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            return fetch(*args)
        except (OSError, IncompleteRead) as exc:
            if attempt == max_attempts or not _retryable(exc):
                raise
            if isinstance(exc, HTTPError):
                exc.close()
            delay = 5 * attempt
            print(f"{label} attempt {attempt}/{max_attempts} failed: {exc}. Retrying in {delay}s", flush=True)
            time.sleep(delay)


def _read_listing():
    with urlopen(f"{OBS}?prefix={PREFIX}", timeout=30) as response:
        return response.read()


def daily_packages():
    listing = ET.fromstring(_fetch_with_retry("CANN listing", _read_listing))
    if listing.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete daily CANN listing")

    packages = {}
    versions = set()
    for item in listing.findall("{*}Contents"):
        key = item.findtext("{*}Key", "")
        match = PACKAGE.fullmatch(key.removeprefix(PREFIX))
        if not key.startswith(PREFIX) or not match:
            continue
        kind, version = match.groups()
        if kind in packages:
            raise ValueError(f"Ambiguous daily CANN package: {kind}")
        etag = item.findtext("{*}ETag", "")
        size = int(item.findtext("{*}Size", "0"))
        if size <= 0 or not re.fullmatch(r'"[0-9a-fA-F]{32}(?:-[0-9]+)?"', etag):
            raise ValueError(f"Invalid size or ETag for {key}")
        versions.add(version)
        packages[kind] = (match[0], etag, size)
    if len(packages) != 2 or len(versions) != 1:
        raise ValueError("Expected one matching daily CANN toolkit and Ascend 950 ops pair")
    return packages["toolkit"], packages["950-ops"]


def _download(package, etag, size):
    request = Request(OBS + PREFIX + package.name, headers={"If-Match": etag})
    with urlopen(request, timeout=120) as response:
        if response.status != 200 or response.geturl() != request.full_url or response.headers.get("ETag") != etag:
            raise RuntimeError(f"Unexpected daily CANN response for {package.name}")
        # Discard any partial download from the previous attempt.
        with package.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
    received = package.stat().st_size
    if received < size:
        raise ContentTooShortError(f"{package.name}: received {received} of {size} bytes", None)
    if received > size:
        raise RuntimeError(f"Incorrect download size for {package.name}")


def _install_log():
    root = Path("/") if os.geteuid() == 0 else Path.home()
    return root / "var/log/ascend_seclog/ascend_install.log"


def _log_position(path):
    try:
        info = path.lstat()
        if stat.S_ISREG(info.st_mode):
            return info.st_ino, info.st_size
    except OSError:
        pass
    return None, 0


def _report_failure(path, previous):
    # Only print diagnostics appended by this installer, not the image's installation history.
    inode, size = _log_position(path)
    if inode is None:
        return
    start = previous[1] if previous[0] == inode and previous[1] <= size else 0
    try:
        with path.open("rb") as log:
            log.seek(max(start, size - 16384))
            for line in log.read(16384).decode(errors="replace").splitlines():
                if "[ERROR]" in line or "[WARNING]" in line:
                    print(f"CANN: {line}", file=sys.stderr)
    except OSError:
        pass


def install(destination):
    if platform.machine() != "x86_64":
        raise RuntimeError("The A5 nightly job requires x86_64")
    if os.getenv("GITHUB_ACTIONS") != "true" or os.getenv("GITHUB_EVENT_NAME") not in ("schedule", "workflow_dispatch"):
        raise RuntimeError("Run only in the disposable GitHub Actions Nightly container")
    if not destination.is_absolute():
        raise ValueError("Use a new absolute CANN installation directory")
    destination.mkdir(mode=0o700)
    destination.chmod(0o755 if os.geteuid() == 0 else 0o750)

    # Pin both objects before downloading. OBS may replace latest during the job.
    for name, etag, size in daily_packages():
        print(f"Downloading {name} ({size} bytes, ETag {etag})", flush=True)
        with tempfile.TemporaryDirectory() as work:
            _fetch_with_retry(name, _download, Path(work) / name, etag, size)
            log = _install_log()
            previous = _log_position(log)
            try:
                subprocess.run(
                    ["bash", f"./{name}", "--install", "--quiet", f"--install-path={destination}"], cwd=work, check=True
                )
            except subprocess.CalledProcessError:
                _report_failure(log, previous)
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    install(parser.parse_args().destination)
