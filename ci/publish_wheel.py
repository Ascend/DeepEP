# Copyright (c) 2026, Lu Lu
"""Upload verified Nightly wheels or preview the reserved release destination."""

import argparse
import base64
from contextlib import closing
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re

VERSION_PART = r"(?:0|[1-9][0-9]*)"
RELEASE_DEST = "obs://ascend-artifcat-packages/pypi/packages/ascend/repos/pypi/ascend-deepep/"
DATED_WHEEL = re.compile(
    rf"ascend_deepep-(?P<version>{VERSION_PART}\.{VERSION_PART}\.{VERSION_PART}"
    r"\.(?P<dev>dev)?(?P<day>[1-9][0-9]{7}))(?:-[1-9][0-9]*)?(?:-[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*){3}\.whl"
)


def _digests(path):
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.digest()


def verified_wheel(package, channel):
    dist = package / "dist"
    wheels = list(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Expected exactly one wheel")
    wheel = wheels[0]
    match = DATED_WHEEL.fullmatch(wheel.name)
    if not match or not wheel.is_file() or wheel.resolve() != wheel.absolute():
        raise ValueError("Expected a dated ascend_deepep wheel with an optional positive build tag")
    wheel_channel = "nightly" if match["dev"] else "release"
    if wheel_channel != channel:
        raise ValueError("Wheel version does not match the requested channel")
    datetime.strptime(match["day"], "%Y%m%d")
    validation = json.loads((package / "validation.json").read_text(encoding="utf-8"))
    if validation["build_info"]["source_version"] != match["version"]:
        raise ValueError("Wheel filename does not match the validated build version")
    # Changing only the build tag leaves the version and file digest unchanged.
    if validation["wheel_filename"] != wheel.name:
        raise ValueError("Wheel filename differs from the validated filename")
    sha256, md5 = _digests(wheel)
    if sha256 != validation["wheel_sha256"]:
        raise ValueError("Wheel does not match the validated package")
    return wheel, sha256, md5


def _target(name):
    region = os.environ[f"{name}_REGION"]
    dest = os.environ[f"{name}_DEST"]
    target = re.fullmatch(r"obs://([a-z0-9][a-z0-9-]{1,61}[a-z0-9])/((?:[A-Za-z0-9_-]+/)+)", dest)
    if not target or not re.fullmatch(r"[a-z]+-[a-z]+-[0-9]+", region):
        raise ValueError("Expected an OBS region and an obs://bucket/prefix/ destination")
    if dest.endswith("/latest/"):
        raise ValueError(f"{name}_DEST must point to the Nightly directory without /latest/")
    if dest.startswith(RELEASE_DEST):
        raise ValueError(f"{name}_DEST cannot publish Nightly wheels under the release directory")
    return target.groups()


def _client(name):
    import certifi
    from obs import ObsClient

    region = os.environ[f"{name}_REGION"]
    client = ObsClient(
        access_key_id=os.environ[f"{name}_AK"],
        secret_access_key=os.environ[f"{name}_SK"],
        server=f"https://obs.{region}.myhuaweicloud.com",
        ssl_verify=certifi.where(),
        is_signature_negotiation=False,
        max_retry_count=3,
        # OBS SDK 3.26.6 stops at the first redirect with 1. Zero also disables retries.
        max_redirect_count=1,
    )
    client.context.check_hostname = True
    return closing(client)


def _put(client, bucket, key, path, digest):
    from obs import PutObjectHeader

    headers = PutObjectHeader(md5=base64.b64encode(digest).decode("ascii"))
    response = client.putFile(bucket, key, str(path), headers=headers)
    if not 200 <= response.status < 300:
        raise RuntimeError(
            f"OBS upload failed: HTTP {response.status}, {response.errorCode}, request {response.requestId}"
        )
    print(f"Uploaded obs://{bucket}/{key}")


def upload(reports):
    # Only upload the same bytes that passed the device checks. OBS checks Content-MD5 on receipt.
    wheel, sha256, digest = verified_wheel(reports / "package", "nightly")
    report = json.loads((reports / "result.json").read_text(encoding="utf-8"))
    if report["status"] != "success" or sha256 != report["wheel_sha256"]:
        raise ValueError("Wheel does not match a successful Nightly report")
    stage_bucket, stage_prefix = _target("STAGING")
    bucket, prefix = _target("NIGHTLY")

    with _client("STAGING") as staging, _client("NIGHTLY") as packages:
        _put(staging, stage_bucket, stage_prefix + wheel.name, wheel, digest)
        _put(packages, bucket, prefix + wheel.name, wheel, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview-release", type=Path, metavar="PACKAGE_DIR", help="Print the release URI without uploading"
    )
    args = parser.parse_args()
    if args.preview_release is not None:
        wheel, _, _ = verified_wheel(args.preview_release, "release")
        print(f"Preview only: {RELEASE_DEST}{wheel.name}")
        return
    upload(Path("reports"))


if __name__ == "__main__":
    main()
