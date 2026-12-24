# Copyright (c) 2026, Lu Lu
"""Publish the verified Nightly wheel under its Beijing date and latest."""

import base64
from contextlib import closing
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re

WHEEL = re.compile(r"ascend_deepep-[A-Za-z0-9_.+-]+\.whl")
NIGHTLY_WHEEL = re.compile(r"ascend_deepep-[A-Za-z0-9_.+]+-(?P<day>[0-9]{8})(?:-[A-Za-z0-9_.]+){3}\.whl")


def _digests(path):
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.digest()


def _wheel_day(name):
    match = NIGHTLY_WHEEL.fullmatch(name)
    if not match:
        return None
    day = match["day"]
    try:
        datetime.strptime(day, "%Y%m%d")
    except ValueError:
        return None
    return day


def verified_wheel(reports):
    dist = reports / "package/dist"
    wheels = list(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Expected exactly one Nightly wheel")
    wheel = wheels[0]
    # Use the build date even when the device checks finish after midnight.
    day = _wheel_day(wheel.name)
    if not wheel.is_file() or wheel.resolve() != wheel.absolute() or day is None:
        raise ValueError("Expected a regular ascend_deepep wheel with a YYYYMMDD build tag")

    # Only upload the same bytes that passed the device checks. OBS checks Content-MD5 on receipt.
    report = json.loads((reports / "result.json").read_text(encoding="utf-8"))
    sha256, md5 = _digests(wheel)
    if report["status"] != "success" or sha256 != report["wheel_sha256"]:
        raise ValueError("Wheel does not match a successful Nightly report")
    return wheel, md5, day


def _target(name):
    region = os.environ[f"{name}_REGION"]
    target = re.fullmatch(r"obs://([a-z0-9][a-z0-9-]{1,61}[a-z0-9])/((?:[A-Za-z0-9_-]+/)+)", os.environ[f"{name}_DEST"])
    if not target or not re.fullmatch(r"[a-z]+-[a-z]+-[0-9]+", region):
        raise ValueError("Expected an OBS region and an obs://bucket/prefix/ destination")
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


def _check(response, action):
    if not 200 <= response.status < 300:
        raise RuntimeError(
            f"OBS {action} failed: HTTP {response.status}, {response.errorCode}, request {response.requestId}"
        )


def _put(client, bucket, key, path, digest):
    from obs import PutObjectHeader

    headers = PutObjectHeader(md5=base64.b64encode(digest).decode("ascii"))
    _check(client.putFile(bucket, key, str(path), headers=headers), "upload")
    print(f"Uploaded obs://{bucket}/{key}")


def _objects(client, bucket, prefix):
    result = client.listObjects(bucket, prefix=prefix)
    _check(result, "list")
    if result.body.is_truncated is not False:
        raise RuntimeError(f"Incomplete OBS listing for {prefix}")
    return result.body.contents or []


def _matches(objects, key, digest):
    # OBS returns the MD5 of these single-part uploads as a quoted ETag.
    return any(item.key == key and (item.etag or "").strip('"').lower() == digest.hex() for item in objects)


def upload(reports):
    wheel, digest, day = verified_wheel(reports)
    stage_bucket, stage_prefix = _target("STAGING")
    bucket, latest = _target("NIGHTLY")
    if not latest.endswith("/latest/"):
        raise ValueError("NIGHTLY_DEST must end with /latest/")
    dated_key = f"{latest.removesuffix('latest/')}{day}/{wheel.name}"
    latest_key = latest + wheel.name

    with _client("STAGING") as staging, _client("NIGHTLY") as release:
        previous = _objects(release, bucket, latest)
        current = _matches(previous, latest_key, digest)
        archived = _matches(_objects(release, bucket, dated_key), dated_key, digest)

        # Staging is write-only. A failed publish may have left different bytes under the same name.
        _put(staging, stage_bucket, stage_prefix + wheel.name, wheel, digest)
        if not archived:
            _put(release, bucket, dated_key, wheel, digest)

        # An older retry may repair its archive, but must not replace or delete a newer wheel in latest/.
        for item in previous:
            published_day = _wheel_day(item.key.removeprefix(latest))
            if published_day and published_day > day:
                print(f"Leaving latest/ unchanged: {published_day} is newer than {day}")
                return

        if not current:
            _put(release, bucket, latest_key, wheel, digest)

        # Retry cleanup even when both copies of the new wheel are already present.
        for item in previous:
            if (
                item.key != latest_key
                and item.key.startswith(latest)
                and WHEEL.fullmatch(item.key.removeprefix(latest))
            ):
                _check(release.deleteObject(bucket, item.key), "remove old wheel")


if __name__ == "__main__":
    upload(Path("reports"))
