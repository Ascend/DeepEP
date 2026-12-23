# Copyright (c) 2026, Lu Lu
"""Upload the wheel verified by Nightly CI to one OBS destination."""

import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re


def verified_wheel(reports):
    dist = reports / "package/dist"
    wheels = list(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Expected exactly one Nightly wheel")
    wheel = wheels[0]
    if (
        not wheel.is_file()
        or wheel.resolve() != wheel.absolute()
        or not re.fullmatch(r"ascend_deepep-[A-Za-z0-9_.+-]+\.whl", wheel.name)
    ):
        raise ValueError("Expected a regular ascend_deepep wheel")

    # Only upload the same bytes that passed the device checks. OBS checks Content-MD5 on receipt.
    report = json.loads((reports / "result.json").read_text(encoding="utf-8"))
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with wheel.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha256.update(chunk)
            md5.update(chunk)
    if report["status"] != "success" or sha256.hexdigest() != report["wheel_sha256"]:
        raise ValueError("Wheel does not match a successful Nightly report")
    return wheel, base64.b64encode(md5.digest()).decode("ascii")


def upload(reports):
    import certifi
    from obs import ObsClient, PutObjectHeader

    region = os.environ["OBS_REGION"]
    target = re.fullmatch(r"obs://([a-z0-9][a-z0-9-]{1,61}[a-z0-9])/((?:[A-Za-z0-9_-]+/)+)", os.environ["OBS_DEST"])
    if not target or not re.fullmatch(r"[a-z]+-[a-z]+-[0-9]+", region):
        raise ValueError("Expected an OBS region and an obs://bucket/prefix/ destination")
    bucket, prefix = target.groups()
    wheel, md5 = verified_wheel(reports)
    key = prefix + wheel.name
    with closing(
        ObsClient(
            access_key_id=os.environ["OBS_AK"],
            secret_access_key=os.environ["OBS_SK"],
            server=f"https://obs.{region}.myhuaweicloud.com",
            ssl_verify=certifi.where(),
            is_signature_negotiation=False,
            max_retry_count=3,
            # OBS SDK 3.26.6 stops at the first redirect with 1. Zero also disables retries.
            max_redirect_count=1,
        )
    ) as client:
        client.context.check_hostname = True
        response = client.putFile(bucket, key, str(wheel), headers=PutObjectHeader(md5=md5))
        if not 200 <= response.status < 300:
            raise RuntimeError(
                f"OBS upload failed: HTTP {response.status}, {response.errorCode}, request {response.requestId}"
            )
    print(f"Uploaded obs://{bucket}/{key}")


if __name__ == "__main__":
    upload(Path("reports"))
