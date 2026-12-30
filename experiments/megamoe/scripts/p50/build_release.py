"""Build a pinned performance or Timer wheel on the Linux host, without NPUs."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

from protocol import SHMEM_FILES, sdk_hashes, validate_proof, validate_sdk_proof


TEMPLATES = {
    "build/candidate.sh": "f9ddf748a47eb2eceefc848f5ec53a60bb904325e70345dd83f035f26c11052f",
    "build/precompile-native.py": "0a224cc2345f5625f4485d4eaa66b4e4d504ad1213084ca2373313ce611a251e",
    "build-dependencies.sha256": "6820176380251ee6ce9f9e0b32ac171795083f1f3f404f4153bda2508c8fdbc7",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def absolute(value):
    require(
        re.fullmatch(r"/[A-Za-z0-9_./-]+", value) and ".." not in Path(value).parts, "Expected an absolute Linux path"
    )
    return Path(value)


def read(*args):
    return subprocess.check_output(args, universal_newlines=True).strip()


def lock_shmem(root):
    """Pin the complete runtime plus the SDK's recorded source and header identity."""
    root = root.resolve(strict=True)
    return dict(root=str(root), sha256={name: sha256(root / name) for name in SHMEM_FILES})


def render(base, kind, candidate, bundle_hash, sdk=None):
    """Pin the source and Timer settings, adapting the verified legacy recipe."""
    files = {}
    for name, digest in TEMPLATES.items():
        data = (base / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, "Build input changed: " + name)
        files[name] = data
    script = files["build/candidate.sh"].decode()
    for key in ("commit", "tree"):
        value = candidate[key]
        require(re.fullmatch("[0-9a-f]{40}", value), "Invalid pinned " + key)
        script, count = re.subn(r"(?m)^" + key + r"=[0-9a-f]{40}$", key + "=" + value, script)
        require(count == 1, "Missing template " + key)
    detail = "ON" if kind == "timer" and candidate.get("timer_detail", True) else "OFF"
    expected = "False" if kind == "timer" and detail == "OFF" else '(kind=="timer")'
    require(
        "DEEPEP_MEGAMOE_TIMER_DETAIL=OFF" in script and 'and not meta["megamoe"]["timer_detail"]' in script,
        "Missing Timer Detail template controls",
    )
    # The pinned template predates runtime-only alignment. The worker
    # enables it during profiling and verify.py checks the actual events.
    for legacy in ("DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=ON ", 'meta["megamoe"]["bench_launch_barrier"] and '):
        require(script.count(legacy) == 1, "Unexpected launch barrier template")
        script = script.replace(legacy, "")
    mode = candidate.get("build_mode", "full")
    require(mode in ("w8a8_train", "full", "flexbal_train", "flexbal_dev"), "P50 requires a W8A8 training build")
    script = script.replace(
        "DEEPEP_MEGAMOE_TIMER_DETAIL=OFF",
        f"DEEPEP_MEGAMOE_TIMER_DETAIL={detail}\nexport DEEPEP_MEGAMOE_BUILD_MODE={mode}",
    )
    script = script.replace(
        'and not meta["megamoe"]["timer_detail"]',
        f'and meta["megamoe"]["timer_detail"] == {expected}\n'
        f"assert bool(_C.timer_detail_enabled) == {expected}\n"
        f'assert _C.build_mode == meta["megamoe"]["build_mode"] == "{mode}"',
    )
    # In full/train the public _C is BF16. Check Timer and transport against
    # the actual FlexBal provider, and hash every installed host/device pair
    # against its wheel member, including Native in w8a8_train.
    writer = "from deep_ep_experimental.megamoe import _C"
    payload = 'for f in (Path(core.__file__),Path(_C.__file__),Path(_C.__file__).with_name("libmegamoe_kernel.so")):'
    require(script.count(writer) == 1 and script.count(payload) == 1, "Unexpected native proof template")
    # A BF16 primary extension also has w8a8_balance_protocol == 5.
    # Use exactly the same provider resolution as worker.flexbal_extension.
    script = script.replace(
        writer,
        """try:
    from deep_ep_experimental.megamoe._flexbal.api import _extension
except ModuleNotFoundError as error:
    if error.name != "deep_ep_experimental.megamoe._flexbal":
        raise
    from deep_ep_experimental.megamoe import _C
else:
    _C = _extension()
assert _C.w8a8_balance_protocol == 5 and callable(_C.flexbal_pipeline_masks)""",
    )
    script = script.replace(payload, 'for f in (Path(core.__file__), *sorted(Path(_C.__file__).parent.glob("*.so"))):')
    dependencies = [line for line in files["build-dependencies.sha256"].decode().splitlines() if " /reference/" in line]
    if sdk is not None:
        # Replace only the pinned SDK portion. CATLASS, CANN, Python and
        # every unrelated dependency in the approved template stay pinned.
        old = "/reference/merged-ce07b8c/third-party/shmem/install/shmem"
        check = "sha256sum -c /job/build-dependencies.sha256"
        proof = "native_payload=actual,"
        require(
            all(script.count(token) == 1 for token in ("export SHMEM_ROOT=" + old, check, proof)),
            "Unexpected SHMEM template",
        )
        script = script.replace("export SHMEM_ROOT=" + old, "export SHMEM_ROOT=/shmem")
        script = script.replace(
            check, check + '\npython scripts/record_shmem_sdk.py --sdk "$SHMEM_ROOT" --check --require-release-patch'
        )
        script = script.replace(proof, proof + 'sdk_manifest_sha256=sha("/shmem/deepep-sdk.json"),')
        dependencies = [line for line in dependencies if " " + old + "/" not in line]
        hashes = sdk_hashes(sdk)
        dependencies.extend(hashes[name] + "  /shmem/" + name for name in SHMEM_FILES)
    files["build/candidate.sh"] = script.encode()
    require(dependencies and re.fullmatch("[0-9a-f]{64}", bundle_hash), "Invalid dependency manifest")
    dependencies.append(bundle_hash + "  /job/source.bundle")
    files["build-dependencies.sha256"] = ("\n".join(dependencies) + "\n").encode()
    return files


def verify(folder, kind, candidate, files, sdk=None):
    for name, data in files.items():
        require((folder / name).read_bytes() == data, "Stale release recipe: " + name)
    source = folder / ("source-" + kind)
    git = ["git", "-C", str(source)]
    require(
        read(*git, "rev-parse", "HEAD", "HEAD^{tree}").split() == [candidate["commit"], candidate["tree"]],
        "Source checkout does not match candidate",
    )
    subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "experiments/megamoe/tests"], check=True)
    wheels = folder / "wheels" / kind
    (wheel,) = wheels.glob("*.whl")
    raw = (wheels / "native-proof.json").read_text()
    # CANN may log warnings on stdout before the template's final JSON line.
    lines = [line for line in raw.splitlines() if line.startswith('{"commit"')]
    (proof,) = [json.loads(line) for line in (lines or [raw])]
    validate_proof(proof, candidate)
    validate_sdk_proof(proof, sdk)
    require(sha256(wheel) == proof["wheel_sha256"], "Wheel digest mismatch")
    expected = proof["wheel_sha256"] + "  " + wheel.relative_to(folder).as_posix()
    require((wheels / "SHA256SUMS").read_text().strip() == expected, "Wheel manifest mismatch")
    meta = proof["build"]["megamoe"]
    require(
        meta["build_mode"] == candidate.get("build_mode", "full")
        and meta["timer"] is (kind == "timer")
        and meta["timer_detail"] is (kind == "timer" and candidate.get("timer_detail", True))
        and meta["udma"] is True,
        "Invalid wheel build mode",
    )
    payload = proof["native_payload"]
    for name, digest in payload.items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Unexpected payload path")
        require(sha256(folder / "installed" / kind / name) == digest, "Installed payload mismatch: " + name)


def build(config, kind):
    os.umask(0o002)
    require(type(config.get("timer_detail", True)) is bool, "timer_detail must be boolean")
    candidate = dict(config["candidate"], timer_detail=config.get("timer_detail", True))
    inputs = config["build"]
    image, account, group = config["image"], config["account"], str(config["group"])
    require(kind in ("perf", "timer") and group.isdigit(), "Invalid release mode or GID")
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", image), "Expected immutable Docker image ID")
    require(re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]*", account), "Invalid build account")
    root = absolute(config["root"])
    dest = absolute(candidate[kind + "_release"])
    base, reference = absolute(inputs["base"]), absolute(inputs["reference"])
    bundle, digest = absolute(inputs["bundle"]), inputs["bundle_sha256"]
    sdk = inputs.get("shmem")
    files = render(base, kind, candidate, digest, sdk)
    require(root.is_dir() and dest.name == candidate["commit"] + "-" + kind, "Invalid release destination")
    if dest.exists():
        require((dest / "ready").is_file(), "Incomplete release already exists: " + str(dest))
        verify(dest, kind, candidate, files, sdk)
        return dest

    require(read("docker", "image", "inspect", "--format", "{{.Id}}", image) == image, "Image not available")
    require(reference.is_dir(), "Missing reference directory")
    mounts = []
    if sdk is not None:
        root_sdk = absolute(sdk["root"])
        require(lock_shmem(root_sdk)["sha256"] == sdk_hashes(sdk), "SHMEM dependency digest mismatch")
        mounts = ["-v", f"{root_sdk}:/shmem:ro"]
    job = dest.with_name(dest.name + ".build-" + uuid.uuid4().hex[:12])
    job.mkdir(parents=True)
    print("CPU build directory", job, flush=True)
    local = job / "source.bundle"
    shutil.copyfile(str(bundle), str(local))
    require(sha256(local) == digest, "Bundle digest mismatch")
    require(
        read("git", "bundle", "list-heads", str(local), "HEAD").split() == [candidate["commit"], "HEAD"],
        "Bundle HEAD differs from pinned commit",
    )
    source = job / ("source-" + kind)
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    git = ["git", "-C", str(source)]
    subprocess.run(git + ["fetch", "-q", str(local), "HEAD"], check=True)
    subprocess.run(git + ["checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    require(
        read(*git, "rev-parse", "HEAD", "HEAD^{tree}").split() == [candidate["commit"], candidate["tree"]],
        "Unexpected source tree",
    )
    (job / "build").mkdir()
    for name, data in files.items():
        (job / name).write_bytes(data)
    uid, gid = os.getuid(), os.getgid()
    (job / "passwd").write_text(f"root:x:0:0:root:/root:/bin/bash\n{account}:x:{uid}:{gid}:NPU runner:/tmp:/bin/bash\n")
    (job / "group").write_text(
        f"root:x:0:\nHwHiAiUser:x:1000:{account}\n{account}:x:{gid}:\nshare:x:{group}:{account}\n"
    )
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--user",
        f"{uid}:{gid}",
        "--group-add",
        group,
        "--group-add",
        "1000",
        "--cpus=8",
        "--tmpfs",
        "/tmp:rw,exec,size=16g",
        "-v",
        f"{job}:/job",
        "-v",
        f"{job}/passwd:/etc/passwd:ro",
        "-v",
        f"{job}/group:/etc/group:ro",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{reference}:/reference:ro",
        *mounts,
        "-v",
        "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
        "--entrypoint",
        "/usr/bin/timeout",
        image,
        "-k",
        "8",
        "4200",
        "bash",
        "/job/build/candidate.sh",
        kind,
    ]
    with (job / "build.log").open("wb") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    verify(job, kind, candidate, files, sdk)
    (job / "ready").touch(exist_ok=False)
    # A failed build stays in its unique staging directory with its log.
    # A racing complete release is never overwritten.
    require(not dest.exists(), "Another build published this release")
    job.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("perf", "timer", "lock-shmem"))
    parser.add_argument("config", type=Path, help="Site JSON or installed SDK root for lock-shmem")
    args = parser.parse_args()
    if args.kind == "lock-shmem":
        print(json.dumps({"shmem": lock_shmem(args.config)}, indent=2))
    else:
        print(build(json.loads(args.config.read_text(encoding="utf-8-sig")), args.kind), flush=True)
