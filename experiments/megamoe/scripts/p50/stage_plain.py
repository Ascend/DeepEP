"""Stage a committed perf + ordinary Timer pair via an existing lab deployment helper."""

import argparse
import importlib.util
import json
from pathlib import Path
import re
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("helper", type=Path, help="Local path to the lab's deploy.py")
    parser.add_argument("commit", help="Full Git SHA of this checkout")
    args = parser.parse_args()
    sha = args.commit
    if not re.fullmatch("[0-9a-f]{40}", sha):
        parser.error("Use a full Git SHA")
    spec = importlib.util.spec_from_file_location("lab_deploy", args.helper.resolve(strict=True))
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    if lab.REPO.resolve() != Path(__file__).resolve().parents[4]:
        parser.error("The deployment helper points at a different repository")
    if lab.git("rev-parse", "HEAD").decode().strip() != sha or lab.git("status", "--porcelain"):
        parser.error("Expected a clean checkout at the requested commit")
    work = lab.HERE / "deployments" / sha
    profile = json.loads(lab.PROFILE.read_text(encoding="utf-8-sig"))
    profile.update(timer_detail=False, prebuilt_only=True)
    # stage() writes a complete immutable pair. Don't edit a deployed profile in place.
    if (work / "p50.local.json").exists():
        parser.error(f"Deployment already staged or interrupted. Inspect {work} before retrying")
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        lab.PROFILE = Path(tmp) / "plain.json"
        lab.PROFILE.write_text(json.dumps(profile), encoding="utf-8")
        lab.stage(sha, work)
    config = json.loads((work / "p50.local.json").read_text(encoding="utf-8"))
    if config.get("timer_detail") is not False or config.get("prebuilt_only") is not True:
        raise RuntimeError("Lab helper did not preserve the requested build contract")
    print("Share:", config["root"])
    print("Nodes:", ",".join(lab.NODES))
    for kind in ("perf", "timer"):
        print(kind, config["candidate"][kind + "_release"] + f"/wheels/{kind}/*.whl")


if __name__ == "__main__":
    main()
