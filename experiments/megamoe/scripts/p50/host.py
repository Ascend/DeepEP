"""A foreground agent for one eligible node, executed by the SSH coordinator."""

import contextlib
import json
import math
import os
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path


DEVICES = [str(index) for index in range(8)]
NODE_PATTERN = r"lab(?:1|2|3|9|11|12)-[1235678]"
DEVICE_FILES = ["/dev/davinci" + index for index in DEVICES]
ANONYMOUS = "has used by container, ns id 0"


def read(*args):
    return subprocess.check_output(args, timeout=10, universal_newlines=True).strip()


def driver_reservations(raw):
    blocks = re.split(r"(?m)^udevid (?=\d+ )", raw)[1:]
    by_id = {block.split()[0]: block for block in blocks}
    if not set(DEVICES) <= set(by_id):
        raise RuntimeError("Incomplete /proc/uda/udevice inventory")
    return {
        index: [
            line.strip()
            for line in by_id[index].splitlines()
            if re.search("has used by container|shared dev used by ns id", line)
        ]
        for index in DEVICES
    }


def fuser_pids():
    if not all(Path(path).exists() for path in DEVICE_FILES):
        raise RuntimeError("Incomplete davinci device-file inventory")
    result = subprocess.run(
        ["sudo", "-n", "fuser", *DEVICE_FILES],
        timeout=8,
        universal_newlines=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
        return []
    tokens = result.stdout.split()
    if result.returncode or not tokens or not all(token.isdigit() for token in tokens):
        raise RuntimeError("Unable to verify device-file occupancy: " + result.stderr.strip())
    return sorted({int(token) for token in tokens})


def snapshot():
    raw = read("npu-smi", "info")
    ok = sorted(set(re.findall(r"^\|\s*([0-7])\s*\|\s*Ascend950DT\s*\|\s*OK\s*\|", raw, re.M)))
    idle = sorted(set(re.findall(r"No running processes found in NPU ([0-7])", raw)))
    process_rows = re.findall(r"^\|\s*([0-7])\s*\|\s*(\d+)\s*\|", raw, re.M)
    driver_file = "/proc/uda/udevice"
    reservations = driver_reservations(
        Path(driver_file).read_text() if os.access(driver_file, os.R_OK) else read("sudo", "-n", "cat", driver_file)
    )
    return dict(
        ok=ok,
        idle=idle,
        npu_pids=sorted({int(pid) for _, pid in process_rows}),
        npu_processes={
            index: [int(pid) for device, pid in process_rows if device == index]
            for index in DEVICES
            if any(device == index for device, _ in process_rows)
        },
        fuser_pids=fuser_pids(),
        reserved={index: lines for index, lines in reservations.items() if lines},
    )


def free(state):
    return (
        state["ok"] == DEVICES
        and state["idle"] == DEVICES
        and not state["npu_pids"]
        and not state["fuser_pids"]
        and not state["reserved"]
    )


def environment(a):
    root = Path(a["root"])
    # Every node independently verifies the same pinned runtime, EP data address and writable share.
    if not root.is_dir() or not os.access(str(root), os.W_OK | os.X_OK):
        raise RuntimeError("Benchmark share is not writable")
    mounts = read("findmnt", "-rn", "-T", str(root), "-o", "FSTYPE,SOURCE,TARGET").splitlines()
    shared = [mount for mount in mounts if mount.startswith(("nfs ", "nfs4 "))]
    if len(shared) != 1:
        raise RuntimeError("Benchmark root is not on the shared NFS mount")
    if read("docker", "image", "inspect", "--format", "{{.Id}}", a["image"]) != a["image"]:
        raise RuntimeError("Pinned runtime image unavailable")
    interface = read("ip", "-4", "-brief", "addr", "show", "dev", a["interface"])
    if not any(field.split("/")[0] == a["data_host"] for field in interface.split()):
        raise RuntimeError("Expected data-plane address is not present")
    return dict(uid=os.getuid(), gid=os.getgid(), mount=shared[0], data_host=a["data_host"])


def container(name, token):
    result = subprocess.run(
        [
            "docker",
            "inspect",
            "--type",
            "container",
            "--format",
            '{{.Id}} {{index .Config.Labels "ep32.p50"}} {{.State.Pid}}',
            name,
        ],
        timeout=10,
        universal_newlines=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode and re.search(r"No such (object|container)", result.stderr, re.I):
        return None
    fields = result.stdout.split()
    if (
        result.returncode
        or len(fields) != 3
        or fields[1] != token
        or not re.fullmatch(r"[a-f0-9]{64}", fields[0])
        or not fields[2].isdigit()
    ):
        raise RuntimeError("Container ownership could not be verified: " + name)
    return fields[0], int(fields[2])


def stop_own(name, token):
    owned = container(name, token)
    if owned:
        result = subprocess.run(
            ["docker", "rm", "-f", owned[0]],
            timeout=15,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        if result.returncode and container(name, token) is not None:
            raise RuntimeError("Owned container removal failed: " + result.stderr.strip())


def identity(folder):
    fields = (folder / "stat").read_text().rsplit(")", 1)[1].split()
    return fields[19], fields[0]


def verify_holders(pids, cid, owned, proc=Path("/proc")):
    live = set()
    for pid in pids:
        folder = proc / str(pid)
        try:
            before, _ = identity(folder)
            member = cid in (folder / "cgroup").read_text()
            started, state = identity(folder)
        except (FileNotFoundError, ProcessLookupError):
            continue
        if before == started and member:
            owned[pid] = started
            if state not in ("Z", "X", "x"):
                live.add(pid)
        elif state not in ("Z", "X", "x") or owned.get(pid) != started or started != before:
            raise RuntimeError("External or unverified NPU PID {}; yielding".format(pid))
    return live


class UnverifiedReservation(RuntimeError):
    def __init__(self, message, *, pending=False):
        super().__init__(message)
        self.pending = pending


def driver_namespaces(strict=False):
    path = Path("/proc/uda/namespace_node")
    if not path.exists():
        return {}
    try:
        raw = path.read_text() if os.access(path, os.R_OK) else read("sudo", "-n", "cat", str(path))
    except (OSError, subprocess.SubprocessError):
        if strict:
            raise
        return {}
    return {ns_id: int(pid) for ns_id, pid in re.findall(r"(?m)^ns_id\s+(\d+)\b[^\n]*?\broot_tgid\s+(\d+)\b", raw)}


def own_live_pid(pid, cid, proc):
    folder = proc / str(pid)
    try:
        started, state = identity(folder)
        member = cid in (folder / "cgroup").read_text()
        return member and state not in ("Z", "X", "x") and identity(folder)[0] == started
    except (OSError, IndexError, ValueError):
        return False


def pending_host_mapping(state, elapsed):
    # The UDA inventory can expose the root namespace between the device
    # claim and creation of the per-container namespace. Never count it as ours.
    return (
        elapsed < 18
        and state["idle"] == DEVICES
        and not state["fuser_pids"]
        and not state["npu_pids"]
        and not state["npu_processes"]
        and state["reserved"] == {d: ["has used by container, ns id 128"] for d in DEVICES}
        and driver_namespaces(strict=True).get("128") == 1
    )


def verify_reservations(state, cid, init_pid, proc=Path("/proc")):
    if not state["reserved"]:
        return
    driver = driver_namespaces()
    namespaces = set()
    for resource in ("pid", "mnt", "user"):
        if init_pid:
            try:
                target = os.readlink("/proc/{}/ns/{}".format(init_pid, resource))
            except PermissionError:
                target = read("sudo", "-n", "readlink", "/proc/{}/ns/{}".format(init_pid, resource))
            except FileNotFoundError:
                continue
            namespaces.update(re.findall(r"\d+", target))
    pending = None
    for device, lines in state["reserved"].items():
        for line in lines:
            match = re.search(r"ns id\s*[=:]?\s*(\d+(?:\s+\d+)*)", line)
            ns_ids = match[1].split() if match else [None]
            container_id = re.search(r"container\s*[=:]?\s*([a-f0-9]{12,64})(?![a-f0-9])", line)
            for ns_id in ns_ids:
                if container_id:
                    known = cid.startswith(container_id[1])
                elif ns_id in driver:
                    # A mapped driver ID is stronger than a coincident Linux inode.
                    known = own_live_pid(driver[ns_id], cid, proc)
                elif ns_id and ns_id != "0":
                    known = ns_id in namespaces
                else:
                    known = any(own_live_pid(pid, cid, proc) for pid in state["npu_processes"].get(device, ()))
                if known:
                    continue
                message = "Unverified driver reservation on device {} (ns id {}, mapped {}); yielding".format(
                    device, ns_id, ns_id in driver
                )
                if line == ANONYMOUS and "0" not in driver:
                    pending = UnverifiedReservation(message, pending=True)
                else:
                    raise UnverifiedReservation(message)
    if pending:
        raise pending


def complete_report(a):
    # This is only an exit-race guard. The independent CPU verifier still
    # checks placement, numerical results, raw traces and Timer artifacts.
    from protocol import (
        EP,
        EXTRA_BWD_FLAGS,
        FWD_FLAGS,
        OUTPUTS,
        SCOPES,
        expected_masks,
        identity as source_id,
        phase_config,
        read_json,
        sha_id,
    )

    run, kind = Path(a["run"]), a["kind"]
    if (
        kind not in ("perf", "timer")
        or run.parent != Path(a["root"]) / "results"
        or not re.fullmatch(r"\d{8}T\d{6}Z-ep32-p(?:50|90)(?:-(?:200b|1t))?-[0-9a-f]{16}", run.name)
        or run.name.rsplit("-", 1)[1] != a["token"]
    ):
        return False
    raw = run / kind / "raw"
    try:
        lock = read_json(run / "payload" / "source_lock.json")
        job = read_json(run / kind / "job.json")
        report = read_json(raw / "report.json")
        guard, ranks = report["guard"], report["ranks"]
        config = phase_config(lock, kind)
        if (
            any(a[key] != lock[key] for key in ("nodes", "image", "pipeline", "planner", "bwd_qp4", "bwd_w1_mte"))
            or a.get("automatic_transport", False) != lock.get("automatic_transport", False)
            or a.get("owner_all_peer_get", False) != lock.get("owner_all_peer_get", False)
            or any(a.get(k, False) != lock.get(k, False) for k in (*EXTRA_BWD_FLAGS, *FWD_FLAGS))
            or job["kind"] != kind
            or job["release"] != a["release"]
            or not sha_id(job["wheel_sha256"])
            or report["wheel_sha256"] != job["wheel_sha256"]
            or report["source"] != source_id(lock)
            or report["config"] != config
            or report["passed"] is not True
            or report["ep"] != EP
            or guard != read_json(raw / "accuracy_before_warmup.json")
            or guard["passed"] is not True
            or guard["checks"] != EP * len(OUTPUTS)
            or guard["ranks"] != EP
            or [r["rank"] for r in ranks] != list(range(EP))
        ):
            return False
        stages = ("kernel", "event" if kind == "perf" else "timer")
        expected = dict.fromkeys(stages, config["backward_transport_flags"])
        for rank in ranks:
            native = rank["native"]
            if "fwd_defer_quiet" in lock:
                from protocol import expected_forward_flags

                forward = expected_forward_flags(lock)
                if native.get("forward_transport_flags") != forward or rank.get("forward_samples") != dict.fromkeys(
                    stages, forward
                ):
                    return False
            if (
                [native["forward_mask"], native["backward_mask"]] != expected_masks(lock["pipeline"])
                or native["backward_transport_flags"] != expected["kernel"]
                or rank["transport_samples"] != expected
                or set(rank["output_sha256"]) != set(OUTPUTS)
                or rank["plan_digest"] != guard["plan_digest"]
            ):
                return False
            if kind == "timer" and (
                rank["entry_exact"] is not True
                or rank["timer_exact"] is not True
                or rank["timer_output_sha256"] != rank["output_sha256"]
            ):
                return False
            for name in ("kernel_ms", "event_ms") if kind == "perf" else ("kernel_ms",):
                for scope in SCOPES:
                    values = rank[name][scope]
                    if len(values) != config["loops"] or not all(math.isfinite(v) and v > 0 for v in values):
                        return False
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def idle_tail(state, devices):
    return (
        state["ok"] == state["idle"] == DEVICES
        and not state["npu_pids"]
        and not state["fuser_pids"]
        and not state["npu_processes"]
        and set(state["reserved"]) <= devices
        and all(lines == [ANONYMOUS] for lines in state["reserved"].values())
        and "0" not in driver_namespaces(strict=True)
    )


def await_teardown(a, name, process, cid, state, deadline):
    # A bare namespace 0 never proves ownership. Only allow an already
    # finished run to drain, and never reset the deadline on partial cleanup.
    if not idle_tail(state, set(DEVICES)) or not complete_report(a):
        return False
    print("WAIT_FOR_DRIVER_TEARDOWN", flush=True)
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return True  # The caller checks the real exit status, including failures.
        devices = set(state["reserved"])
        control(min(0.2, max(0, deadline - time.monotonic())))
        state = snapshot()
        if not idle_tail(state, devices):
            return False
        current = container(name, a["token"])
        if current and current[0] != cid:
            return False
        if not state["reserved"]:
            return time.monotonic() < deadline
    return False


@contextlib.contextmanager
def claim(root, node):
    import fcntl

    directory = Path(root) / ".p50-claims"
    directory.mkdir(exist_ok=True)
    with (directory / (node + ".lock")).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another P50 controller has already claimed " + node)
        yield


class ControlReader:
    """One SSH stream per host. Never hide buffered pulses from select()."""

    def __init__(self):
        self.partial = b""

    def __call__(self, timeout):
        fd = sys.stdin.fileno()
        deadline = time.monotonic() + timeout
        while select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
            chunk = os.read(fd, 512)
            if not chunk:
                raise RuntimeError("Coordinator disconnected or cancelled")
            *lines, self.partial = (self.partial + chunk).split(b"\n")
            if len(self.partial) > 6:
                raise RuntimeError("Invalid control frame")
            if lines:
                # The first pulse may arrive in the same packet as GO. Later
                # bursts are a single proof of liveness, never banked credit.
                if lines[0] not in (b"go", b"pulse") or any(x != b"pulse" for x in lines[1:]):
                    raise RuntimeError("Coordinator disconnected or cancelled")
                return lines[0].decode("ascii")
            if time.monotonic() >= deadline:
                break
        return None


control = ControlReader()


def docker_args(a, name):
    run = a["run"]
    kind = a["kind"]
    payload = run + "/payload"
    phase = run + "/" + kind
    node = a["node"]
    # Explicit zeroes also disable the compiled defaults. Avoid all per-stage
    # overrides for the automatic FP32 policy, including its high UDMA bits.
    keys = (
        ()
        if a.get("automatic_transport")
        else (
            "bwd_qp4",
            "bwd_w1_mte",
            "fwd_frontload",
            "fwd_shared_early",
            "bwd_dp_overlap",
            "fwd_burst8",
            "bwd_tail_x",
            "fwd_route_split",
            "bwd_owner_prefetch",
            "fwd_gmm2_lag2",
            "bwd_dp_handoff",
            "fwd_save_batch",
            "fwd_peer_cut",
            "fwd_guest_prefix",
            "fwd_final_packed",
            "bwd_grad_first",
            "bwd_packed_partials",
            "bwd_dx_wide",
            "bwd_hp_pipe",
            "bwd_owner_balance",
            "fwd_meta_batch",
            "fwd_fix_carry",
            "fwd_fold_cutoff",
            "bwd_dy_pipe",
            "bwd_guest_pipe",
            "bwd_owner_sum",
            "bwd_dx_32",
            "fwd_defer_quiet",
            "bwd_owner_dp",
            "bwd_owner_fold",
        )
    )
    tuning = [
        item
        for key in keys
        for item in ("-e", "DEEPEP_MEGAMOE_FLEXBAL_" + key.upper() + "=" + str(int(a.get(key, False))))
    ]
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--label",
        "ep32.p50=" + a["token"],
        "--log-driver",
        "none",
        "--user",
        "{}:{}".format(os.getuid(), os.getgid()),
        "--group-add",
        "1000",
        "--group-add",
        str(a["group"]),
        "--tmpfs",
        "/tmp:rw,exec,size=16g",
        "-v",
        a["release"] + ":/job:ro",
        "-v",
        payload + ":/runbench:ro",
        "-v",
        phase + "/raw:/out",
        "-v",
        phase + "/job.json:/runbench-job.json:ro",
        "-v",
        payload + "/passwd-" + node + ":/etc/passwd:ro",
        "-v",
        payload + "/group-" + node + ":/etc/group:ro",
        "-v",
        "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
        "-e",
        "HOME=/tmp",
        "-e",
        "P50_NODE=" + node,
        "-e",
        "DEEPEP_MEGAMOE_FLEXBAL_PIPELINE=" + a["pipeline"],
        "-e",
        "DEEPEP_MEGAMOE_FLEXBAL_PLANNER=" + a["planner"],
        *tuning,
        "-e",
        "DEEPEP_MEGAMOE_FLEXBAL_DIAGNOSTIC=none",
        "--entrypoint",
        "/usr/bin/timeout",
    ]


def cpu_action(a, name):
    args = docker_args(a, name) + ["--network", "none", "--cap-drop", "ALL", "--cpus", "2"]
    command = a["task"]
    if command in ("verify", "render"):
        args += ["-v", a["run"] + ":/results", "-v", a["reference"] + ":/reference:ro"]
    limit = {"probe": 120, "verify": 300, "render": 1800}[command]
    try:
        subprocess.run(
            args + [a["image"], "-k", "5", str(limit), "bash", "/runbench/launch.sh", a["kind"], command],
            check=True,
            timeout=limit + 15,
        )
    finally:
        stop_own(name, a["token"])


def run_stage(a, name):
    node, token = a["node"], a["token"]
    nodes = a["nodes"]
    ranks = a["data_hosts"]
    args = docker_args(a, name)
    for peer in nodes:
        args += [
            "--add-host",
            "ep32-{}:{}".format(peer, ranks[peer]),
            "--add-host",
            "ep32-mapped-{}:::ffff:{}".format(peer, ranks[peer]),
        ]
    args += [
        "--privileged",
        "--network",
        "host",
        "--ipc",
        "host",
        "-v",
        "/dev:/dev",
        "-v",
        "/usr/local/dcmi:/usr/local/dcmi:ro",
        "-v",
        "/etc/hccn.conf:/etc/hccn.conf:ro",
        "-e",
        "RES_OPTIONS=timeout:1 attempts:1",
        "-e",
        "MASTER_ADDR=" + ranks[nodes[0]],
        "-e",
        "MASTER_PORT=" + str(a["port"]),
        "-e",
        "HCCL_IF_IP=" + ranks[node],
        "-e",
        "GLOO_SOCKET_IFNAME=" + a["interface"],
        "-e",
        "NODE_RANK=" + str(nodes.index(node)),
        a["image"],
        "-k",
        "8",
        "600",
        "bash",
        "/runbench/launch.sh",
        a["kind"],
        "run",
    ]

    def interrupted(*_):
        raise RuntimeError("Coordinator interrupted")

    def teardown_timeout(*_):
        raise RuntimeError("Driver teardown exceeded its deadline; yielding")

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    signal.signal(signal.SIGALRM, teardown_timeout)
    with claim(a["root"], node):
        preflight = snapshot()
        print("PRE_READY", json.dumps(preflight), flush=True)
        if not free(preflight):
            raise RuntimeError("Busy before rendezvous")
        print("READY", flush=True)
        if control(35) != "go":
            raise RuntimeError("Missed release")
        preflight = snapshot()
        print("PRE_START", json.dumps(preflight), flush=True)
        if not free(preflight):
            raise RuntimeError("Late conflict or missed release")
        process = None
        # Raw training logs stay on the same mount as the binary traces.
        output = Path(a["run"]) / "logs" / (a["kind"] + "-worker-" + node + ".log")
        if (Path(a["run"]) / a["kind"] / "raw" / "report.json").exists():
            raise RuntimeError("Refusing to run over an existing phase report")
        try:
            with output.open("xb") as log:
                process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            owned = {}
            full_owner = None
            teardown_used = False
            start = last = time.monotonic()
            previous = None
            pending_reservation = None
            while process.poll() is None:
                if control(2) == "pulse":
                    last = time.monotonic()
                now = time.monotonic()
                if now - last > 25 or now - start > 610:
                    raise RuntimeError(
                        f"Foreground/600-second run watchdog, pulse age={now - last:.3f}s, elapsed={now - start:.3f}s"
                    )
                state = snapshot()
                if state != previous:
                    print("ACTIVE_SNAPSHOT", json.dumps(state), flush=True)
                    previous = state
                if state["ok"] != DEVICES:
                    raise RuntimeError("Device health changed; yielding")
                pids = set(state["npu_pids"]) | set(state["fuser_pids"])
                if (pids or state["reserved"]) and process.poll() is None:
                    current = container(name, token)
                    if not current:
                        if process.poll() is not None:
                            break
                        raise RuntimeError("NPU activity before the owned container was identified; yielding")
                    live = verify_holders(pids, current[0], owned)
                    try:
                        verify_reservations(state, *current)
                    except UnverifiedReservation as error:
                        # One bounded recheck covers a split sample taken while the
                        # driver is creating its namespace. Never accept a bare
                        # ID 0 as ownership, and check all known PIDs every time.
                        if not error.pending:
                            if not pending_host_mapping(state, now - start) or full_owner:
                                raise
                            print("RECHECK_ROOT_NAMESPACE", flush=True)
                        if now - start >= 18:
                            now = time.monotonic()
                            deadline = min(now + 4, last + 25, start + 610)
                            if teardown_used or current[0] != full_owner or deadline <= now:
                                raise
                            # Bound blocking report and snapshot reads too.
                            signal.setitimer(signal.ITIMER_REAL, deadline - now)
                            try:
                                if not await_teardown(a, name, process, full_owner, state, deadline):
                                    raise
                                teardown_used = True
                            finally:
                                signal.setitimer(signal.ITIMER_REAL, 0)
                            continue
                        if pending_reservation is None:
                            pending_reservation = now
                        elif now - pending_reservation >= 4:
                            raise
                    else:
                        if all(live.intersection(state["npu_processes"].get(d, ())) for d in DEVICES):
                            full_owner = current[0]
                        pending_reservation = None
                else:
                    pending_reservation = None
            if process.wait() != 0:
                raise RuntimeError("Benchmark container failed: {}".format(process.returncode))
        finally:
            stop_own(name, token)
            if process and process.poll() is None:
                process.wait(timeout=15)
        print("CLEAN_EXIT", flush=True)


def release(a, name):
    stop_own(name, a["token"])
    deadline = time.monotonic() + 60
    while True:
        state = snapshot()
        absent = container(name, a["token"]) is None
        if free(state) or state["ok"] != DEVICES or time.monotonic() >= deadline:
            print(json.dumps(dict(snapshot=state, container_removed=absent, released=absent and free(state))))
            return
        # The driver can take tens of seconds to clear a dead container's reservation.
        time.sleep(2)


def main(a):
    os.umask(0o002)
    cohort = a["nodes"]
    if (
        not re.fullmatch(NODE_PATTERN, a["node"])
        or any(not re.fullmatch(NODE_PATTERN, node) for node in cohort)
        or (
            cohort
            and (
                len(set(cohort)) != 4
                or a["node"] not in cohort
                or len({node.rsplit("-", 1)[0] for node in cohort}) != 1
            )
        )
    ):
        raise RuntimeError("Node outside the eligible list")
    task = a["task"]
    if task == "status":
        print(json.dumps(dict(environment=environment(a), snapshot=snapshot())))
        return
    name = "ep32-p50-{}-{}-{}-{}".format(a["token"], a["kind"], a["node"], a.get("container_task", task))
    if task == "release":
        release(a, name)
        return
    environment(a)
    if task == "run":
        run_stage(a, name)
    elif task in ("probe", "verify", "render"):
        cpu_action(a, name)
    else:
        raise RuntimeError("Unknown host action")


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
