"""Run the locked EP32 P50 benchmark from Linux or Windows using system SSH."""

import argparse
import concurrent.futures
import contextlib
import csv
import datetime
import gzip
import hashlib
import html
import io
import ipaddress
import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

from protocol import (
    TRAIN_CAPACITY,
    TRAIN_POLICIES,
    CURRENT_TRAIN_POLICIES,
    CURRENT_REPLAY,
    current_auto_flags,
    CAPACITY,
    MODEL_SHAPES,
    NODE_PATTERN,
    PROTOCOL_FILES,
    RUN_PATTERN,
    EXTRA_BWD_FLAGS,
    FWD_FLAGS,
    P90_ROUTE_SHA256,
    commit_id,
    expected_transport_flags,
    identity,
    json_bytes,
    node_order,
    rack,
    require,
    validate_proof,
    workload,
    validate_reference,
    validate_sdk_proof,
)
from verify import PERFORMANCE_COLUMNS


HERE = Path(__file__).resolve().parent


class BusyError(RuntimeError):
    pass


def safe_remote_path(value):
    require(
        isinstance(value, str)
        and re.fullmatch(r"/[A-Za-z0-9_./-]+", value)
        and str(PurePosixPath(value)) == value
        and ".." not in PurePosixPath(value).parts,
        "Expected an absolute canonical Linux path",
    )
    return value


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    require(type(config.get("timer_detail", True)) is bool, "timer_detail must be boolean")
    safe_remote_path(config["root"])
    if "controller_commit" in config:
        require(commit_id(config["controller_commit"]), "Invalid controller revision")
    for field in ("perf_release", "timer_release"):
        safe_remote_path(config["candidate"][field])
    for field in ("commit", "tree"):
        require(commit_id(config["candidate"][field]), f"Invalid source {field}")
    require(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", config["account"]), "Invalid SSH user")
    require(isinstance(config["group"], int) and config["group"] > 0, "Invalid share GID")
    require(re.fullmatch(r"sha256:[a-f0-9]{64}", config["image"]), "Expected pinned Docker image ID")
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", config["interface"]), "Invalid data interface")
    require(
        len(config["nodes"]) >= 4 and all(re.fullmatch(NODE_PATTERN, node) for node in config["nodes"]),
        "Invalid eligible node set",
    )
    addresses = set()
    hosts = set()
    for node, value in config["nodes"].items():
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value["ssh_host"]), f"Invalid SSH address of {node}")
        addresses.add((rack(node), ipaddress.IPv4Address(value["data_host"])))
        hosts.add(value["ssh_host"])
    require(len(addresses) == len(hosts) == len(config["nodes"]), "Nodes must have distinct physical addresses")
    inputs = config["inputs"]
    safe_remote_path(inputs["directory"])
    require(
        (inputs["route"], inputs["meta"], inputs["frames"]) == (*workload(inputs)[:2], 1),
        "Frozen route or frame count differs",
    )
    return config


def parallel(keys, action):
    if not keys:
        return {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(keys)) as pool:
        jobs = {key: pool.submit(action, key) for key in keys}
        results = {}
        for key, job in jobs.items():
            try:
                results[key] = job.result()
            except Exception as error:
                results[key] = error
        return results


def render_command(*args):
    return " ".join(shlex.quote(str(arg)) for arg in args)


class SSH:
    def __init__(self, config, scratch):
        self.config = config
        self.options = [
            "ssh",
            "-T",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=8",
            "-o",
            "ServerAliveCountMax=2",
            "-o",
            "KexAlgorithms=curve25519-sha256",
        ]
        if os.name != "nt":
            self.options += ["-o", "ControlMaster=auto", "-o", "ControlPersist=90m", "-o", f"ControlPath={scratch}/%C"]

    def argv(self, node, command, batch=True):
        host = self.config["nodes"][node]["ssh_host"]
        options = ["-o", "BatchMode=yes"] if batch else []
        return self.options + options + [self.config["account"] + "@" + host, command]

    def run(self, node, command, *, data=None, timeout=45, check=True):
        result = subprocess.run(
            self.argv(node, command), input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout
        )
        if check and result.returncode:
            raise RuntimeError(f"{node}: exit {result.returncode}: {result.stderr.decode(errors='replace').strip()}")
        return result

    def close(self):
        if os.name == "nt":
            return

        # Only masters created in this controller's private temporary directory.
        # In particular do not touch existing user-managed control sockets.
        def close_one(node):
            address = self.config["nodes"][node]["ssh_host"]
            subprocess.run(
                self.options + ["-O", "exit", self.config["account"] + "@" + address],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
                check=False,
            )

        parallel(self.config["nodes"], close_one)

    def authenticate(self, nodes):
        checks = parallel(nodes, lambda node: self.run(node, "true", check=False, timeout=18))
        for node, result in checks.items():
            if isinstance(result, Exception):
                continue
            if (
                result.returncode
                and os.name != "nt"
                and sys.stdin.isatty()
                and any(text in result.stderr for text in (b"Permission denied", b"Host key verification failed"))
            ):
                print(f"{node}: system SSH needs interactive sign-in or host-key verification.", flush=True)
                subprocess.run(self.argv(node, "true", batch=False), check=False)


def idle(status):
    state = status["snapshot"]
    return (
        state["ok"] == list("01234567")
        and state["idle"] == list("01234567")
        and not state["npu_pids"]
        and not state["fuser_pids"]
        and not state["reserved"]
    )


def select_cohort(states, requested, probe_only=False):
    eligible = [
        node for node in node_order(states) if isinstance(states.get(node), dict) and (probe_only or idle(states[node]))
    ]
    if requested:
        if (
            all(node in eligible for node in requested)
            and len({(rack(node), states[node]["environment"]["mount"]) for node in requested}) == 1
        ):
            return requested
    else:
        for first in eligible:
            same_share = [
                node
                for node in eligible
                if rack(node) == rack(first)
                and states[node]["environment"]["mount"] == states[first]["environment"]["mount"]
            ]
            if len(same_share) >= 4:
                return same_share[:4]
    raise BusyError("No eligible four-node cohort with matching share and runtime is available.")


def artifact_bundle(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(data), 0o664
            archive.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


def proof_from_bytes(raw):
    try:
        return json.loads(raw)
    except ValueError:
        proofs = [json.loads(line) for line in raw.splitlines() if line.startswith(b'{"commit"')]
        (proof,) = proofs
        return proof


def content_index(summary):
    escape = html.escape
    source = summary.get("source", {})
    names = {
        "main_kernel": "主核",
        "event": "完整 Event",
        "forward": "前向",
        "backward": "反向",
        "complete": "同轮 F+B",
    }
    rows = []
    for scope, phases in (summary.get("performance") or {}).items():
        for phase, metrics in phases.items():
            rows.append(
                f"<tr><th scope=row>{names[scope]} · {names[phase]}</th>"
                f"<td>{metrics['p50_ms']:.4f}</td><td>{metrics['p95_ms']:.4f}</td>"
                f"<td>{metrics['mean_ms']:.4f}</td><td><b>{metrics['mfu_pct']:.2f}%</b></td>"
                f"<td>R{metrics['slowest_rank']} · {metrics['slowest_wins']}/30</td>"
                f"<td>{metrics['budget_ms']:.4f}</td></tr>"
            )
    links = [
        ("summary.json", "摘要"),
        ("accuracy.json", "精度"),
        ("performance.csv", "性能 CSV"),
        ("source_lock.json", "源码与输入锁"),
        ("release.json", "释放记录"),
        ("logs/", "日志"),
    ]
    if summary.get("performance"):
        links.extend((("perf/samples.csv", "每轮最慢卡"), ("perf/raw/report.json", "正式原始结果")))
    if summary.get("timer_rendered"):
        links = [
            ("timer/forward.html", "前向核内图"),
            ("timer/backward.html", "反向核内图"),
            ("timer/forward_full.html", "前向含等待"),
            ("timer/backward_full.html", "反向含等待"),
            ("timer/forward.json.gz", "前向 Perfetto · 单轨"),
            ("timer/backward.json.gz", "反向 Perfetto · 单轨"),
            ("timer/forward_full.json.gz", "前向 Perfetto · 完整记录"),
            ("timer/backward_full.json.gz", "反向 Perfetto · 完整记录"),
            ("timer/timer_audit.json", "逐核区间统计"),
            ("timer/activity.json", "各项实际触发"),
            ("timer/raw/report.json", "Timer 结果"),
        ] + links
    nav = "".join(f'<a href="{escape(path)}">{escape(label)}</a>' for path, label in links)
    table = (
        (
            "<table><thead><tr><th>计时范围</th><th>P50 ms</th><th>P95 ms</th><th>均值 ms</th>"
            "<th>MFU</th><th>最常拖尾</th><th>80% 预算 ms</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )
        if rows
        else "<p>本次运行没有可发布的 Timer OFF 正式成绩。</p>"
    )
    checks = []
    for kind, result in summary["accuracy"].items():
        worst = result.get("max_unsplit_dw_relative_l2")
        relative = f"{worst:.4%}" if worst is not None else "无副本"
        checks.append(
            f"<p><b>{escape(kind)}</b>　{result['checks']} 项同布局输出通过 · "
            f"{result['unsplit_dw_count']} 项归主梯度 · 最大相对 L2 {relative} · "
            f"峰值 {result['max_received']:,} 行 · {result['replicas']} 个副本</p>"
        )
    ref = summary.get("reference")
    if ref and not rows:
        nav = f'<a href="../{escape(ref)}/index.html">对应正式成绩</a>' + nav
    feature = " · ".join(
        f"{escape(name)} {'启用' if enabled else '关闭'}" for name, enabled in summary["features"].items()
    )
    label = "P90" if source.get("route_sha256") == P90_ROUTE_SHA256 else "P50corr"
    model = escape(source.get("model", "200b").upper())
    capture = "Detail ON" if source.get("timer_detail", True) else "Detail OFF，未采集的细粒度事件不能按零次解释"
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FlexBal EP32 · {label}</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f9;color:#16334b;font:15px/1.65 system-ui,sans-serif}}
main{{max-width:1060px;margin:auto;padding:40px 18px}}header,section{{padding:22px 26px;background:white;border-radius:14px;
border:1px solid #dce6ee;margin-bottom:16px;overflow:auto}}header{{background:#132f47;color:white}}
h1,h2,p{{margin:5px 0}}h2{{font-size:18px}}header b{{color:#7de1c0}}code{{font-size:12px;overflow-wrap:anywhere}}
table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{padding:10px;border-bottom:1px solid #e1e8ee;text-align:right}}th:first-child{{text-align:left}}
td b{{color:#00796a}}a{{color:#085691;text-decoration:none;background:#e2edf8;border-radius:8px;padding:6px 11px}}
a:hover{{background:#bedcf8}}nav{{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}}small{{color:#58748a}}
</style><main><header><b>FLEXBAL　/　{model} · EP32　/　{escape(summary["status"])}</b>
<h1>{label}　前反向训练</h1><p>{escape(" → ".join(source.get("nodes", [])))}　·　{escape(source.get("pipeline", ""))}　·　{escape(source.get("planner", ""))}</p>
<code>{escape(summary["run_id"])}　算子 {escape(source.get("commit", ""))}<br>
控制端 {escape(summary.get("controller_commit") or source.get("protocol", ""))}</code>
<p>{escape(summary.get("error", ""))}</p></header>
<nav>{nav}</nav><section><h2>正式性能</h2>{table}
<small>32 卡每轮先按同卡配对再取最大，统计 30 轮分位数。最常拖尾列显示成为最慢卡次数最多的 rank。MFU 按 864 TFLOP/s/卡及 P50 计算。</small></section>
<section><h2>精度与启动路径</h2>{"".join(checks) or "<p>尚无通过验收的设备阶段。</p>"}
<p>{feature}</p><small>开关来自实际发射参数。配套 Timer 为 {capture}。Timer 各卡独立归零，包含软件提交区间，不能当作正式成绩。</small></section></main></html>
""".encode()


class Benchmark:
    def __init__(self, config, args, temp):
        self.config, self.args = config, args
        self.ssh = SSH(config, temp)
        self.token = secrets.token_hex(8)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        case = "p90" if config["inputs"]["route_sha256"] == P90_ROUTE_SHA256 else "p50"
        require(
            case == "p50" or args.perf_only or args.status or (args.probe and args.probe_kind == "perf"),
            "P90 supports formal performance and perf probes only",
        )
        model_suffix = f"-{args.model}" if args.model else ""
        self.run_id = f"{stamp}-ep32-{case}{model_suffix}-{self.token}"
        self.root = config["root"]
        self.run = self.root + "/results/" + self.run_id
        self.host_digest = hashlib.sha256((HERE / "host.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.nodes, self.lead, self.reference, self.lock = [], None, None, None
        self.phase_data, self.release_results, self.verified = {}, {}, {}
        self.admission_environment = {}
        self.logs = temp / "logs"
        self.logs.mkdir()
        self.created, self.timer_rendered = False, False

    def host_argv(self, node, task, kind="perf", **extra):
        entry = self.config["nodes"][node]
        values = dict(
            node=node,
            task=task,
            nodes=self.nodes,
            root=self.root,
            image=self.config["image"],
            group=self.config["group"],
            interface=self.config["interface"],
            data_host=entry["data_host"],
            data_hosts={key: self.config["nodes"][key]["data_host"] for key in self.nodes},
            token=self.token,
            run=self.run,
            kind=kind,
            release=self.config["candidate"][kind + "_release"],
        )
        values.update(extra)
        if self.lock:
            values.update(
                pipeline=self.lock["pipeline"],
                planner=self.lock["planner"],
                automatic_transport=self.lock.get("automatic_transport", False),
                owner_all_peer_get=self.lock.get("owner_all_peer_get", False),
                bwd_qp4=self.lock["bwd_qp4"],
                bwd_w1_mte=self.lock["bwd_w1_mte"],
                **{key: self.lock.get(key, False) for key in (*EXTRA_BWD_FLAGS, *FWD_FLAGS)},
            )
        if task in ("verify", "render"):
            values["reference"] = (self.reference or self.run) + "/perf"
        # Keep the SSH command small, particularly over the Windows control
        # link. Read the exact checked helper on the shared mount. Once a run
        # exists every phase (including cleanup) uses its own frozen copy.
        script = (self.run + "/payload/" if self.created and task != "status" else self.root + "/p50/") + "host.py"
        check = f"printf '%s  %s\\n' {self.host_digest} {shlex.quote(script)} | sha256sum -c --quiet -"
        command = render_command("python3", "-B", script, json.dumps(values, separators=(",", ":")))
        return self.ssh.argv(node, f"{check} && exec {command}")

    def host_json(self, node, task, kind="perf", timeout=45, **extra):
        result = subprocess.run(
            self.host_argv(node, task, kind, **extra), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace").strip() or f"{task} exit {result.returncode}")
        return json.loads(result.stdout.splitlines()[-1])

    def read(self, relative, root=None):
        return self.ssh.run(self.lead, render_command("cat", (root or self.run) + "/" + relative)).stdout

    def write(self, relative, data):
        path = self.run + "/" + relative
        target = shlex.quote(path)
        digest = hashlib.sha256(data).hexdigest()
        payload = gzip.compress(data, compresslevel=3)
        # Only idempotent metadata writes are retried. Neither an SSH error
        # nor a retry can restart a device job or partially replace a result.
        for node in dict.fromkeys([self.lead, *self.nodes]):
            temporary = shlex.quote(path + "." + secrets.token_hex(8) + ".tmp")
            command = (
                f"set -eu; umask 0002; timeout 15 gzip -dc > {temporary}; "
                f"printf '%s  %s\\n' {digest} {temporary} | sha256sum -c --quiet -; "
                f"mv -f -- {temporary} {target}"
            )
            try:
                self.ssh.run(node, command, data=payload, timeout=25)
                self.lead = node
                return
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                last_error = error
        raise RuntimeError(f"Failed to publish {relative} on shared storage") from last_error

    def host_logs(self):
        for path in self.logs.iterdir():
            self.write("logs/" + path.name, path.read_bytes())

    def discover(self):
        all_nodes = list(self.args.nodes or self.config["nodes"])
        self.ssh.authenticate(all_nodes)
        states = parallel(all_nodes, lambda node: self.host_json(node, "status"))
        for node, state in states.items():
            status = "idle" if isinstance(state, dict) and idle(state) else "busy or unhealthy"
            print(f"{node}: {status if isinstance(state, dict) else state}", flush=True)
        if self.args.timer_only:
            self.reference = self.root + "/results/" + self.args.reference
            self.lead = next((node for node in node_order(states) if isinstance(states.get(node), dict)), None)
            if self.lead is None:
                raise BusyError("Cannot read the performance reference from any eligible host")
            prior_summary = json.loads(self.read("summary.json", self.reference))
            require(
                prior_summary.get("performance_verified") is True and prior_summary["release"]["perf"] is True,
                "Reference performance or release did not pass",
            )
            prior = json.loads(self.read("source_lock.json", self.reference))
            self.args.pipeline = self.args.pipeline or prior["pipeline"]
            self.args.planner = self.args.planner or prior["planner"]
            self.args.model = self.args.model or prior.get("model", "200b")
            if self.args.numeric_profile is None:
                self.args.numeric_profile = prior.get("numeric_profile", "legacy")
            if self.args.automatic_transport is None:
                self.args.automatic_transport = prior.get("automatic_transport", False)
            expected_transport_flags(prior)
            for key in ("bwd_qp4", "bwd_w1_mte", *EXTRA_BWD_FLAGS, *FWD_FLAGS):
                if getattr(self.args, key) is None:
                    setattr(self.args, key, prior.get(key, False))
            if self.args.nodes:
                require(self.args.nodes == prior["nodes"], "Explicit nodes differ from the reference rank order")
            requested = prior["nodes"]
        else:
            prior = None
            requested = self.args.nodes
        self.nodes = select_cohort(states, requested, self.args.probe or self.args.wait_for_idle > 0)
        if self.args.status:
            return
        self.admission_environment = {node: states[node]["environment"] for node in self.nodes}
        # The SSH host serving the shared directory need not be HCCL rank 0.
        # The data-plane order always comes from self.nodes.
        io_host = self.config.get("share_host")
        self.lead = io_host if io_host in self.nodes else self.nodes[0]
        files = {name: (HERE / name).read_bytes().replace(b"\r\n", b"\n") for name in PROTOCOL_FILES}
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        self.lock = dict(
            commit=self.config["candidate"]["commit"],
            tree=self.config["candidate"]["tree"],
            nodes=self.nodes,
            image=self.config["image"],
            pipeline=self.args.pipeline or "auto",
            planner=self.args.planner or "device",
            model=self.args.model or "200b",
            numeric_profile=self.args.numeric_profile,
            automatic_transport=self.args.automatic_transport,
            bwd_qp4=self.args.bwd_qp4,
            bwd_w1_mte=self.args.bwd_w1_mte,
            controller_commit=self.config.get("controller_commit"),
            **{key: getattr(self.args, key) for key in (*EXTRA_BWD_FLAGS, *FWD_FLAGS)},
            timer_detail=self.config.get("timer_detail", True),
            protocol=hashlib.sha256(json_bytes(hashes)).hexdigest(),
            files=hashes,
            route_sha256=self.config["inputs"]["route_sha256"],
            meta_sha256=self.config["inputs"]["meta_sha256"],
            frames=1,
            capacity=CAPACITY,
        )
        # A Timer-only capture inherits its performance run, including a deliberate
        # single-layer selection in an otherwise eligible flexbal_train wheel.
        train = self.args.train_policy or self.config.get("train_policy")
        if train is None and prior:
            train = prior.get("train_policy", "single")
        eligible = (
            self.config["candidate"].get("build_mode") in ("w8a8_train", "full", "flexbal_train")
            and self.lock["model"] == "200b"
            and self.lock["pipeline"] == "auto"
            and self.lock["planner"] == "device"
            and self.lock["route_sha256"] != P90_ROUTE_SHA256
        )
        if train is None and eligible and self.args.automatic_transport and not self.args.transport_override:
            train = CURRENT_REPLAY
        if train and train != "single":
            require(
                train in TRAIN_POLICIES and eligible and not self.args.transport_override,
                "Train replay requires w8a8_train/full/flexbal_train, 200B P50, device planner and automatic transport",
            )
            current = train in CURRENT_TRAIN_POLICIES
            profile = "fp32" if current else "legacy"
            require(self.args.explicit_profile in (None, profile), "Numeric profile conflicts with train policy")
            require(
                current or self.args.perf_only or (self.args.probe and self.args.probe_kind == "perf"),
                "Historical train policies require --perf-only or --probe --probe-kind perf",
            )
            self.lock.update(
                train_policy=train, capacity=TRAIN_CAPACITY, numeric_profile=profile, automatic_transport=True
            )
            # Record the wheel's expected bits without injecting diagnostic overrides.
            forward, backward = TRAIN_POLICIES[train]
            for bit, key in enumerate(FWD_FLAGS, start=1):
                self.lock[key] = bool(forward & (1 << bit))
            for bit, key in enumerate(("bwd_qp4", "bwd_w1_mte", *EXTRA_BWD_FLAGS)):
                self.lock[key] = bool(backward & (1 << bit))
        if self.lock["numeric_profile"] == "fp32":
            self.lock["kernel_gap_ms"] = 2
            if self.lock["automatic_transport"] and self.lock.get("train_policy", CURRENT_REPLAY) == CURRENT_REPLAY:
                # Keep the version in the lock, never forward it as an environment override.
                enabled = self.config["candidate"].get("owner_all_peer_get", True)
                require(type(enabled) is bool, "candidate.owner_all_peer_get must be boolean")
                if prior is not None:
                    enabled = prior.get("owner_all_peer_get", False)
                if enabled:
                    self.lock["owner_all_peer_get"] = True
        if prior:
            validate_reference(self.lock, prior)
        require(
            self.lock["model"] != "1t" or self.lock["planner"] == "device",
            "The 1T workload requires the device placement policy",
        )
        self.prepare(files, states)

    def prepare(self, files, states):
        print(f"{self.run_id} · {' '.join(self.nodes)} · {self.lock['commit']}", flush=True)
        config = self.config
        # Freeze the small protocol files from the same bytes used for the source
        # lock. The shared deployment may differ from this control checkout.
        # Routes, wheels and results stay on the shared mount.
        files = {**files, "source_lock.json": json_bytes(self.lock)}
        for node in self.nodes:
            user, group = config["account"], config["group"]
            user_id = states[node]["environment"]["uid"]
            group_id = states[node]["environment"]["gid"]
            require(user_id != 0, f"{node}: benchmark requires a non-root SSH account")
            files[f"group-{node}"] = (
                f"root:x:0:\nHwHiAiUser:x:1000:{user}\n{user}:x:{group_id}:\nshare:x:{group}:{user}\n"
            ).encode()
            files[f"passwd-{node}"] = (
                f"root:x:0:0:root:/root:/bin/bash\n{user}:x:{user_id}:{group_id}:runner:/tmp:/bin/bash\n"
            ).encode()
        path = shlex.quote(self.run)
        results = shlex.quote(self.root + "/results")
        self.ssh.run(self.lead, f"set -eu; umask 0002; mkdir -p {results}; mkdir -- {path}")
        self.created = True
        self.ssh.run(
            self.lead,
            f"set -eu; umask 0002; cd {path}; "
            f"mkdir -p payload/routes payload/meta perf/raw timer/raw logs; cd payload; "
            "timeout 30 tar -xzf -",
            data=artifact_bundle(files),
        )
        self.write(
            "logs/admission.json",
            json_bytes(
                {node: states[node] if isinstance(states[node], dict) else str(states[node]) for node in states}
            ),
        )
        directory = config["inputs"]["directory"]
        route, meta, _ = workload(self.lock)
        checks = f"{self.lock['route_sha256']}  {route}\n{self.lock['meta_sha256']}  {meta}\n".encode()
        self.ssh.run(
            self.lead,
            f"set -eu; umask 0002; cd {path}/payload; "
            f"cp -- {shlex.quote(directory + '/' + route)} {shlex.quote(route)}; "
            f"cp -- {shlex.quote(directory + '/' + meta)} {shlex.quote(meta)}; sha256sum -c --quiet -",
            data=checks,
        )
        self.publish("running")

    def cache(self, kind):
        release = shlex.quote(self.config["candidate"][kind + "_release"])
        command = (
            f"set -eu; test -d {release} || exit 44; cd {release}; test -f ready || exit 44; "
            f"test -s wheels/{kind}/SHA256SUMS; test -d source-{kind}; "
            f"cat wheels/{kind}/native-proof.json"
        )
        result = self.ssh.run(self.lead, command, check=False)
        if result.returncode == 44:
            require(
                not self.config.get("prebuilt_only", False),
                f"{kind} wheel is not ready. Finish the explicit CPU build before probing or running.",
            )
            print(f"{kind}: cold wheel cache, running CPU build", flush=True)
            template = self.root + "/p50/build_release.py"
            config = self.root + "/p50.local.json"
            path = self.logs / f"build-{kind}.log"
            with path.open("wb") as log:
                child = subprocess.Popen(
                    self.ssh.argv(self.lead, render_command("python3", "-B", template, kind, config)),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                try:
                    child.wait(timeout=4500)
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait(timeout=10)
            require(child.returncode == 0, f"{kind} CPU build failed, see logs/{path.name}")
            result = self.ssh.run(self.lead, command)
        elif result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace").strip() or f"{kind} release read failed")
        proof = proof_from_bytes(result.stdout)
        validate_proof(proof, self.lock)
        validate_sdk_proof(proof, self.config.get("build", {}).get("shmem"))
        if "build_mode" in self.config["candidate"]:
            require(
                proof["build"]["megamoe"]["build_mode"] == self.config["candidate"]["build_mode"],
                f"{kind} wheel mode differs from candidate.build_mode, check the release directory",
            )
        data = dict(
            kind=kind,
            proof_sha256=hashlib.sha256(result.stdout).hexdigest(),
            wheel_sha256=proof["wheel_sha256"],
            native_payload=proof["native_payload"],
            release=self.config["candidate"][kind + "_release"],
        )
        self.phase_data[kind] = data
        self.write(f"{kind}/job.json", json_bytes(data))

    def cpu_action(self, kind, task, node):
        path = self.logs / f"{kind}-{task}-{node}.log"
        with path.open("wb") as log:
            child = subprocess.run(
                self.host_argv(node, task, kind),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1840 if task == "render" else 340,
            )
        text = path.read_text(errors="replace")
        require(
            child.returncode == 0 and (task != "probe" or "NATIVE_LOAD_OK" in text),
            f"{kind} {task} failed on {node}, see logs/{path.name}",
        )

    def probe(self, kind):
        results = parallel(self.nodes, lambda node: self.cpu_action(kind, "probe", node))
        failed = [str(result) for result in results.values() if isinstance(result, Exception)]
        require(not failed, "; ".join(failed))
        window = None
        for node in self.nodes:
            marker = json.loads(self.read(f"{kind}/raw/probe-{node}.json"))
            require(
                marker["source"] == identity(self.lock)
                and marker["wheel_sha256"] == self.phase_data[kind]["wheel_sha256"],
                f"Missing or inconsistent shared probe marker for {node}",
            )
            layout = marker["window"]
            require(
                type(layout["symmetric_window_bytes"]) is int
                and layout["symmetric_window_bytes"] > 0
                and (window is None or window == layout),
                f"Invalid or inconsistent window layout on {node}",
            )
            window = layout
        print(
            f"{kind}: no-device probe passed on all four nodes, "
            f"symmetric window {window['symmetric_window_bytes'] / (1 << 20):.0f} MiB per rank",
            flush=True,
        )

    def wait_for_idle(self):
        deadline = time.monotonic() + self.args.wait_for_idle
        print("Waiting for the probed cohort to become idle", flush=True)
        while time.monotonic() < deadline:
            states = parallel(self.nodes, lambda node: self.host_json(node, "status"))
            if time.monotonic() >= deadline:
                break
            if all(
                isinstance(states[node], dict)
                and idle(states[node])
                and states[node]["environment"] == self.admission_environment[node]
                for node in self.nodes
            ):
                return
            time.sleep(max(0, min(6, deadline - time.monotonic())))
        raise BusyError("The probed cohort did not become idle before the wait limit")

    def supervise(self, kind):
        attempts = {}
        port = 22000 + secrets.randbelow(10000)
        error = None

        def send(process, word):
            process.stdin.write((word + "\n").encode())
            process.stdin.flush()

        try:
            with contextlib.ExitStack() as stack:
                paths = {node: self.logs / f"{kind}-run-{node}.log" for node in self.nodes}
                for node in self.nodes:
                    log = stack.enter_context(paths[node].open("wb"))
                    process = subprocess.Popen(
                        self.host_argv(node, "run", kind, port=port),
                        stdin=subprocess.PIPE,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    stack.callback(process.stdin.close)
                    attempts[node] = process
                deadline = time.monotonic() + 60
                while not all(b"READY" in path.read_bytes().splitlines() for path in paths.values()):
                    if any(process.poll() is not None for process in attempts.values()) or time.monotonic() > deadline:
                        raise BusyError(f"{kind}: four-way readiness failed; see host logs")
                    time.sleep(0.3)
                for process in attempts.values():
                    send(process, "go")
                start = last = time.monotonic()
                while True:
                    failed = [node for node, process in attempts.items() if process.poll() not in (None, 0)]
                    require(not failed, f"{kind}: run failed or yielded on {', '.join(failed)}")
                    live = [process for process in attempts.values() if process.poll() is None]
                    if not live:
                        break
                    now = time.monotonic()
                    require(now - start < 630, f"{kind}: 600-second run deadline exceeded")
                    if now - last >= 30:
                        print(f"{kind}: {round(now - start)}s; {len(live)} active hosts", flush=True)
                        last = now
                    for process in live:
                        try:
                            send(process, "pulse")
                        except BrokenPipeError:
                            require(process.wait(timeout=8) == 0, f"{kind}: host connection closed early")
                    time.sleep(3)
        except (Exception, KeyboardInterrupt) as failure:
            error = failure
        finally:

            def released(node):
                process = attempts.get(node)
                if process is not None:
                    try:
                        process.wait(timeout=22)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        process.wait(timeout=10)
                evidence = self.host_json(node, "release", kind, timeout=115, container_task="run")
                evidence["job_exit"] = process.returncode if process is not None else None
                return evidence

            states = parallel(self.nodes, released)
            self.release_results[kind] = {
                node: result if isinstance(result, dict) else dict(released=False, error=str(result))
                for node, result in states.items()
            }
            self.write("release.json", json_bytes(self.release_results))
        if error is not None:
            raise error
        require(self.all_released(kind), f"{kind}: independent all-device release check failed")

    def all_released(self, kind):
        evidence = self.release_results.get(kind, {})
        return len(evidence) == 4 and all(
            node["released"] is True and node["job_exit"] == 0 for node in evidence.values()
        )

    def publish(self, state, error=None):
        summary = dict(
            run_id=self.run_id,
            status=state,
            source=identity(self.lock),
            root=self.run,
            reference=self.args.reference,
            release={kind: self.all_released(kind) for kind in self.release_results},
            performance_verified="perf" in self.verified and self.all_released("perf"),
            timer=self.verified.get("timer"),
            timer_rendered=self.timer_rendered,
            performance=self.verified.get("perf", {}).get("performance"),
            measurement=dict(
                warmups=5,
                samples=30,
                timer_warmups=0,
                timer_samples=1,
                paired="max over ranks after pairing each rank's forward and backward",
                event="complete layer forward and backward NPU Events",
                main_kernel="independent native device-entry barrier profiler; barrier excluded",
            ),
        )
        summary["accuracy"] = {kind: result["accuracy"] for kind, result in self.verified.items()}
        summary["controller_commit"] = self.lock.get("controller_commit")
        summary["features"] = {}
        if self.timer_rendered:
            summary["observed_timer_events"] = json.loads(self.read("timer/activity.json"))
        for entry in self.verified.values():
            native = entry.get("native")
            if native:
                for key, labels in (
                    ("forward_mask", ["F1", "F2", "F3/F4", "F5", "F6"]),
                    ("forward_transport_flags", ["FWD_DIRECT_GET", *(k.upper() for k in FWD_FLAGS)]),
                    ("backward_mask", ["B1", "B2", "B3", "B4"]),
                    ("backward_transport_flags", ["BWD_QP4", "BWD_W1_MTE", *(key.upper() for key in EXTRA_BWD_FLAGS)]),
                ):
                    for index, label in enumerate(labels):
                        summary["features"][label] = bool(native[key] & (1 << index))
                for bit, label in ((17, "BWD_MIXED_W1_PULL"), (18, "BWD_OWNER_DW_GET"), (21, "BWD_REUSE_OWNER_LIST")):
                    summary["features"][label] = bool(native["backward_transport_flags"] & (1 << bit))
        if error:
            summary["error"] = str(error)
        table = io.StringIO(newline="")
        writer = csv.DictWriter(table, fieldnames=PERFORMANCE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for scope, phases in (summary["performance"] or {}).items():
            for phase, metrics in phases.items():
                writer.writerow(dict(scope=scope, phase=phase, **metrics))
        self.write("accuracy.json", json_bytes({kind: result["accuracy"] for kind, result in self.verified.items()}))
        self.write("performance.csv", table.getvalue().encode())
        self.write("source_lock.json", json_bytes(dict(self.lock, phases=self.phase_data)))
        self.write("release.json", json_bytes(self.release_results))
        self.write("index.html", content_index(summary))
        self.write("summary.json", json_bytes(summary))

    def execute(self):
        try:
            self.discover()
            if self.args.status:
                return
            kinds = ["timer"] if self.args.timer_only else ["perf"] if self.args.perf_only else ["perf", "timer"]
            if self.args.probe_kind:
                kinds = [self.args.probe_kind]
            for kind in kinds:
                self.cache(kind)
                self.probe(kind)
            if not self.args.probe:
                for kind in kinds:
                    if self.args.wait_for_idle:
                        self.wait_for_idle()
                    self.supervise(kind)
                    self.cpu_action(kind, "verify", self.lead)
                    self.verified[kind] = json.loads(self.read(f"{kind}/verified.json"))
                    if kind == "timer":
                        self.cpu_action(kind, "render", self.lead)
                        self.timer_rendered = True
                    self.publish("running")
        except (Exception, KeyboardInterrupt) as error:
            if self.created:
                try:
                    self.host_logs()
                    self.publish("blocked" if isinstance(error, BusyError) else "failed", error)
                except Exception as publish_error:
                    print(f"Unable to finish {self.run}: {publish_error}", file=sys.stderr)
            raise
        self.host_logs()
        self.publish("probe passed" if self.args.probe else "passed")
        if "perf" in self.verified and "performance" in self.verified["perf"]:
            print("Measurement         Phase      P50 ms   P95 ms     MFU    Most frequent straggler")
            for scope, phases in self.verified["perf"]["performance"].items():
                for phase, v in phases.items():
                    print(
                        f"{scope:18} {phase:9} {v['p50_ms']:8.4f} {v['p95_ms']:8.4f} "
                        f"{v['mfu_pct']:6.2f}%    R{v['slowest_rank']} ({v['slowest_wins']}/30)"
                    )
        print(f"{self.run}/index.html", flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", help="Four distinct node names in rank order, e.g. lab1-1,lab1-2,lab1-5,lab1-6")
    parser.add_argument(
        "--wait-for-idle",
        type=int,
        default=0,
        metavar="SECONDS",
        help="Probe the specified cohort on CPU before waiting in the foreground for it to become idle",
    )
    parser.add_argument(
        "--model", choices=MODEL_SHAPES, help="Width preset. Timer inherits it from the performance run."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="Validate both wheels and frozen inputs without devices")
    mode.add_argument("--status", action="store_true", help="Check idle cohort without staging or building")
    parser.add_argument("--probe-kind", choices=("perf", "timer"), help="Probe just one prepared release")
    mode.add_argument("--perf-only", action="store_true", help="Run the formal Timer OFF benchmark only")
    mode.add_argument("--timer-only", action="store_true", help="Capture Timer against an accepted performance run")
    parser.add_argument("--reference", metavar="RUN_ID", help="Pass an accepted run ID with --timer-only")
    parser.add_argument(
        "--train-policy",
        choices=(*TRAIN_POLICIES, "single"),
        help="Automatic Slot-0 P50 replay for flexbal_train, or single for preregistered weights",
    )
    parser.add_argument(
        "--numeric-profile",
        choices=("fp32", "legacy"),
        help="Default FP32 routing/dW, BF16 saves, clamp 10. Legacy replays BF16 routing/dW and clamp 0.",
    )
    parser.add_argument(
        "--production-policy",
        action="store_true",
        help="Use the locked FlexBal training configuration for baseline and release",
    )
    parser.add_argument("--pipeline", choices=("auto", "legacy", "optimized"))
    parser.add_argument("--planner", choices=("device", "owner_cost"))
    for name, help_text in (
        ("bwd-qp4", "Rotate backward token QPs"),
        ("bwd-w1-mte", "Use MTE for replica W1"),
        ("bwd-owner-dp", "Let owner AIV0 service ready dP pages"),
        ("bwd-owner-fold", "Enable paired owner unpermute"),
        ("fwd-save-batch", "Quantize canonical GateUp saves before per-run scatter"),
        ("fwd-peer-cut", "Reuse skewed peer slice boundaries"),
        ("fwd-guest-prefix", "Reuse verified replica weight stripe prefixes"),
        ("fwd-final-packed", "Fold contiguous token ranges after the global sync"),
        ("fwd-gmm2-lag2", "Issue GMM2 after two GMM1 waves"),
        ("fwd-route-split", "Share route initialization between the two AIV lanes"),
        ("fwd-burst8", "Batch up to eight same-peer forward writes"),
        ("fwd-shared-early", "Overlap routed folding with shared Down"),
        ("bwd-dp-overlap", "Overlap the final dP batches"),
        ("bwd-tail-x", "Shift late X quantization to AIV1"),
        ("bwd-owner-prefetch", "Prefetch single-remote packed gradients during owner drain"),
        ("bwd-dp-handoff", "Return ready dP pages while waiting for the last gradients"),
        ("bwd-grad-first", "Prioritize final gradients on light owners"),
        ("bwd-packed-partials", "Store replica BF16 partial gradients in FIX tile order"),
        ("bwd-dx-wide", "Use an eight-peer window for eight-row dX returns"),
        ("bwd-hp-pipe", "Pipeline full Hp quantization tiles"),
        ("bwd-owner-balance", "Distribute owner tile remainders and interleave dP"),
        ("fwd-meta-batch", "Batch direct dispatch metadata transfers"),
        ("fwd-fix-carry", "Overlap FIX retirement with adjacent home block setup"),
        ("fwd-fold-cutoff", "Stop pre-barrier fold after the sender finishes"),
        ("bwd-dy-pipe", "Rotate dY production and overlap quantization transfers"),
        ("bwd-guest-pipe", "Rotate gradient tails and pipeline large guest returns"),
        ("bwd-owner-sum", "Prefetch single-replica BF16 owner reductions"),
        ("fwd-frontload", "Dispatch the first three GMM1 tiles before the second half"),
        ("bwd-dx-32", "Coalesce backward returns into 32-row groups"),
        ("fwd-defer-quiet", "Dispatch one more GET turn before draining Combine"),
    ):
        switch = parser.add_mutually_exclusive_group()
        switch.add_argument("--" + name, action="store_true", default=None, help=help_text)
        switch.add_argument("--no-" + name, dest=name.replace("-", "_"), action="store_false", default=None)
    args = parser.parse_args(argv)
    args.explicit_profile = args.numeric_profile
    if not args.timer_only or args.production_policy:
        args.numeric_profile = args.numeric_profile or "fp32"
    overrides = any(getattr(args, key) is not None for key in ("bwd_qp4", "bwd_w1_mte", *EXTRA_BWD_FLAGS, *FWD_FLAGS))
    args.transport_override = overrides
    args.automatic_transport = None if args.timer_only and not overrides else False
    if args.production_policy:
        if args.pipeline not in (None, "auto") or args.planner not in (None, "device"):
            parser.error("Production requires the automatic pipeline and device planner")
    if args.production_policy or (
        not args.timer_only and not overrides and args.numeric_profile == "fp32" and args.pipeline in (None, "auto")
    ):
        args.automatic_transport = args.numeric_profile == "fp32"
        fwd, bwd = current_auto_flags(args.model or "200b") if args.automatic_transport else (16119, 111407)
        for keys, flags, start in (
            (FWD_FLAGS, fwd, 1),
            (("bwd_qp4", "bwd_w1_mte", *EXTRA_BWD_FLAGS), bwd, 0),
        ):
            for bit, key in enumerate(keys, start=start):
                enabled = bool(flags & (1 << bit))
                if getattr(args, key) not in (None, enabled):
                    parser.error(f"Production policy fixes {key} at {enabled}")
                setattr(args, key, enabled)
    if args.bwd_dx_32 and args.bwd_dx_wide:
        parser.error("Wide dX window and 32-row dX groups are mutually exclusive")
    if args.fwd_shared_early and not (args.fwd_final_packed or args.timer_only):
        parser.error("Early shared folding requires --fwd-final-packed")
    if args.fwd_final_packed and args.fwd_fold_cutoff:
        parser.error("Final packed folding and early fold cutoff are mutually exclusive")
    if args.bwd_owner_prefetch and not (args.timer_only or (args.bwd_owner_sum and args.bwd_packed_partials)):
        parser.error("Owner prefetch requires --bwd-owner-sum and --bwd-packed-partials")
    if args.bwd_dp_handoff and not (args.bwd_owner_dp or args.timer_only):
        parser.error("Early dP handoff requires --bwd-owner-dp")
    if args.bwd_grad_first and not (args.bwd_owner_dp or args.timer_only):
        parser.error("Late gradient prioritization requires --bwd-owner-dp")
    if args.bwd_owner_balance and not (args.bwd_owner_dp or args.timer_only):
        parser.error("Owner balance requires --bwd-owner-dp")
    if args.probe_kind and not args.probe:
        parser.error("--probe-kind requires --probe")
    if not args.timer_only:
        args.bwd_qp4, args.bwd_w1_mte = bool(args.bwd_qp4), bool(args.bwd_w1_mte)
        if args.fwd_defer_quiet is None:
            args.fwd_defer_quiet = args.pipeline != "legacy"
        for key in (*EXTRA_BWD_FLAGS, *FWD_FLAGS):
            setattr(args, key, bool(getattr(args, key)))
    if args.pipeline == "legacy" and any(getattr(args, k) for k in FWD_FLAGS):
        parser.error("Legacy does not support packed forward options")
    if args.pipeline == "legacy" and (
        args.bwd_qp4 or args.bwd_w1_mte or any(getattr(args, k) for k in EXTRA_BWD_FLAGS)
    ):
        parser.error("Backward transport options require auto or optimized")
    if args.timer_only != bool(args.reference) or (args.reference and not re.fullmatch(RUN_PATTERN, args.reference)):
        parser.error("--timer-only requires --reference with a run ID")
    if args.nodes:
        args.nodes = args.nodes.split(",")
        if (
            len(set(args.nodes)) != 4
            or len(args.nodes) != 4
            or not all(re.fullmatch(NODE_PATTERN, node) for node in args.nodes)
            or len({rack(node) for node in args.nodes}) != 1
        ):
            parser.error("--nodes requires four distinct eligible nodes from one rack in rank order")
    if args.wait_for_idle < 0 or args.wait_for_idle > 900:
        parser.error("--wait-for-idle must be in 0..900 seconds")
    if args.wait_for_idle and (not args.nodes or args.probe or args.status):
        parser.error("--wait-for-idle requires explicit --nodes and a device run")
    return args


def main(argv=None):
    args = arguments(argv)

    def interrupt(*_):
        raise KeyboardInterrupt("Benchmark interrupted")

    signal.signal(signal.SIGTERM, interrupt)
    config = Path(os.environ.get("P50_CONFIG", HERE.parent / "p50.local.json"))
    try:
        lab = load_config(config)
        require(not args.nodes or set(args.nodes) <= set(lab["nodes"]), "Explicit node not authorized in lab config")
        with tempfile.TemporaryDirectory(prefix="p50-") as directory:
            benchmark = Benchmark(lab, args, Path(directory))
            try:
                benchmark.execute()
            finally:
                benchmark.ssh.close()
    except BusyError as error:
        print(str(error), file=sys.stderr)
        return 75
    except (Exception, KeyboardInterrupt) as error:
        print(f"P50: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
