"""Frozen workload, source-lock, and report contracts for the P50 replay."""

import hashlib
import json
import re
from pathlib import Path


NODE_ORDER = tuple(f"lab1-{node}" for node in (1, 2, 5, 6, 3, 7, 8))
NODE_PATTERN = r"lab(?:1|2|3|9|11|12)-[1235678]"
ROUTE = "routes/dev_p50_corr.npy"
META = "meta/dev_p50_corr.npz"
ROUTE_SHA256 = "6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8"
META_SHA256 = "3079c4839b2e2f0920fa2e37e956c26e66006226c1e59079d35bd5e5ec66fd7f"
P90_ROUTE_SHA256 = "a5094967e6ff29e4471c0ee4222ecb324318b4f91cc52a2ed8a6b0547bd1ed81"
P90_META_SHA256 = "a30081e2d77c782aca4bfe3bee7f33cd71e41baed054d817d2512dd2903c2712"
# Bit 0 is the direct GET capability, followed by these switches in native bit order.
FWD_FLAGS = (
    "fwd_defer_quiet",
    "fwd_frontload",
    "fwd_fold_cutoff",
    "fwd_fix_carry",
    "fwd_meta_batch",
    "fwd_final_packed",
    "fwd_guest_prefix",
    "fwd_peer_cut",
    "fwd_save_batch",
    "fwd_gmm2_lag2",
    "fwd_route_split",
    "fwd_burst8",
    "fwd_shared_early",
)
EXTRA_BWD_FLAGS = (
    "bwd_owner_dp",
    "bwd_owner_fold",
    "bwd_dx_32",
    "bwd_owner_sum",
    "bwd_guest_pipe",
    "bwd_dy_pipe",
    "bwd_owner_balance",
    "bwd_hp_pipe",
    "bwd_dx_wide",
    "bwd_packed_partials",
    "bwd_grad_first",
    "bwd_dp_handoff",
    "bwd_owner_prefetch",
    "bwd_tail_x",
    "bwd_dp_overlap",
)


def workload(lock):
    pair = lock["route_sha256"], lock["meta_sha256"]
    if pair == (P90_ROUTE_SHA256, P90_META_SHA256):
        return "routes/dev_p90.npy", "meta/dev_p90.npz", 77889
    require(pair == (ROUTE_SHA256, META_SHA256), "Unknown or mixed frozen workload")
    return ROUTE, META, 57075


EP = 32
EXPERTS = 256
CAPACITY = 78080
TRAIN_CAPACITY = 37888
CURRENT_BASELINE = "fp32_bf16_baseline"
CURRENT_REPLAY = "fp32_bf16_replay"
OWNER_ALL_PEER_GET = 1 << 19
CURRENT_TRAIN_POLICIES = {
    CURRENT_BASELINE: (14839, 2494980),
    CURRENT_REPLAY: (15607, 2208527 | OWNER_ALL_PEER_GET),
}
TRAIN_POLICIES = {
    # Original Slot-0 experiments used rounded BF16 routing and saved MXFP8.
    "fp32_baseline": (14839, 2494980),
    "fp32_replay": (16119, 2208527),
    **CURRENT_TRAIN_POLICIES,
}
DW_RTOL = 0.02
PEAK_TFLOPS = 864
MODEL_SHAPES = {"200b": (3584, 1792), "1t": (7168, 2560)}
SEED = 20260825
OUTPUTS = ("y", "counts", "dx", "dtopk_weights", "dw1", "dw2", "shared_dw1", "shared_dw2")
SCOPES = ("forward", "backward", "complete")
KERNELS = {"forward": "mega_moe_w8a8_training_forward", "backward": "mega_moe_w8a8_backward"}
RUN_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}"
PROTOCOL_FILES = (
    "host.py",
    "controller.py",
    "p50.sh",
    "launch.sh",
    "protocol.py",
    "worker.py",
    "quality.py",
    "verify.py",
    "owner_cost.py",
    "placement.py",
    "render.py",
    "viewer.tpl",
    "build_release.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def model_shape(model):
    require(isinstance(model, str) and model in MODEL_SHAPES, "Expected model 200b or 1t")
    return MODEL_SHAPES[model]


def ideal_forward_ms(config):
    # Three 2-FLOP matmuls per active expert, including the always-active shared expert.
    return 6 * config["seq"] * config["hidden"] * config["ffn"] * (config["topk"] + 1) / (PEAK_TFLOPS * 10**9)


def rack(node):
    return node.rsplit("-", 1)[0]


def node_order(nodes):
    alternatives = sorted(set(nodes) - set(NODE_ORDER), key=lambda name: (int(rack(name)[3:]), int(name[-1])))
    return (*NODE_ORDER, *alternatives)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def commit_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{40}", value) is not None


def sha_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


SHMEM_FILES = (
    "deepep-sdk.json",
    "lib/libshmem.so",
    "lib/libshmem_utils.so",
    "lib/aclshmem_bootstrap_config_store.so",
    "lib/aclshmem_bootstrap_uid.so",
)


def sdk_hashes(sdk):
    hashes = sdk.get("sha256") if isinstance(sdk, dict) else None
    require(
        isinstance(hashes, dict)
        and set(hashes) == set(SHMEM_FILES)
        and all(sha_id(value) for value in hashes.values()),
        "Incomplete SHMEM dependency lock",
    )
    return hashes


def validate_sdk_proof(proof, sdk):
    # A source commit alone does not identify a binary SDK. Check cached
    # releases even if the build host and the controller are different.
    if sdk is not None:
        hashes = sdk_hashes(sdk)
        runtime = {Path(name).name: hashes[name] for name in SHMEM_FILES if name.startswith("lib/")}
        require(
            proof.get("sdk_manifest_sha256") == hashes["deepep-sdk.json"]
            and proof["build"].get("shmem_runtime") == runtime,
            "Wheel differs from the pinned SHMEM SDK",
        )


def expected_masks(pipeline):
    return [0, 0] if pipeline == "legacy" else [31, 15]


def current_auto_flags(model):
    # DefaultBackwardFlags enables all-peer owner GET for both packed FP32
    # shapes, including 1T where split dX prevents the 200B replay schedule.
    return CURRENT_TRAIN_POLICIES[CURRENT_REPLAY] if model == "200b" else (7415, 2560516 | OWNER_ALL_PEER_GET)


def fp32_profile(lock):
    # Unversioned source locks are frozen BF16/MXFP8 runs.
    policy = lock.get("train_policy")
    profile = lock.get("numeric_profile", "fp32" if policy in CURRENT_TRAIN_POLICIES else "legacy")
    if policy:
        require(
            policy in TRAIN_POLICIES and (profile == "fp32") == (policy in CURRENT_TRAIN_POLICIES),
            "Numeric profile conflicts with train policy",
        )
    require(profile in ("legacy", "fp32"), "Unknown numeric profile")
    return profile == "fp32"


def expected_forward_flags(lock):
    if lock.get("train_policy"):
        return TRAIN_POLICIES[lock["train_policy"]][0]
    flags = 0
    for bit, key in enumerate(FWD_FLAGS, start=1):
        value = lock.get(key, False if bit > 1 else None)
        require(type(value) is bool, "Expected boolean " + key)
        flags |= int(value) << bit
    if lock["pipeline"] == "legacy":
        require(not flags, "Legacy does not support packed forward options")
        return 0
    hidden, _ = model_shape(lock.get("model", "200b"))
    if (2 * 8 + 4) * hidden * 2 > 224 * 1024:
        flags &= ~(1 << (FWD_FLAGS.index("fwd_shared_early") + 1))
    if fp32_profile(lock):
        flags &= ~(1 << (FWD_FLAGS.index("fwd_save_batch") + 1))
    return 1 | flags


def expected_transport_flags(lock):
    # This capability is automatic in the new wheel. Locks predating the
    # change must still require the old flags, including when decoding Timer.
    all_peer = lock.get("owner_all_peer_get", False)
    require(
        type(all_peer) is bool
        and (
            not all_peer
            or (
                lock.get("model", "200b") in MODEL_SHAPES
                and lock.get("pipeline") == "auto"
                and (
                    lock.get("train_policy") == CURRENT_REPLAY
                    or (not lock.get("train_policy") and lock.get("automatic_transport") and "kernel_gap_ms" in lock)
                )
            )
        ),
        "Unexpected owner_all_peer_get policy",
    )
    if lock.get("train_policy"):
        fp32_profile(lock)
        flags = TRAIN_POLICIES[lock["train_policy"]][1]
        return flags if all_peer else flags & ~OWNER_ALL_PEER_GET
    require(
        all(type(lock.get(key)) is bool for key in ("bwd_qp4", "bwd_w1_mte")),
        "Missing or invalid backward transport settings",
    )
    flags = int(lock["bwd_qp4"]) | (int(lock["bwd_w1_mte"]) << 1)
    for bit, key in enumerate(EXTRA_BWD_FLAGS, start=2):
        value = lock.get(key, False)
        require(type(value) is bool, "Invalid " + key)
        flags |= int(value) << bit
    require(not flags or lock["pipeline"] != "legacy", "Backward transport options require auto or optimized")
    hidden, _ = model_shape(lock.get("model", "200b"))
    if hidden == 7168:
        for key in ("bwd_dx_32", "bwd_dx_wide", "bwd_guest_pipe", "bwd_tail_x"):
            flags &= ~(1 << (EXTRA_BWD_FLAGS.index(key) + 2))
    if fp32_profile(lock):
        for key in ("bwd_owner_sum", "bwd_owner_prefetch", "bwd_packed_partials"):
            flags &= ~(1 << (EXTRA_BWD_FLAGS.index(key) + 2))
    require(type(lock.get("automatic_transport", False)) is bool, "Invalid automatic transport setting")
    if lock.get("automatic_transport"):
        require(fp32_profile(lock) and lock["pipeline"] == "auto", "Unexpected automatic transport")
        if "kernel_gap_ms" in lock:
            flags = current_auto_flags(lock.get("model", "200b"))[1]
            return flags if all_peer else flags & ~OWNER_ALL_PEER_GET
        # Older FP32 locks predate the external-operand 200B schedule.
        flags |= (1 << 17) | (1 << 18) | (1 << 21)
    return flags


def phase_config(lock, kind):
    fp32 = fp32_profile(lock)
    hidden, ffn = model_shape(lock.get("model", "200b"))
    config = dict(
        seq=4096,
        hidden=hidden,
        ffn=ffn,
        expert_per_rank=8,
        topk=8,
        seed=SEED,
        timer=kind == "timer",
        timer_detail=kind == "timer" and lock.get("timer_detail", True),
        warmup=0 if kind == "timer" else 5,
        loops=1 if kind == "timer" else 30,
        routing_mode="balanced",
        data_profile="random",
        weight_grad_dtype="fp32" if fp32 else "bf16",
        routed_master_dtype="bf16",
        shared_expert="fused",
        weight_quant="2d",
        shared_weight_quant="2d",
        topk_weight_dtype="fp32" if fp32 else "bf16",
        flexbal=True,
        flexbal_fixed_owner=False,
        max_recv_tokens=CAPACITY,
        shared_backward="fused",
        save_gmm1_output="bf16" if fp32 else "mxfp8",
        save_dispatched_x=False,
        shared_precision="mxfp8",
        shared_activation="swiglu",
        swiglu_limit=10 if fp32 else 0,
        routed_scaling_factor=1.0,
        flexbal_proportional=True,
        compare_fixed_dw=True,
        fuse_shared_and_redispatch=True,
        topk_weight_values="full" if fp32 else "bf16-rounded",
        weight_grad_out=True,
        dispatch_bf16=False,
        save_shared_gate_up=True,
        forward_dispatch="udma",
        forward_combine="udma",
        backward_redispatch="udma",
        backward_dispatch="udma",
        backward_combine="udma",
        flexbal_planner=lock["planner"],
        flexbal_locality_quota=False,
        kernel_benchmark="device",
        routes="/runbench/" + workload(lock)[0],
        backward_transport_flags=expected_transport_flags(lock),
    )
    if fp32:
        config["shared_gmm1_save_type"] = "bf16"
    if "kernel_gap_ms" in lock or lock.get("train_policy") in CURRENT_TRAIN_POLICIES:
        require(fp32 and lock.get("kernel_gap_ms", 2) == 2, "Expected a 2 ms kernel interval")
        config["kernel_gap_ms"] = 2
    if lock.get("train_policy"):
        require(
            (hidden, ffn) == (3584, 1792)
            and lock["capacity"] == TRAIN_CAPACITY
            and lock["pipeline"] == "auto"
            and lock["planner"] == "device"
            and lock["route_sha256"] == ROUTE_SHA256
            and (kind == "perf" or fp32),
            "FP32 replay requires automatic 200B P50 with the device planner",
        )
        config.update(
            weight_grad_dtype="fp32",
            swiglu_limit=10.0,
            routed_scaling_factor=2.5,
            max_recv_tokens=TRAIN_CAPACITY,
            weight_provider="slot0",
            train_policy=lock["train_policy"],
        )
    return config


def identity(lock):
    """Pin the companion capture mode even for the Timer OFF reference."""
    expected_transport_flags(lock)
    return (
        {
            key: lock[key]
            for key in (
                "commit",
                "tree",
                "nodes",
                "image",
                "pipeline",
                "planner",
                "protocol",
                "route_sha256",
                "meta_sha256",
                "capacity",
                "frames",
                "bwd_qp4",
                "bwd_w1_mte",
            )
        }
        | {"timer_detail": lock.get("timer_detail", True), "model": lock.get("model", "200b")}
        | {
            key: lock[key]
            for key in (
                "numeric_profile",
                "automatic_transport",
                "train_policy",
                "kernel_gap_ms",
                "owner_all_peer_get",
                *EXTRA_BWD_FLAGS,
                *FWD_FLAGS,
            )
            if key in lock
        }
    )


def validate_reference(lock, prior):
    expected = identity(lock)
    previous = identity(prior)
    mismatch = [name for name in expected if expected[name] != previous.get(name)]
    if "owner_all_peer_get" in previous and "owner_all_peer_get" not in expected:
        mismatch.append("owner_all_peer_get")
    require(not mismatch, "Performance reference differs in " + ", ".join(mismatch))


def native_payload_names(mode):
    """One core extension plus the unified MegaMoE host/device library pair."""
    require(mode in ("w8a8_train", "full", "flexbal_train", "flexbal_dev"), "P50 requires a W8A8 training build")
    root = "deep_ep_experimental/megamoe/"
    return {"ascend_deepep/_C.so", root + "_C.so", root + "libmegamoe_kernel.so"}


def validate_proof(proof, lock):
    require(
        proof.get("commit") == lock["commit"] and proof.get("tree") == lock["tree"],
        "Wheel proof does not match pinned commit and source tree",
    )
    require(sha_id(proof.get("wheel_sha256")), "Missing wheel hash")
    hashes = proof.get("native_payload", {})
    mode = proof["build"]["megamoe"]["build_mode"]
    required = native_payload_names(mode)
    require(
        isinstance(hashes, dict) and len(hashes) == len(required),
        f"{mode} wheel proof requires {len(required)} native payloads",
    )
    for path, digest in hashes.items():
        # Extension tags are generated by Python on the build host.
        name = re.sub(r"(_C)\.(?:cpython-[a-zA-Z0-9_-]+|abi3)\.so$", r"\1.so", path)
        require(name in required and sha_id(digest), "Invalid native payload proof: " + path)
        required.remove(name)
