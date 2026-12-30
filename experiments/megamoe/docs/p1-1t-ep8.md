# P1 1T BF16 training on EP8

The routed MegaMoE kernel handles TopK=8 with 64 experts. Each rank also evaluates one full-width shared expert on its 4,096 local tokens using framework operations. Backward rebuilds dispatched X and TopK weights from each microbatch's original physical route. H=7168, FFN=2560, clipping=10, and both paths retain BF16 Gate/Up.

Use an Ascend950 BF16 wheel with forward schedule 1 and Timer enabled. Configure the SHMEM endpoint, HCCL and Gloo interfaces for one idle EP8 node as for the OpenPangu benchmark. From the repository root:

```bash
T=experiments/megamoe/tests/bf16
python "$T/p1_ep8_routes.py" --oracle "$PLANNER_CONTRACT" --out "$RUN"
run() {
  torchrun --standalone --nproc-per-node=8 "$T/openpangu_ep8.py" \
    --config p1_1t_ep8 --routes "$RUN/routes.npz" "$@"
}
run --phase gate        --arms A B C --out "$RUN/runs/gate"
run --phase performance --arms A B C --out "$RUN/runs/first"
run --phase performance --arms C B A --out "$RUN/runs/second"
run --phase trace       --arms A B C --out "$RUN/runs/trace"
python "$T/summarize_p1_ep8.py" "$RUN/runs" --out "$RUN/summary.json"
python "$T/export_p1_ep8_trace.py" "$RUN/runs/trace" "$RUN/traces"
```

`PLANNER_CONTRACT` points to the historical FlexBal `matched-chain-policy-v1/planner_contract.py` used by the OpenPangu fixture generator. The gate checks per-slot counts, physical IDs, source quotas, replicas, shared gradients and BF16 forward/backward errors across three forward calls followed by reverse-order backward. Groups B and C use identical input fingerprints. Group A has evenly distributed routes, B has fixed homes under skew, and C uses the online proportional source quota policy on the same skew. The benchmark holds the receive capacity at 71,168 in every group.

Each performance batch produces six samples per arm and rank for each timing method. Event and synchronized wall times cover the full layer, with both shared and routed work. Kernel timing uses a separate profiler pass. The forward FLOP count per rank is `6*M*H*F*8` for the routed kernel and `6*M*H*F*9` for the full layer. Backward doubles each count. The all-rank trace captures one diagnostic microbatch after warmup, grouped by arm and rank. Framework calls and device kernels retain profiler timestamps. The exporter aligns intrakernel cycles to the corresponding device kernel start.
