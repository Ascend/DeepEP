# LatentMegaMoE EP8 小算子精度复核

在单机 8 卡环境运行。固定每 rank 700 和 8192 个 token、576 个路由专家、TopK 16、4352 → 2048 → 4352、两个中间维 2048 的 A8W8 共享专家，覆盖 A4W4 和 A8W4 路由。使用安装了 DeepEP 实验扩展的环境，沿用当前 CPU Golden，设备选择和 HCCL 网卡按本机配置。

小算子链单独使用 HCCL 两次变长 AllToAll、MX 动态量化、量化 GMM 和投影。专家按收到的路由条数分组，返回后按原 TopK 槽顺序以 FP32 加权，再舍入到 BF16。输入、路由和权重来自相同的确定性用例。标杆计算不调用 MegaMoE 设备内核。数值对照覆盖最终输出和逐专家计数。

在本目录中执行以下命令，选择新的输出目录。CPU 缓存需要匹配当前源码。若已有相同 Golden，可复用对应目录。首次生成建议按 verify_kimi_ep8.sh 的方式设置 LATENT_GOLDEN_MX_DOT 使用 SIMD 加速，避免纯 NumPy 累加过慢。

```bash
set -eu
out=$(mktemp -d)
echo "$out"
export DEEPEP_MEGAMOE_BACKEND=mte
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE
g++ -std=c++17 -O3 -ffp-contract=off -mcpu=native -fopenmp -fPIC -shared mx_dot.cpp -o "$out/mx_dot.so"
export LATENT_GOLDEN_MX_DOT="$out/mx_dot.so"
common=(--kimi-widths --local-experts 72 --topk 16 --shared-experts 2 --shared-intermediate 2048 --shared-weight-bits 8)
for mode in w4a4 w4a8; do
    for b in 700 8192; do
        python latent_golden.py --ep-size 8 --mode "$mode" --batch "$b" "${common[@]}" --golden-dir "$out/golden"
        # verify_ep 可能在保存完整输出后因 CPU 对比失败。保留其退出码和报告，继续做独立的小算子对照。
        rc=0
        torchrun --standalone --nproc-per-node=8 verify_ep.py --mode "$mode" --batch "$b" "${common[@]}" \
            --golden-dir "$out/golden" --output-dir "$out/${mode}_$b" --capture-dir "$out/fused" \
            --check-shared-fusion --diagnose || rc=$?
        echo "$mode $b $rc" >>"$out/verify_ep.status"
        test -s "$out/${mode}_$b/accuracy.json" || exit 1
    done
done
torchrun --standalone --nproc-per-node=8 capture_small.py "$out/small"
python score_small.py "$out/small" "$out/fused" "$out/golden" "$out/results" --variant native_refined --against fused
```

score_small.py 每次生成所有变体的 ranks.csv 和 summary.csv。--variant 和 --against 选择决定退出码的比较对象。默认 native_refined 与 CPU、融合算子都要通过。--against fused 只检查融合算子一致性。检查 CPU 结果时也请查看 verify_ep.status 和各 case 的 accuracy.json。CPU 对照和设备一致性结论各自保留。

- native 使用 npu_swiglu 与 npu_rms_norm。
- explicit 使用 FP32 的 gate / (1 + exp(-gate)) × up，再舍入到 BF16。
- 后缀 _ordered 将归一化改为 64 路求和、成对归约和普通 rsqrt。
- 后缀 _refined 在相同归约后，使用 FP32 乘积误差补偿和一次牛顿迭代提高倒平方根精度。适用范围为当前有限值测试数据。
- 不带后缀的两种变体使用相同的 npu_rms_norm。所有变体共用相同输入、权重和路由。

小算子的 .npy 文件保存 explicit 的 BF16 原始位。其他变体在 .npz 中保存与其逐元素异或的无损差值。评分使用原版 golden.compare，记录逐元素位差、混合误差峰值、超限元素和峰值 token 数。脚本只用于精度测试，额外的对照计算和落盘不用于计时。
