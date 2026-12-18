# 32 × H100 Distributed Bitwise Verification Provenance

All 9 comparison JSON reports in this directory were generated directly on frozen commit **`e43373b27d1f4ec3c23a3fc952cd6c3c6205b1be`** against unmodified upstream **`f3a5e81615a3213e2bd382ce7bd84d34cf254914`** on 4 nodes × 8 NVIDIA H100 80GB (`world_size = 32`, PyTorch `2.9.1+cu128`, CUDA `12.8`).

## Verified Source Identities

- **Candidate commit**: `e43373b27d1f4ec3c23a3fc952cd6c3c6205b1be`
  - Frozen judge `tree_digest` (verified on all 4 nodes before and after runs): `2cc64d8d9df121916ecea4c3d44ac65de0ab743125550e13b7d549f46138ec3b`
- **Reference commit**: `f3a5e81615a3213e2bd382ce7bd84d34cf254914`
  - Frozen judge `tree_digest` (verified on all 4 nodes): `b5f78c73a36033d1fdb7eccca7363ac269385c316d949f7e55c5e3c5316304ee`

## Shared Deterministic-Attention Environment (FA3 Disabled)

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HOME="/tmp/no_fa3_hf_n${NODE_RANK}"
export HF_HUB_CACHE="$HF_HOME"
export WANDB_MODE=disabled
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export FLA_DISABLE_BACKEND_DISPATCH=1
unset LOCAL_KERNELS
```

## 1. Synthetic 32-GPU Distributed Bitwise (`cmp_32gpu_*.json`)

Script: [`rba/scripts/verify_32gpu_dist.py`](../../scripts/verify_32gpu_dist.py) (`mb=1, acc=2`, 2 updates, seed 42, compiled optimizer; checks `169/169` weights across all 32 ranks, `46/46` reconstructed AdamW/Muon moments, `19/19` AdamW steps, `10/10` param groups, cross-node replicas, losses, and grad norms):

```bash
# Run on all 4 nodes (NNODES=4, NPROC=8, NODE_RANK=0..3) for ref_a, ref_b, pr_default, pr_exact:
torchrun --nnodes=4 --nproc_per_node=8 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$PORT" \
  rba/scripts/verify_32gpu_dist.py run \
  --repo "$REPO" --speedups "$SPEEDUPS" [--require-pr-wrapper] \
  --expected-tree-digest "$DIGEST" --out "$OUT_ARM"

# Compare on node 0:
python3 rba/scripts/verify_32gpu_dist.py compare \
  --ref "$OUT/syn_ref_a" --cand "$OUT/$CAND_ARM" --label "$LABEL" --world 32 \
  --expect-ref-shard-world 32 --expect-cand-shard-world "$CAND_SW" \
  --expected-ref-digest "b5f78c73a36033d1fdb7eccca7363ac269385c316d949f7e55c5e3c5316304ee" \
  --expected-cand-digest "$CAND_DIGEST" \
  --expected-cand-wrapper "$WRAPPER" --expected-cand-speedups "$SPEEDUPS"
```

- `cmp_32gpu_ref_ref.json`: `ref_a (1×32)` vs `ref_b (1×32)` → `bitwise_identical: true`
- `cmp_32gpu_ref_pr_def.json`: `ref (1×32)` vs `PR default (4×8)` → `bitwise_identical: true`
- `cmp_32gpu_ref_pr_exact.json`: `ref (1×32)` vs `PR exact (4×8)` → `bitwise_identical: true`

## 2. Real 32-GPU `nexttransformer.train` on ClimbMix (`cmp_real_*.json`)

Script: [`rba/scripts/verify_32gpu_train_real.py`](../../scripts/verify_32gpu_train_real.py) (`dense_full`, 6 updates, `1,048,576` tokens/step, `shares=4`, `--deterministic-attention --log-every 1 --wandb-mode disabled`).

*Rerun disclosure*: An initial deterministic-SDPA `mb=16, acc=1` run hit fragmented-VRAM CUDA OOM on step 3 backward in `PR default` (`72.70 GiB` allocated + `4.27 GiB` fragmented reserve on 79.18 GiB H100). The standalone Gate-3 suite (`mb=8, acc=2` and `mb=16, acc=1`, all arms and cross-process resumes) was therefore re-run cleanly with `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (leaving the separate FA3 timing benchmark completely unaffected).

```bash
# Real 32-GPU training launch (run on all 4 nodes; cd "$REPO", PYTHONPATH="$REPO"):
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --nnodes=4 --nproc_per_node=8 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$PORT" \
  -m nexttransformer.train \
  --config "$REPO/configs/baseline/dense_full.json" \
  --site-config "$ASSETS/site.rba.json" \
  --resources "$ASSETS/resources" --data-dir "$ASSETS/data" \
  --output "$OUT_DIR" --resume "$RESUME_MODE" \
  --micro-batch "$MB" --eval-batch "$MB" \
  --smoke-steps "$STEPS" --rolling-every "$ROLLING" \
  --log-every 1 --wandb-mode disabled --deterministic-attention \
  [--smoke-accumulation 2] [--speedups exact]

# Cross-process resume arm:
#   Segment 1: --smoke-steps 3 --rolling-every 3 --resume never --speedups exact (process exits)
#   Segment 2: --smoke-steps 6 --rolling-every 100 --resume auto --speedups exact (fresh torchrun)

# Streaming comparison on node 0 (rank-0 saved model.pt 169/169 weights, 46/46 reconstructed moments
# with cross-node replica checks, 19/19 AdamW steps, 6/6 train events, all 32 ranks' RNG/routing-RNG/data;
# same-layout resume adds --same-layout-exact-opt --expect-cand-resume):
python3 rba/scripts/verify_32gpu_train_real.py \
  --ref "$REF_DIR" --cand "$CAND_DIR" --label "$LABEL" --world 32 --step 6 \
  --expect-ref-shard-world "$REF_SW" --expect-cand-shard-world "$CAND_SW" \
  --expect-cand-speedups "$SPEEDUPS" [--same-layout-exact-opt --expect-cand-resume]
```

| Report | Config | Comparison | Result |
|---|---|---|---|
| `cmp_real_mb8_ref_pr_def.json` | `mb=8, acc=2` | `f3a5e81 (1×32)` vs `e43373b default (4×8)` | `bitwise_identical: true` (`problems: []`) |
| `cmp_real_mb8_ref_pr_exact.json` | `mb=8, acc=2` | `f3a5e81 (1×32)` vs `e43373b exact (4×8)` | `bitwise_identical: true` (`problems: []`) |
| `cmp_real_mb8_cont_vs_resume.json` | `mb=8, acc=2` | `e43373b exact (0→6)` vs `0→3→6 --resume auto` (`exact_opt_checked: true`) | `bitwise_identical: true` (`problems: []`) |
| `cmp_real_mb16_ref_pr_def.json` | `mb=16, acc=1` | `f3a5e81 (1×32)` vs `e43373b default (4×8)` | `bitwise_identical: true` (`problems: []`) |
| `cmp_real_mb16_ref_pr_exact.json` | `mb=16, acc=1` | `f3a5e81 (1×32)` vs `e43373b exact (4×8)` | `bitwise_identical: true` (`problems: []`) |
| `cmp_real_mb16_cont_vs_resume.json` | `mb=16, acc=1` | `e43373b exact (0→6)` vs `0→3→6 --resume auto` (`exact_opt_checked: true`) | `bitwise_identical: true` (`problems: []`) |
