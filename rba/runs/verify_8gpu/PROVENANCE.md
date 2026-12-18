# 8 × H100 Distributed Bitwise & Live NCCL Verification Provenance

All 3 comparison JSON reports in this directory (plus the live NCCL, `checks.speedups bits`, and targeted `pytest` suites) were executed directly on frozen commit **`e43373b27d1f4ec3c23a3fc952cd6c3c6205b1be`** (`tree_digest = 2cc64d8d9df121916ecea4c3d44ac65de0ab743125550e13b7d549f46138ec3b`) against unmodified upstream **`f3a5e81615a3213e2bd382ce7bd84d34cf254914`** (`tree_digest = b5f78c73a36033d1fdb7eccca7363ac269385c316d949f7e55c5e3c5316304ee`) on 1 node × 8 NVIDIA H100 80GB (`PyTorch 2.9.1+cu128`, `CUDA 12.8`, deterministic SDPA / FA3 disabled).

## Commands

```bash
export HF_HUB_OFFLINE=1 HF_HOME="/tmp/no_fa3_hf_8gpu" HF_HUB_CACHE="/tmp/no_fa3_hf_8gpu"
export WANDB_MODE=disabled CUBLAS_WORKSPACE_CONFIG=:4096:8 FLA_DISABLE_BACKEND_DISPATCH=1
unset LOCAL_KERNELS

# 1. Live NCCL extras (nonpow2 world=3 BF16, 8-rank real train.main NaN, 8-rank ExpertOptimizer 3-case resume)
torchrun --standalone --nproc_per_node=3 rba/scripts/verify_gate1_extras.py nonpow2_ddp "$OUT/g1_nonpow2" "$CAND"
torchrun --standalone --nproc_per_node=8 rba/scripts/verify_gate1_extras.py dist_nonfinite "$OUT/g1_nonfinite" "$CAND"
torchrun --standalone --nproc_per_node=8 rba/scripts/verify_gate1_extras.py expert_save "$OUT/g1_expert" "$CAND"
torchrun --standalone --nproc_per_node=8 rba/scripts/verify_gate1_extras.py expert_resume "$OUT/g1_expert" "$CAND"

# 2. Live 8-rank NCCL sharding/checkpoint guard & interleaved consensus
for mode in save_2x4 load_2x4_on_1x8 load_1x8_on_2x4 interleaved_consensus; do
  torchrun --standalone --nproc_per_node=8 rba/scripts/verify_8gpu_nccl_sharding.py "$mode" "$OUT/nccl_ckpts" "$CAND"
done

# 3. 8-GPU synthetic 2-update bitwise (cmp_8gpu_{ref_ref,ref_pr_def,ref_pr_exact}.json)
torchrun --standalone --nproc_per_node=8 rba/scripts/verify_8gpu_dist.py run --repo "$REPO" --speedups "$SP" [--require-pr-wrapper] --expected-tree-digest "$DIGEST" --out "$ARM"
python3 rba/scripts/verify_8gpu_dist.py compare --ref "$OUT/syn_ref_a" --cand "$OUT/$ARM" --label "$LABEL" --world 8 \
  --expected-ref-digest "b5f78c73a36033d1fdb7eccca7363ac269385c316d949f7e55c5e3c5316304ee" \
  --expected-cand-digest "$CAND_DIGEST" --expected-cand-wrapper "$WRAPPER" --expected-cand-speedups "$SP"

# 4. Official 8xH100 ClimbMix dense_full 6-update check (exact via bits + default via sp.train/sp.compare)
python3 -m nexttransformer.checks.speedups bits --base "$REF" --gpus 8 --methods dense_full --updates 6 \
  --site-config "$ASSETS/site.rba.json" --data-dir "$ASSETS/data" --resources "$ASSETS/resources" \
  --hf-home "$HF_HOME" --hf-hub-cache "$HF_HUB_CACHE" --wandb-mode disabled
```
