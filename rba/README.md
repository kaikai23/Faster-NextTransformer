# Faster-NextTransformer (32 × H100, Tier N0 Bitwise Exact)

Multi-node (`32 × NVIDIA H100 80GB`, 4 nodes × 8 GPUs) BF16-compute execution speedup for [`Interactive-Active-AI/NextTransformer`](https://github.com/Interactive-Active-AI/NextTransformer) `dense_full` (1.356B total parameters, `--smoke-steps 45 --resume never --speedups exact` matching formal `dense_full`, `mb=16`, `acc=1`), discovered via a 4-round zero-hint [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) optimization loop and hardened through upstream PR review and full code/verifier audits to preserve exact distributed bitwise equality across both 8-GPU and 32-GPU layouts.

- **Upstream PR**: https://github.com/Interactive-Active-AI/NextTransformer/pull/121
- **Upstream base commit**: `f3a5e81615a3213e2bd382ce7bd84d34cf254914`
- **Judged commit** (`HEAD~1`): `e43373b27d1f4ec3c23a3fc952cd6c3c6205b1be`

## Final Frozen-Judge Result (`rba/runs/final_check/check.json`)

The `1.2872×` speedup was measured with FA3. Bitwise equivalence was verified separately under deterministic attention.

| Metric (32 × H100 80GB, interleaved `ref_a → cand → ref_b`) | Upstream `f3a5e81` | Optimized `e43373b` | Delta |
|---|---:|---:|---:|
| Steady-state step time (`s/iter`) | `0.46599 s` (`ref_a=0.46691`, `ref_b=0.46508`, spread `0.39%`) | **`0.36202 s`** | **`1.2872×`** |
| Throughput (`tokens/s`) | `2,259,579` | **`2,896,726`** | **`+28.2%`** |
| Theoretical MFU | `33.38%` | **`42.79%`** | **`+9.41 pp`** |
| Data stall (`mean_data_s`) | `78.34 ms` | **`1.15 ms`** | **`-98.5%`** |
| Optimizer (`mean_optimizer_s`) | `25.89 ms` | **`20.37 ms`** | **`-21.3%`** |
| Peak PyTorch allocated memory (FA3, `mb=16`) | `59.04 GiB` | `59.48 GiB` | `+0.44 GiB` |
| Deterministic numerics (Gate 2) | Reference | **Tier N0 (`1,552 / 1,552` bitwise)** | Bitwise identical |

## Real Distributed Bitwise & Hardening Verification on `e43373b` (`8 × H100` & `32 × H100`)

In addition to the frozen judge's Gate 2 deterministic numerics check (`1,552 / 1,552` tensors bitwise identical), we verified real multi-GPU distributed training directly on commit **`e43373b`** against unmodified upstream `f3a5e81` with deterministic SDPA (`FA3` disabled, compiled optimizer, seed 42).

- **Six Python verification scripts ([`rba/scripts/`](scripts/))** (validated with 13/13 Gate-0 negative & NumPy-RNG self-tests via [`test_verifiers_negative.py`](scripts/test_verifiers_negative.py)):
  - [`verify_gate1_extras.py`](scripts/verify_gate1_extras.py) — live NCCL 3-rank non-power-of-two BF16 DDP `[5, 0, 0]`, 8-rank real `train.main()` debug-model rank-0 NaN zero-mutation guard, and 8-rank multi-replica `ExpertOptimizer` fresh-process checkpoint resume across exact (`12/2`), short-tail (`15/4`), and empty-owner (`6/4`) partitions.
  - [`verify_8gpu_nccl_sharding.py`](scripts/verify_8gpu_nccl_sharding.py) — live 8-rank NCCL sharding/checkpoint guard (`2×4 ↔ 1×8`), same-process fresh-optimizer resume equivalence, and interleaved `LOCAL_RANK` consensus fallback tests.
  - [`verify_8gpu_dist.py`](scripts/verify_8gpu_dist.py) — 8-GPU synthetic 2-update distributed bitwise comparison (`mb=1, acc=2`, raw-byte + dtype + all-rank weight & optimizer PID checks).
  - [`verify_32gpu_dist.py`](scripts/verify_32gpu_dist.py) — 32-GPU (`4×8` vs `1×32`) synthetic distributed bitwise comparison checking all-rank weights, reconstructing all 46 unsharded AdamW/Muon moment tensors, and verifying cross-node replica agreement.
  - [`verify_32gpu_train_real.py`](scripts/verify_32gpu_train_real.py) — rank-by-rank streaming comparator for real 32-GPU `torchrun -m nexttransformer.train` ClimbMix runs and cross-process `0→3→6` resume equivalence.
- **32 × H100 real `nexttransformer.train` on ClimbMix (`dense_full`, 6 updates, deterministic SDPA, [`rba/runs/verify_32gpu/`](runs/verify_32gpu/))**:
  - *Rerun disclosure*: An initial deterministic-SDPA `mb=16, acc=1` run hit fragmented-VRAM OOM on step 3 backward in `PR default` (`72.70 GiB` allocated + `4.27 GiB` fragmented reserve on 79.18 GiB H100); the standalone Gate-3 suite (`mb=8, acc=2` and `mb=16, acc=1`, all arms and resumes) was re-run cleanly with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (leaving FA3 timing unaffected).
  - `mb=8, acc=2` (`1,048,576` tokens/step): `cmp_real_mb8_ref_pr_def.json`, `cmp_real_mb8_ref_pr_exact.json`, and `cmp_real_mb8_cont_vs_resume.json` (cross-process `0→3→6`, `exact_opt_checked: true`) — **3/3 `bitwise_identical = true`** (`6/6` events, `169/169` rank-0 saved `model.pt` weights, `46/46` reconstructed moments with cross-node replica checks, `19/19` AdamW steps, `0` per-rank RNG/routing-RNG/data-cursor diffs across all 32 ranks).
  - `mb=16, acc=1` (`1,048,576` tokens/step): `cmp_real_mb16_ref_pr_def.json`, `cmp_real_mb16_ref_pr_exact.json`, and `cmp_real_mb16_cont_vs_resume.json` (cross-process `0→3→6`, `exact_opt_checked: true`) — **3/3 `bitwise_identical = true`**.
- **32 × H100 synthetic 2-update comparison (`4 × 8` vs `1 × 32`, [`rba/runs/verify_32gpu/`](runs/verify_32gpu/))**:
  - `cmp_32gpu_ref_ref.json`, `cmp_32gpu_ref_pr_def.json`, `cmp_32gpu_ref_pr_exact.json` — **3/3 `bitwise_identical = true`** (`169/169` weights across all 32 ranks, `46/46` moments, `19/19` AdamW steps, `10/10` param groups, `0` replica mismatches).
- **8 × H100 (`1 × 8`, [`rba/runs/verify_8gpu/`](runs/verify_8gpu/))**:
  - Synthetic 2-update comparison (`cmp_8gpu_ref_ref.json`, `cmp_8gpu_ref_pr_def.json`, `cmp_8gpu_ref_pr_exact.json`): **3/3 `bitwise_identical = true`**.
  - Real ClimbMix `dense_full` (6 updates, deterministic SDPA): official `nexttransformer.checks.speedups bits` (`exact`) reported **`dense_full: identical`**; comparing `PR default` (`speedups=""`) against the same reference via `checks.speedups.train/compare` reported **`dense_full_pr_default: identical`**.
  - Live NCCL Gate-1 extras (`verify_gate1_extras.py`, 4/4 PASS) & sharding/consensus tests (`verify_8gpu_nccl_sharding.py`, 4/4 PASS).
  - Targeted `pytest` on 8×H100: **`225 passed`** (3 deselected; compiled CUDA speedups/prefetch/data-layout) + **`62 passed`** (`test_sharded_optimizer`, `test_train`, `test_scaling_expert_optimizer` with `TORCH_COMPILE_DISABLE=1` due to missing `setuptools` in container `uv` venv for CPU C++ Inductor) + **`1 passed`** (3 deselected; `test_replicas_share_the_expert_muon_update` with `TORCH_COMPILE_DISABLE=1`, 4 CPU/Gloo ranks) = **288 passed, 0 failed**.
- **CPU checks + default CPU `pytest` on `e43373b`**: `checks.public`, `export_run --check`, `arena --check`, `protocol.fingerprint` all exit `0`; default CPU `pytest -n 4`: **`1,025 passed, 299 skipped, 0 failed`**; slow `test_replicas_share_the_expert_muon_update`: **1 passed**.

## Integrity & Offline Verification

- `rba/judge.sha256`: 23 / 23 judge files matched (`(cd rba && sha256sum -c judge.sha256)`)
- `evaluator_sha256` (final; updated during R4 from initial `07465bfa…` after pinning `CUDA_VISIBLE_DEVICES=0` inside `bench.py:record_numerics()` so single-GPU recording ran consistently on 8-GPU nodes): `494c00267d3f24f14e1540f01e8eaa4f7dae0d76b5e40fdac7e9ff7dea8c6fba`
- `source_digest` (tree of `e43373b`): `2cc64d8d9df121916ecea4c3d44ac65de0ab743125550e13b7d549f46138ec3b`
- Full optimization log, historical round notes, & profiles: [`WORK_LOG.md`](WORK_LOG.md)

```bash
python3 /path/to/ResearchBoost-Agent/scripts/verify_case.py \
  --repo https://github.com/kaikai23/Faster-NextTransformer \
  --commit e43373b27d1f4ec3c23a3fc952cd6c3c6205b1be
```
