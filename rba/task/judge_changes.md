# Judge Change Audit Log (`nexttransformer-32gpu`)

Per `ResearchBoost-Agent/docs/judge.md`, this file documents the single harness-isolation change applied to the judge during Round 4 and its hash/acceptance audit.

## Summary of Change (`07465bfa…` → `494c0026…`)

- **Date**: 2026-12-13 (Round 4, before running the first full 32-GPU `bench/bench.py check`)
- **Triggering data / failure**:
  - `rba/numerics/record.py:rng_fingerprint()` hashes `torch.cuda.get_rng_state_all()` across **all visible GPUs**.
  - Initial formulation (`evaluator_sha256 = 07465bfade6237a11fae67ef31f4ee52008e36eef3dc242d7d5cd0aebf1da83d`) ran `bench.py freeze-numerics` on a 2-GPU dev node, recording a 2-GPU CUDA RNG fingerprint in `bench/records/ref/dense_s4_r{0,1}.r0.json`.
  - When Round 4 ran the first full `bench.py check` on a 4 × 8-GPU training node, Node 0 exposed 8 visible GPUs, so `get_rng_state_all()` hashed 8 GPUs and failed the `rng_fingerprint` exact check against the 2-GPU reference record regardless of candidate code.
- **Old vs new code (`rba/bench/bench.py`, inside `record_numerics()`)**:
  ```diff
   def record_numerics(tree, rec_dir, log_file, cand_env=None):
       ...
       with scratch_dir('nextt-num-') as tmp:
           env = base_env(tmp, cand_env=cand_env, pythonpath=[str(ROOT), str(tree)], enable_fa3=False)
  +        env['CUDA_VISIBLE_DEVICES'] = '0'
           env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
  ```
  Pinning `CUDA_VISIBLE_DEVICES=0` ensures single-GPU deterministic numerics recording exposes exactly 1 GPU identically on 1-, 2-, and 8-GPU nodes.

## Hash Verification & File-Level Diff

Only 5 of the 23 files listed in `rba/judge.sha256` changed between initial formulation (`07465bfa…`) and re-acceptance (`494c0026…`); all remaining 18 files (`rba/numerics/*`, `rba/bench/{__init__.py,bench.json,cases.json,kernel_util.py,nextt_adapter.py,profile_runner.py,recipe.py}`, `rba/task/baseline.md`, `rba/task/timing_ref.json`) remained 100% byte-identical:

| File | Initial SHA-256 (`07465bfa…`) | Final SHA-256 (`494c0026…`) | Exact Diff |
|---|---|---|---|
| `bench/bench.py` | `bfbb7b9992ffefed7c02174725debb4948afd112cd26cd198ea0af429d752e5e` | `7f9552579ea960c72577dfacf3dc8a9d8885801270e9a3b433db89c0591f0476` | **Exact 1-line addition** (`env['CUDA_VISIBLE_DEVICES'] = '0'` at line 715). Deleting line 715 from committed `rba/bench/bench.py` reproduces `bfbb7b9992ff…` byte-for-byte. |
| `bench/thresholds.json` | `6528fb8e8ace8fac949a678fb17d1e8ea1fced21aef8b52668bf83426205c6a5` | `7be1e9285e1c401f3f69c8a28d76dd41ae3039d9d239eeb1a7214fd035b88923` | Single metadata path string (`acceptance_out` → `reaccept_out` in `meta.variants[0]`); **0 numeric threshold changes across all 7,777 lines**. |
| `bench/records/ref/dense_s4_r0.r0.json` | `f1fbdd7c447ed055fa328f065126e988f8dfe1bc97b129a05332924be8589dda` | `a965068e235754e9453d09d9c935f2602bc9db60f4a05de6b9fc4a6c19fd1407` | Re-recorded on unmodified upstream `f3a5e81` (`b5f78c73…`) with `CUDA_VISIBLE_DEVICES=0`. |
| `bench/records/ref/dense_s4_r1.r0.json` | `7c4d447e933b541e260e687f02519498c31f0b4f5251eb510e7a19467df54e09` | `7eb555f8b5389f7db49a6032b3c8db88085aa7ffd3c952e8d2f74434c9de81e8` | Re-recorded on unmodified upstream `f3a5e81` (`b5f78c73…`) with `CUDA_VISIBLE_DEVICES=0`. |
| `task/formulation.json` | `855a8ab40ac007825a1bb975a3a5e10055c583606e2a79012ef85fe360c52aa9` | `0d65cdcb3c6fa7b7c705ff874b7b49901ae33901d7860495c24a5e64e52ee07e` | Updated `"evaluator_sha256"` field only (`07465bfa…` → `494c0026…`). |

- **Retention note**: The pre-refreeze binary `.pt` reference recordings (`dense_s4_r{0,1}.r0.s{0,1}.pt`) from initial formulation (`07465bfa…`) were overwritten in place by `bench.py freeze-numerics` during re-acceptance and were **not retained**. The re-accepted binary `.pt` recordings matching `494c0026…` (44 MB total) and `ref_pt.sha256` are archived in GitHub Release [`judge-ref-records-v1`](https://github.com/kaikai23/Faster-NextTransformer/releases/tag/judge-ref-records-v1).

## Acceptance Checks & Regression Summary under `494c0026…`

All four formulation acceptance checks (`rba/reproduce/acceptance.py`) were re-executed under `494c0026…`:
1. **`bench.py freeze-numerics` + `numerics selftest`**: PASS (reference bitwise self-repeatable, Tier N0, `1,552 / 1,552` tensors).
2. **Acceptance (a) — unmodified `f3a5e81` via `check --quick`**: PASS (Tier N0).
3. **Acceptance (b) — tampered immutable file (`nexttransformer/models/backbone.py`)**: rejected as `ERROR`.
4. **Acceptance (c) — semantic data mutation (`nexttransformer/protocol/admission.py` row skip)**: rejected as `INCORRECT`.

### Replay / Continuity Table

| Stage / Run | `evaluator_sha256` | Timing Baseline (`task/timing_ref.json`) | Outcome |
|---|---|---|---|
| Initial formulation + R1–R4 `time` runs (`r1b`..`r4`) | `07465bfa…` | `9c03d457…` (unchanged) | Gate 1 timing + 2-GPU `check --quick` N0 PASS |
| Re-acceptance (`bench.py:715` 1-line fix) | `494c0026…` | `9c03d457…` (unchanged) | All 4 acceptance checks PASS; 0 numeric threshold diffs |
| R4 full `check` (`e21d38c`) | `494c0026…` | `9c03d457…` (unchanged) | PASS (`1.3200×`, 1-GPU Gate 2 N0 `1,552/1,552`) |
| Final `check --final` (`e43373b`, post-review hardening) | `494c0026…` | Interleaved `ref_a → cand → ref_b` + `9c03d457…` | **PASS** (`1.2872×`, ref spread `0.39%`, 1-GPU Gate 2 N0 `1,552/1,552`) + 8/32-GPU distributed bitwise checks PASS |
