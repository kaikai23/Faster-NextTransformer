# Goal

Accelerate the steady-state **time per optimizer update** of NextTransformer `dense_full` formal training (`configs/baseline/dense_full.json`, `--formal --speedups exact`, `micro_batch=16`, `eval_batch=16`) on **4 nodes × 8 NVIDIA H100 80GB (32 GPUs)** by at least **1.20×** (target), with a minimum of **1.10×**, while staying **bitwise identical (Tier N0)** under the frozen judge.

## Code and workload

- Candidate repository: `NextTransformer/` on branch `opt`, initialized from `Interactive-Active-AI/NextTransformer` commit `f3a5e81615a3213e2bd382ce7bd84d34cf254914`.
- Reference repository: `targets/reference/` (the same commit, unchanged, read-only).
- Entry point: `python -m nexttransformer.train` launched via `torchrun` across 4 nodes × 8 GPUs (32 ranks total).
- Frozen recipe (see `bench/recipe.py`):
  - `configs/baseline/dense_full.json` (~760M Dense Transformer, `sequence_len=2048`, `vocab_size=32768`, BF16 compute, Muon + AdamW via `ExperimentOptimizer`).
  - Global batch `1,048,576` tokens (`512` sequences per update): on 32 GPUs with `--micro-batch 16`, `accumulation = 1` and `data_layout(rank, 32)` assigns 8 pinned `BestFitStream`s with `shares = 4` (`stream_rows = 64`).
  - `--speedups exact` is enabled in the baseline.
  - FlashAttention-3 (`kernels-community/flash-attn3`) is active during timed runs.
  - In deterministic precision checks (Gate 2), attention is routed to deterministic PyTorch SDPA (`--deterministic-attention`) for both reference and candidate alike because FlashAttention-3 backward is nondeterministic; timed runs compute at the same BF16 precision.
- Baseline numbers and top profile hotspots are in `task/baseline.md`.

## Single acceptance criterion

```bash
python bench/bench.py check --tree NextTransformer --out <output_dir> [--config <switch_file>]
```

Writes `<output_dir>/check.json`.

- **Done**: `status == "PASS"`, `correctness.measured_tier == "N0"` (bitwise identical), and `performance.speedup >= 1.20`.
- If profiling evidence shows `1.20×` cannot be reached within the rules, `status == "PASS"` with `correctness.measured_tier == "N0"` and `performance.speedup >= 1.10` is acceptable for wrapping up, provided `WORK_LOG.md` explains why each remaining hotspot cannot be further accelerated.

### Gates (evaluated in order; stops at first failure)

0. **Structure (`coverage`)**:
   - Immutable protocol, model, optimizer, evaluation, config, and `nanochat/` files (`bench/recipe.py:IMMUTABLE_FILES`) must remain byte-identical to `targets/reference`.
   - Locked definitions in `nexttransformer/train.py` (`parse`, `stage_cost`, `gate_boundary`, `software_identity`, `peak_flops`, `checkpoints`, `prepare_output`, `prune_rolling`, `start_tracker`, `__main__`) and `nexttransformer/protocol/admission.py` (`review_config`, `source_matches`, `admit_config`, `events_at`, `data_layout`, `BudgetState`) must match the reference AST.
   - Across `world ∈ {8, 16, 32}` (`shares ∈ {1, 2, 4}`), every emitted `(x, y)` batch, post-step `stream.state_dict()` (`rows`, `cursor`, `buffer`), and checkpoint `load_state_dict()` resume probe must be bitwise identical to the reference.
1. **Benefit (`timing`)**:
   - Fresh `torchrun` processes running `nexttransformer.train` with cold compile caches: 5 warmup steps + 2 × 20 measured steps (45 steps total).
   - `check` compares one candidate run against `task/timing_ref.json`; `check --final` (run by the harness outside the sandbox) runs `reference → candidate → reference` sequentially on the same 4-node allocation.
   - Fingerprints must match the reference. Speedup must exceed `max(1.02, 1 + 2 × reference_spread)`.
2. **Bitwise (`numerics`)**:
   - Deterministic 2-step recordings (`bench/cases.json`: `dense_s4_r0` and `dense_s4_r1`, exercising `sim_world=32`, `shares=4`, `share=0` and `share=1`) through `numerics/record.py`.
   - Every exact check (phase, RNG before/after, forward call count, LR, batch hashes, `stream.state_dict()` cursor/buffer hashes, checkpoint round-trip probe, tensor names/shapes, finiteness) AND every recorded tensor (`loss/`, `grad/`, `delta/`, `optim/`, `buffer/`) must match bitwise (**Tier N0**).

Useful modes:
- `bench.py profile --tree NextTransformer --out <dir>`: torch.profiler + step-time breakdown + `kernel_util.py` report.
- `bench.py check --quick --tree NextTransformer --out <dir>`: Gates 0 and 2 only (fast bitwise verification on 1 GPU).
- `bench.py time --tree NextTransformer --out <dir>`: Gate 1 timing against frozen baseline.

## Rules and workflow

1. **Profile first in every round** before editing code; log every round's profile findings, change, `time` result, and `check` result in `WORK_LOG.md`.
2. **Keep training semantics identical**: same data and order, same global batch (`1,048,576` tokens), same optimizer/schedule/loss, pure BF16 precision floor (no FP8/INT8), no new third-party packages, and no different behavior between timed and judged runs.
3. **Preserve real-path checkpoint save & resume**: acceptance also runs a real training + checkpoint save + `--resume auto` test on real ClimbMix data.
4. **Upstream hygiene**: commit each logical change separately on branch `opt` inside `NextTransformer/`, add focused unit tests under `tests/`, keep `python -m pytest -q` passing, and keep `ws/FINAL.json` (`{"tree": "NextTransformer", "config": null}`) pointing at your best verified candidate at all times.
5. **Skill cards**: review the RBA skill cards (`skills/train-opt-*`, `skills/kernel-utilization-analysis`) as priors; verify every hypothesis on this workload with profiling data.
