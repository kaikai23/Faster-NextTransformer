# NextTransformer 32×H100 Optimization Work Log

## Target & Frozen Baseline
- **Workload**: `dense_full` (`configs/baseline/dense_full.json`, `--formal --speedups exact`, `mb=16`, `acc=1`, `eval_batch=16`, `seq=2048`, `vocab=32768`, 23 layers, `width=1536`, `mlp=6144`, `1.356B` total params) on **4 nodes × 8 NVIDIA H100 80GB HBM3 (32 GPUs)**.
- **Frozen Timing Reference (`task/timing_ref.json`, 3 runs `ref_a`/`ref_b`/`ref_c`)**:
  - `s_per_iteration`: **`0.460731 s`** (`460.73 ms/iter`, `total_s = 18.429217 s`, windows `[9.134196, 9.295021]`, spread `1.51%`)
  - `mean_tokens_per_second`: **`2,279,299.1 tok/s`** (`71,228.1 tok/s/GPU`), `mean_mfu_theory = 33.67%`
  - `mean_data_s`: **`0.077246 s`** (`77.25 ms`, `16.8%` of step)
  - `mean_optimizer_s`: **`0.025909 s`** (`25.91 ms`, `5.6%` of step)
  - `peak_memory_allocated_gib`: **`59.04 GiB`** (`~20.96 GiB` HBM headroom per GPU)
- **Goal**: `bench/bench.py check` PASS, Tier **N0** (bitwise identical), speedup **>= 1.20×** (`<= 383.94 ms/iter`; stretch goal `>= 1.35×`).

## Baseline Profile Analysis (`runs/baseline_profile/profile.md`, `kernel_util.md`)
5 active steps (after 5 warmup), Kineto window `2252.001 ms` (`450.40 ms/step`), 11,579 kernels, 2 streams:
- **Stream 7 (Compute)**: busy `1777.50 ms` (**`355.50 ms/step`**), gaps `470.69 ms` (**`94.14 ms/step`**), median gap `1.9 us`.
  - GEMMs (`nvjet_tst_*` + `splitKreduce`): `1178.0 ms / 5 = 235.6 ms/step` (`66.3%` of compute).
  - FlashAttention-3 (fwd + bwd + pre/post): `189.5 ms / 5 = 37.9 ms/step` (`10.7%`).
  - Exact Triton speedup kernels: `245.5 ms / 5 = 49.1 ms/step` (`13.8%`):
    - `_relu2_bwd` (`9.31 ms/step`, `3034 GB/s` = 91% HBM peak), `_relu2_fwd` (`6.05 ms/step`, `3062 GB/s` = 91% peak)
    - `_mix_rms_bwd` (`8.47 ms/step`, reads saved `S` 2.3 GB + writes `px, px0` 4.6 GB) + `reduce_kernel` (`2.94 ms/step`)
    - `_rope_norm_bwd` (`5.28 ms/step`, `2624 GB/s`), `_rope_norm_fwd` (`3.13 ms/step`, `2965 GB/s`)
    - `_add_rms_fwd` (`4.14 ms/step`, `180 us` — reloads `X` and `D` twice from HBM vs `_mix_rms_fwd` `137 us`!), `_add_rms_bwd` (`3.37 ms/step`)
    - `_sum_paths` (`3.24 ms/step`), `_mix_rms_fwd` (`3.12 ms/step`), `_ce_fwd + _ce_bwd` (`3.74 ms/step`), `_widen` (`1.51 ms/step`, `6.24 ms/step` CPU), `_value_fwd + _value_bwd_rows` (`2.54 ms/step`), `_group_sum` (`0.98 ms/step`)
  - ATen elementwise/copies/DDP/clip: `~32.9 ms/step`:
    - `Memcpy DtoD` (`3.56 ms/step` GPU + `34.15 ms/step` CPU `cudaMemcpyAsync`) — DDP `gradient_as_bucket_view=False`
    - `aten::mul_` BF16 (`2.68 ms/step`, 13 calls/step, non-vectorized `elementwise_kernel<128,4>` < 1 TB/s) + `AUnaryFunctor<float>` (`1.82 ms/step`, 153 calls/step) — DDP `div_(world_size)`
    - `aten::_foreach_mul_` (`2.04 ms/step`) — `clip_grad_norm_(..., float("inf"))` multiplying all 4.1 GB of gradients by `1.0`
    - `CUDAFunctor_add<BFloat16>` (`2.73 ms/step`, 115 calls = `s + mlp(y)` residual add)
    - `aten::_foreach_copy_` (`2.24 ms/step`) — optimizer stacked-to-param copies
- **Stream 23 (NCCL)**: busy `1525.28 ms` (**`305.06 ms/step`**), 104 calls/step:
  - `AllReduce_Sum_f32`: 70 calls/step, `244.05 ms/step` (`2.81 GB`)
  - `AllReduce_Sum_bf16`: 13 calls/step, `33.10 ms/step` (`1.31 GB`)
  - `AllGather`: 18–20 calls/step, `27.21 ms/step` (`4.83 GB` across 32 ranks over 4-node IB, ~195 GB/s busbw, with p90 `4.43 ms` vs median `0.82 ms` from rank skew)

### Hotspot Classification & Fast-Path Inventory
1. **Data pipeline + rank-skew stragglers (`~77.25 ms/step`, 16.8% + ~58 ms cross-rank skew) — Kind 1 (missed existing fast path)**:
   - `train.py:344` gates `PrefetchedStream` on `shares == 1`, completely disabling prefetching on 32 GPUs (`shares = 4`) and 16 GPUs (`shares = 2`).
   - Synchronous `share_batches` forces `share=3` ranks to pack 64 rows (`~77 ms`) *before* launching forward while `share=0` ranks pack 16 rows (`~19 ms`) before forward and 48 rows (`~58 ms`) after backward — introducing a 58 ms cross-rank skew into DDP AllReduces and optimizer AllGathers.
2. **DDP gradient copies, gradient scaling, no-op clip mul, and mid-step host syncs (`~12–18 ms/step`) — Kind 2 (configuration / wasted work)**:
   - `DDP` lacks `gradient_as_bucket_view=True` (8.2 GB/step useless DtoD copy) and uses `AllReduce(SUM) + div_(world_size)` instead of NCCL `ReduceOp.AVG` comm hook (non-vectorized BF16 `mul_` + 153 FP32 `mul_`).
   - `clip_grad_norm_(..., float("inf"), error_if_nonfinite=True)` runs `_foreach_mul_(grads, 1.0)` over 4.1 GB.
   - `synchronize(device)` before `optimizer.step()` drains the queue unnecessarily (CUDA events measure `optimizer_seconds` without stalling the host); `reduce_sum(totals)` can run asynchronously during `optimizer.step()`.
3. **Optimizer inter-node AllGather (`25.91 ms/step` total, `~15–18 ms/step` saveable) — Kind 2/3**:
   - `ExperimentOptimizer` shards states across all 32 ranks (4 nodes) and performs 4.83 GB of inter-node IB AllGather (including 680 MB zero-padding on 23-layer MLP Muon groups), despite 21 GiB VRAM headroom.
   - Intra-node 8-GPU NVLink sharding cuts AllGather to intra-node NVLink (~400+ GB/s), cuts MLP zero-padding from 18 slots to 2 slots, overlaps AdamW AllGather with Muon compute, and uses only ~0.6 GiB extra VRAM.
4. **Exact Triton speedup kernels (`~7–12 ms/step` saveable at Tier N0) — Kind 3**:
   - `_add_rms_fwd` double-loads `X` and `D` (180 us vs `_mix_rms_fwd` 137 us).
   - `_mix_rms_bwd` reads saved `S` (2.3 GB/step) even though `a, x, b, x0` are already loaded.
   - `s + mlp(y)` residual add (`2.7 ms/step`) feeds directly into the next block's `MixNorm`.
   - `_ce_fwd` / `_ce_bwd` bandwidth utilization (65–71% of HBM3 peak), `_rope_norm_bwd`, and `WeightCastBackward` CPU overhead.

---

## Round 1 (`r1`): Shared-Stream `PrefetchedStream` + Fast `BestFitStream` Packing
- **Hypothesis**: Enabling background-thread `PrefetchedStream` for all `shares >= 1` (`world ∈ {8, 16, 32}`) and cutting GIL-held Python packing overhead in `BestFitStream` (`ParquetFile` handle cache, vectorized NumPy best-fit length search matching exact tie-order, zero-copy `skip_rows` for non-owned share rows, direct pinned tensor fill) will eliminate nearly all `77.25 ms/step` of `data_seconds` AND remove the 58 ms cross-rank launch skew, exposing the true unskewed NCCL and compute profile on 32×H100 while preserving Tier N0 bitwise equivalence across `shares ∈ {1, 2, 4}` and checkpoint resume.
- **Changes**:
  - `nexttransformer/runtime/data.py`: Cached open `pq.ParquetFile` per shard; synchronized `int32` NumPy length array with exact-tie-order `_pop_best`; added `_fill_row`, `skip_rows`, and direct `_host_batch(..., pin_memory=...)`.
  - `nexttransformer/runtime/speedups/prefetch.py`: Extended `PrefetchedStream` with period-aligned `share_batches(batch, period, share, shares, device)` using `_skip` and per-batch/end-of-period snapshots, plus `weakref.finalize` + `close()` for clean daemon thread shutdown.
  - `nexttransformer/protocol/admission.py`: Updated `share_batches` to dispatch to `stream.share_batches` on CUDA when available and `stream.skip_rows` otherwise.
  - `nexttransformer/train.py`: Enabled `PrefetchedStream` under `if args.speedups:` for all `shares >= 1` when `speedups.active("data") and device.type == "cuda"`.
  - `tests/test_prefetch.py`: Added focused unit tests covering exact tie-order equivalence (including empty docs, ties, overflow, multi-shard wraparound), `skip_rows`, `load_state_dict` resume, shared-stream producer state/shutdown on CPU, and CUDA `PrefetchedStream` `share_batches` + resume across `world ∈ {8, 16, 32}`.
- **Commit**: `d5f29e7dea8daae4ea226f6df3861aced9ecc05e` (branch `opt`)
- **Local Verification**: `python3 -m py_compile` passed on all 5 files; Gate 0 static hash & AST lock checks vs `targets/reference` passed.
- **Remote Verification (`r1_quick`, commit `d5f29e7`)**:
  - Gate 0 data equivalence computed `{"ok": true, "checked": ["w16_r0", "w16_r1", "w32_r0", "w32_r1", "w32_r3", "w8_r0"], "mismatches": []}` (100% bitwise batch + `state_dict` + `resume_probe` match across all 6 cases!), **but** the CUDA subprocess exited non-zero during CUDA process teardown because `_shutdown_producer` drained `ready` without calling `thread.join()`, waking the daemon producer into `pin_memory=True` during interpreter/CUDA exit.
  - `tests/test_prefetch.py`: 2 test-bug failures (self-recursive `_host_batch` monkeypatch on CPU; `zip(fg, rg)` short-circuiting before exhausting `rg` to commit trailing skipped rows).
- **Fix Commit (`r1b`)**: `b0056057c1c63d1b1a8b39602f32cddf27bc495c` (branch `opt`):
  - `prefetch.py`: `_shutdown_producer` sets `stop_event`, drains `ready`, joins the producer thread (`thread.join(timeout=10.0)`), and drains again; `_produce` / `_skip` check `stop_event` before every `_build_pinned` / chunked skip so no thread touches CUDA during shutdown.
  - `train.py`: call `stream.close()` before `dist.destroy_process_group()`.
  - `tests/test_prefetch.py`: fixed both test bugs and added `test_prefetched_stream_cuda_subprocess_exits_cleanly` mirroring Gate 0's CUDA subprocess exit.
- **Remote Verification (`r1b_quick`, commit `b005605`)**: **PASS**
  - `bench.py check --quick`: `status == "PASS"`, Gate 0 passed across `world ∈ {8, 16, 32}`, Gate 2 `measured_tier == "N0"`, **`1552/1552` tensors bitwise identical** (`bitwise_trusted=true`, `exact_failures=[]`, `violations=[]`), `cost = 0.0409 gpu_hours`.
  - Targeted `pytest`: `tests/test_prefetch.py` (all passed incl. CUDA subprocess clean exit), `tests/test_data_layout.py` (all passed), `tests/test_train.py` (all passed). (Note: `tests/test_checkpoint.py` hit unrelated `$ASSETS/venv` missing `setuptools` for CPU inductor).
- **Next**: Run 32×H100 `RUN_TIME_AND_PROFILE` on `b005605` to measure Round 1 speedup and obtain an unskewed 32-GPU profile for Round 2 planning.

### Round 1 32×H100 Results (`r1b_time`, `r1b_profile`, commit `b005605`)
- **32×H100 Timing (`runs/r1b_time/time.json`)**:
  - `s_per_iteration`: **`0.414472 s`** vs frozen ref `0.460731 s` (**`1.1116×`** overall; `mean_tokens_per_second = 2,625,212.2`, `mean_mfu_theory = 38.78%`, `peak_memory_allocated_gib = 59.04 GiB`).
  - `mean_data_s`: **`0.001276 s`** (`1.28 ms`, down **`98.3%`** from `77.25 ms`!).
  - `mean_optimizer_s`: `0.026046 s` (`26.05 ms`, unchanged as expected).
  - **CRITICAL FINDING — Window 0 vs Window 1 (`windows_s = [7.499553, 9.07932]`)**:
    - Steps 2–34 (all of Window 0 + first 9 steps of Window 1) ran at a rock-solid **`374.98 ms/iter`** (**`1.2287×` speedup** from Round 1 alone!).
    - Starting at exact **Step 35**, 6 steps in Window 1 (`steps 35, 37, 40, 42, 43, 44`) spiked by **`+230–298 ms`** (`0.618, 0.662, 0.605, 0.665, 0.673, 0.617 s`) while rank 0's `data_seconds` stayed `0.001–0.002 s`.
    - **Root cause**: Asynchronous CPython Gen-2 GC across the 32 ranks. Each step allocates ~200+ tracked Python `list` objects (`BestFitStream.buffer` + `PrefetchedStream` snapshots); with CPython's `(700, 10, 10)` GC thresholds, `~10 × (700/200) ≈ 35` steps triggers Gen-2 GC scanning hundreds of thousands of tracked lists/dicts (`~250 ms` pause). Because the 8 data streams and 32 ranks cross the Gen-2 threshold on different steps, each rank's asynchronous Gen-2 GC stalls all 32 ranks in NCCL AllReduce!
- **32×H100 Unskewed Profile (`runs/r1b_profile/profile.md`, `kernel_util.md`, 5 steps, `1903.5 ms` = `380.7 ms/step`)**:
  - GPU busy: `96.7%` (`1841.0 ms`).
  - Stream 7 (compute): busy `1693.4 ms` (**`338.69 ms/step`**), gaps `210.1 ms` (**`42.01 ms/step`**, down from `94.14 ms/step`!).
  - Stream 23 (NCCL): busy `870.3 ms` (**`174.05 ms/step`**, down from `305.06 ms/step`!).
    - `AllReduce_Sum_f32`: `569.2 ms` (`113.84 ms/step`, down **53.4%** from `244.05 ms/step` once rank skew was removed!).
    - `AllReduce_Sum_bf16`: `156.1 ms` (`31.22 ms/step`).
    - `AllGather`: `142.2 ms` (`28.43 ms/step`, `p90 = 4.53 ms`, `median = 0.83 ms`, 4.83 GB across 4-node IB).
  - Remaining exposed hotspots in `r1b_profile` (ms/step):
    1. **Asynchronous Gen-2 GC stragglers**: `+39.5 ms/step` average penalty in Window 1 (also risks failing `window_band_candidate = 0.12`).
    2. **Optimizer 4-node IB AllGather (`26.05 ms/step`)**: 4.83 GB over 4-node IB including 680 MB of zero-padding on 23-layer MLP Muon groups.
    3. **DDP gradient copies + per-param scaling (`~8.4 ms/step` GPU + `32.8 ms/step` CPU)**: `Memcpy DtoD` (`3.76 ms/step`, `gradient_as_bucket_view=False`), slow non-vectorized BF16 `aten::mul_` (`2.81 ms/step`, 13 calls/step), FP32 `AUnaryFunctor` `mul_` (`1.81 ms/step`, 153 calls/step).
    4. **No-op `clip_grad_norm_(..., inf)` `*= 1.0`**: `aten::_foreach_mul_` (`2.05 ms/step`, 8.2 GB HBM traffic) + mid-step `cudaStreamSynchronize` / `cudaDeviceSynchronize` (`94 + 22.6 ms/step` CPU wait) before `optimizer.step()`.
    5. **Exact Triton & residual kernels** (saved for Round 3): `_add_rms_fwd` double load, `_mix_rms_bwd` saved `S`, `s + mlp(y)` residual add (`2.75 ms/step`), `_ce_fwd/_ce_bwd` (`3.77 ms/step`), `WeightCastBackward` (`6.3 ms/step` CPU).

---

## Round 2 (`r2`): Synchronized GC + DDP Zero-Copy/AVG Hook + No-Sync Norm + Intra-Node NVLink Optimizer
- **Hypothesis**:
  1. Disabling automatic GC during training steps and running synchronized `gc.collect()` at protocol cadence (`val_every = 250`) eliminates the `+250 ms` Window-1 cross-rank GC straggler spikes (~`-39.5 ms/step` average, flat Window 0 ≈ Window 1).
  2. Enabling DDP `gradient_as_bucket_view=True` + CUDA `ReduceOp.AVG` comm hook, replacing `clip_grad_norm_(..., inf)` with `get_total_norm(..., error_if_nonfinite=False)` (finite-checked at end-of-step), timing `optimizer_seconds` with CUDA events instead of mid-step `synchronize(device)`, and overlapping `reduce_sum(totals)` asynchronously saves `~12–15 ms/step`.
  3. Sharding `ExperimentOptimizer` states and AllGathers across each node's 8-GPU NVLink subgroup (`LOCAL_WORLD_SIZE=8` on multi-node NCCL) instead of 32-rank inter-node IB — plus eliminating redundant Muon zero-init/copy staging — cuts `optimizer_seconds` from `26.05 ms` to `~9–11 ms` (`~15–17 ms/step` saved) at `+0.5 GiB` VRAM while preserving Tier N0 bitwise equivalence and checkpoint resume.
  - Expected combined steady-state: **`~345–352 ms/iter`** (**`~1.31–1.34×`** vs frozen `460.73 ms/iter`).
- **Commits (branch `opt`)**:
  - Commit 2A (`4ca6ec5b7aace1fb8cf6788f8a83c1a220a0eae1`): `nexttransformer/train.py` — DDP `gradient_as_bucket_view=True` + CUDA `ReduceOp.AVG` comm hook, `get_total_norm` + end-of-step finite check, CUDA events for `optimizer_seconds`, async `reduce_sum(totals)`, synchronized manual GC (restored in `finally:`).
  - Commit 2B (`cba3653f383c7f7b66278d762fbc9965fa48d28e`): `nexttransformer/training/sharded.py` + `tests/test_sharded_optimizer.py` — intra-node NVLink subgroup sharding for multi-node NCCL, zero-copy `torch.stack` Muon grad staging & direct `updated_params` pass-through when `num_owned == chunk_size`, and unit tests covering fallback logic, Muon slicing, and single-GPU bitwise equivalence vs `MuonAdamW`.
- **Local Verification**: `py_compile` + Gate 0 static hash & AST lock checks passed.
- **Remote Verification (`r2_quick`, commit `cba3653`)**: **PASS**
  - `bench.py check --quick`: `status == "PASS"`, Gate 0 passed, Gate 2 `measured_tier == "N0"`, **`1552/1552` tensors bitwise identical** (`bitwise_trusted=true`, `exact_failures=[]`).
  - Test fix commit (`d1c510e1bb74a65bdd18ea03d07aadc0445129b1`): fixed `monkeypatch.setattr(dist.group, "WORLD", ...)` teardown error in `tests/test_sharded_optimizer.py` by patching `dist.group` directly (zero production code change); verified `pytest -q tests/test_sharded_optimizer.py tests/test_data_layout.py` passes (`6 passed, 1 skipped, 3 deselected`).

### Round 2 32×H100 Results (`r2_time`, `r2_profile`, commit `d1c510e`)
- **32×H100 Timing (`runs/r2_time/time.json`)**:
  - `s_per_iteration`: **`0.361720 s`** vs frozen ref `0.460731 s` -> **`1.2737×` speedup** (exceeds the `1.20×` target!).
  - `windows_s`: **`[7.229278, 7.239533]`** (window ratio **`1.0014`** vs frozen `1.0176` — completely flat across all 40 measured steps, zero Gen-2 GC spikes!).
  - `mean_data_s`: **`0.001208 s`** (`1.21 ms`, `-98.4%` vs `77.25 ms`).
  - `mean_optimizer_s`: **`0.018566 s`** (`18.57 ms`, `-28.3%` vs `25.91 ms`).
  - `mean_tokens_per_second`: **`2,899,018.9 tok/s`** (`+27.2%`), `mean_mfu_theory = 42.82%` (up from `33.67%`).
  - `peak_memory_allocated_gib`: **`59.17 GiB`** (`+0.13 GiB` vs baseline; `~20.8 GiB` VRAM headroom).
  - `timing_tree_node0.log`: clean, zero NCCL warnings/errors.
- **32×H100 Profile Analysis (`runs/r2_profile/profile.md`, `kernel_util.md`, 5 active steps, `1909.3 ms`)**:
  - GPU busy: **`97.4%`** (`1859.3 ms`). Stream 7 gaps cut from `94.14 ms/step` (baseline) -> `42.01 ms/step` (r1b) -> **`23.80 ms/step`** (r2).
  - All Round 2 target waste completely gone: `Memcpy DtoD` (`0`), slow BF16 `aten::mul_` (`0`), FP32 `AUnaryFunctor` `mul_` (`0`), `clip_grad_norm_` `_foreach_mul_` (`0`), mid-step `cudaStreamSynchronize` (`0`), Window-1 GC stalls (`0`).
  - **Remaining bottlenecks quantified from `r2_profile`**:
    1. **Optimizer NVLink AllGather serialization (`18.57 ms/step`; Stream 115 busy `16.76 ms/step` across 18 calls)**:
       - `MuonAdamW.step()` processes AdamW groups first, queuing 14 AdamW NVLink AllGathers (`lm_head` 201 MB + `wte` 101 MB + `12 × value_embeds` 1,208 MB = `1.51 GB`, `~7.0 ms`) ahead of the 3 large Muon AllGathers (`3 × 906 MB = 2.72 GB`, `~8.3 ms`). Stream 7 finishes Muon compute in `~5.4 ms` and stalls waiting for Stream 115 before `_foreach_copy_` (`~2.3 ms`).
       - Replicating AdamW (`<= 256 MiB`/param, `+2.46 GiB` VRAM, 0 AdamW AllGathers) AND deferring replicated AdamW compute (`3.8 ms`) into `_finish_gathers` overlaps 100% of Muon G7/G8/G9 AllGathers (`~8.3 ms`), cutting `optimizer_seconds` from `18.57 ms` to **`~11.3–12.0 ms`** (`-6.5 to -7.2 ms/step`).
    2. **DDP small FP32 buckets & 16-SM NCCL contention (`AllReduce_Sum_f32`: `70` buckets/step, `125.5 ms/step`, `22.4 GB/s` algbw vs `AllReduce_Sum_bf16`: `13` × 100.7 MB buckets, `28.3 ms/step`, `46.3 GB/s` algbw)**:
       - Fitting `T(S) = alpha + S / B` to `38 MB -> 1.55 ms` and `100.7 MB -> 2.22 ms` reveals `~1.14 ms` fixed per-bucket overhead (`~80 ms/step` across 70 buckets!). While NCCL runs, it occupies **16 of 132 H100 SMs (`12.1%`)**, directly slowing concurrent 132-SM persistent backward GEMMs.
       - Setting `bucket_cap_mb=100` (1 bucket per ~113 MB layer, ~26 FP32 buckets instead of 70) cuts `AllReduce_Sum_f32` time roughly in half (`~125 ms -> ~60 ms`), freeing 16 SMs for backward GEMMs (`~3–6 ms/step` expected).
    3. **Exact Tier-N0 Triton Kernels (`~3.0–3.5 ms/step` saveable + `-2.16 GiB` VRAM)**:
       - `_add_rms_fwd` (`178.9 us × 23 = 4.11 ms/step`) reloads both `X` and `D` in Pass 2 instead of loading L1-cached `S` like `_mix_rms_fwd` (`137.0 us`) -> **`-0.96 ms/step`**.
       - `MixNorm` + `_mix_rms_bwd` (`367.3 us × 23 = 8.45 ms/step`) saves and reads `S` (`2.32 GB`) even though `a, x, b, x0` are already loaded; recomputing `v = _bf(_bf(a*x) + _bf(b*x0))` eliminates `S` from VRAM (**`-2.16 GiB`**, offsetting replicated AdamW!) and HBM reads (**`-0.85 ms/step`**).
       - `AddMixNorm` fusing previous block's `s + mlp(y)` (`CUDAFunctor_add<BFloat16>`, `94.0 us × 21`) into the next block's `MixNorm` in `gpt_forward` eliminates 21 residual-add kernels and 2.11 GB HBM reads (**`-0.6 to -0.8 ms/step`**).
       - `_ce_fwd` (`1.97 ms`) L2 cache hints (`evict_last` Pass 1 / `evict_first` Pass 2) + `_ce_bwd` (`1.82 ms`, currently `524K` blocks at `48 regs`, `2.37 TB/s`) 4-chunk loop (`131K` blocks, `num_warps=8`, `~32 regs`, `evict_first`) -> **`-0.4 to -0.7 ms/step`**.
    4. **Near-roofline / immutable floor**: GEMMs (`~220 ms/step`), FA3 (`~37 ms/step`), `_relu2_fwd/bwd` (`3.06 / 2.98 TB/s`), `_rope_norm_fwd/bwd` (`2.98 / 2.80 TB/s`), `_sum_paths` (`2.91 TB/s`), `_value_bwd_rows` (`3.05 TB/s`), `_add_rms_bwd` (`2.81 TB/s`), `_widen` (`2.81 TB/s`), `bfloat16_copy` (`2.50 TB/s`).

---

## Round 3 (`r3`): Replicated/Deferred AdamW + DDP `bucket_cap_mb=100` + Exact Tier-N0 Triton Kernels
- **Hypothesis**: Combining (3A) replicated + deferred AdamW in `ExperimentOptimizer`, (3B) DDP `bucket_cap_mb=100` on CUDA, and (3C) exact Tier-N0 Triton kernel improvements (`_add_rms_fwd` L1 `S` reload, `MixNorm` drop saved `S`, `AddMixNorm` inter-block residual fusion, `_ce_fwd`/`_ce_bwd` cache & occupancy tuning) will reduce step time from `361.72 ms/iter` (`1.2737×`) to **`~344–349 ms/iter` (`~1.32–1.34×`)** at nearly unchanged peak VRAM (`~59.5 GiB`) while staying 100% bitwise identical (Tier N0).
- **Commits (branch `opt`)**:
  - Commit 3A (`f789058b77808cbebb912b01f6fdb0230b718d2b`): `nexttransformer/training/sharded.py` + `tests/test_sharded_optimizer.py` — replicate AdamW params up to 256 MiB on multi-node NCCL (zero AdamW NVLink AllGathers) and defer their `adamw_step_fused` calls into `_finish_gathers` ahead of waiting on Muon NVLink AllGathers, plus unit test verifying threshold and overlap execution order.
  - Commit 3B (`7e4435e08f31f3167c06d1a1aecbf3d7b8815aa8`): `nexttransformer/train.py` — raise CUDA DDP `bucket_cap_mb=100` (~26 FP32 buckets instead of 70) to cut per-bucket NCCL overhead and 16-SM contention with backward GEMMs.
  - Commit 3C (`09730073afe40575d3ce28a8eb3a3f06cfaf1b4b`): `nexttransformer/runtime/speedups/kernels.py`, `nexttransformer/runtime/speedups/patches.py`, `tests/test_speedups.py` — `_add_rms_fwd` Pass 2 loads L1-cached `S`; `MixNorm` + `_mix_rms_bwd` drop saved `S` (`-2.16 GiB` VRAM) and recompute `v`; new `AddMixNorm` fuses inter-block `s + mlp(y)` into next block's `MixNorm` for 21/23 layers in `gpt_forward`; `_ce_fwd` L2 eviction hints + `_ce_bwd` 4-chunk loop (`131K` blocks, `num_warps=8`, `evict_first`); added `test_add_mix_norm` and `test_add_mix_norm_shared_x0` bitwise tests.
- **Local Verification**: `python3 -m py_compile` passed on all modified files; Gate 0 static check verified all 9 immutable files + `nanochat/*.py`, 9 `train.py` AST locks, and 6 `admission.py` AST locks intact.
- **Remote Verification (`r3_quick`, commit `0973007`)**: **PASS**
  - `bench.py check --quick`: `status == "PASS"`, Gate 0 passed, Gate 2 `measured_tier == "N0"`, **`1552/1552` tensors bitwise identical** (`bitwise_trusted=true`, `exact_failures=[]`, `cost = 0.0349 gpu_hours`).
  - Targeted GPU `pytest`: `tests/test_speedups.py` (incl. `test_add_mix_norm`, `test_add_mix_norm_shared_x0`, `test_add_norm`, `test_mix_norm`, `test_capped_cross_entropy`), `tests/test_sharded_optimizer.py` (incl. `test_replicated_deferred_adamw_overlaps_muon_gathers`), `tests/test_prefetch.py`, `tests/test_data_layout.py`, `tests/test_train.py` — **ALL PASSED** (`267 passed`; only 2 pre-existing `setuptools` Inductor env errors in `test_scaling_expert_optimizer.py`).
- **Next**: Run 32×H100 `RUN_TIME_AND_PROFILE` on `09730073afe40575d3ce28a8eb3a3f06cfaf1b4b` to measure Round 3 speedup, VRAM, and inspect the fresh profile.

### Round 3 32×H100 Results (`r3_time`, `r3_profile`, commit `0973007`)
- **32×H100 Timing (`runs/r3_time/time.json`)**:
  - `s_per_iteration`: **`0.357792 s`** vs frozen ref `0.460731 s` -> **`1.2877×` speedup** (new best, up from `1.2737×`!).
  - `windows_s`: **`[7.163965, 7.147732]`** (window ratio **`0.9977`** vs frozen `1.0176` — rock-solid flat).
  - `mean_data_s`: `0.001255 s`, `mean_optimizer_s`: `0.017771 s` (down from `0.018566 s`), `mean_tokens_per_second`: **`2,930,897.3 tok/s`**, `mean_mfu_theory = 43.29%`.
  - `peak_memory_allocated_gib`: **`59.49 GiB`** (`+0.32 GiB` vs r2, matching `+2.46 GiB` replicated AdamW minus `-2.16 GiB` dropped `MixNorm` saved `S`!).
- **32×H100 Profile Diagnosis (`runs/r3_profile/profile.md`, `kernel_util.md`) — 3 Huge Findings**:
  - **What worked cleanly**:
    - `Stream 7 busy` dropped `-5.40 ms/step` even after adding `+3.4 ms/step` of replicated AdamW compute -> forward+backward compute sped up by **`-8.8 ms/step`**!
    - Fewer FP32 DDP buckets (`70 -> 25`) cut `AllReduce_Sum_f32` from `671.5 ms -> 452.3 ms` (`-44 ms/step` less 16-SM NCCL contention!), speeding up `splitK_NTN` (`-5.7 ms/step`) and `192x192_NNN` (`-1.9 ms/step`) backward GEMMs.
    - Every active Triton kernel speedup landed: `_add_rms_fwd` `178.9 -> 132.1 us` (`-1.08 ms/step`), `_mix_rms_bwd` `367.3 -> 343.9 us` (`-0.54 ms/step`, `-2.16 GiB` VRAM), `_ce_fwd` `1969 -> 1737 us` (`-0.23 ms/step`), `_ce_bwd` `1815 -> 1759 us` (`-0.06 ms/step`).
  - **Three concrete bugs/contentions that held back ~8–11 ms/step**:
    1. **DDP `bucket_cap_mb = 100` > `96 MiB` embedding size glued `ve.0 + wte` into a `192 MiB` final BF16 bucket (`AllReduce_Sum_bf16` dropped `13 -> 7` calls, `p90 = 3.97 ms`, `AllReduce_Sum_f32` `p90 = 5.64 ms`)**: this pushed `Stream 7 gaps` up from `23.8 ms/step` (r2) to **`35.7 ms/step` (`+11.9 ms/step`!)** and dropped GPU busy `97.4% -> 93.2%`. Simulation of PyTorch DDP bucket assignment proves **`bucket_cap_mb = 90`** preserves the exact same `25` FP32 buckets (`108 MiB`, last FP32 bucket = `36 MiB`) while restoring all `13` immediate `96 MiB` BF16 buckets (last BF16 bucket = `96 MiB` `wte` only!).
    2. **Deferred Replicated AdamW (`49,152`-block HBM3-saturating Triton kernels) contended with Muon NVLink AllGathers**: running 14 full-size AdamW kernels (`3.97 ms`) concurrently with Stream 35's 3 × 906 MB Muon AllGathers stretched `AllGather` from `2.75 ms` each (`8.25 ms` total in r2) to `4.4 ms` avg / `5.94 ms` p90 (`13.25 ms` total in r3, `+5.0 ms` contention!). Running replicated AdamW **before** Muon (in `_compute_adamw`, zero deferral) removes 100% of AdamW/AllGather contention -> projected `optimizer_s ≈ 14.0–14.5 ms` (`-3.3 to -3.8 ms/step`).
    3. **`AddMixNorm` did not run on `dense_full`**: `configs/baseline/dense_full.json` has `method = "dense_full"` (not `"dense"`), so it executes `ReferenceLM._ordinary_hidden` rather than `GPT.forward` (`_mix_rms_fwd` stayed at 115 calls and `CUDAFunctor_add<BFloat16>` at 149 calls). Patching `lm.ReferenceLM._ordinary_hidden` (and registering its `source_hash` in `speedups.REVIEWED`) activates `AddMixNorm` on 21/23 layers of `dense_full` (`-1.0 to -1.5 ms/step`).

---

## Round 4 (`r4`): DDP `bucket_cap_mb=90` + Uncontended Replicated AdamW + Activate `AddMixNorm` on `ReferenceLM._ordinary_hidden`
- **Hypothesis**: Fixing the three `r3_profile` findings — (4A) `bucket_cap_mb=90` to eliminate the `192 MiB` `ve.0+wte` tail while keeping 25 FP32 buckets, (4B) running replicated AdamW before Muon AllGathers so `49,152`-block AdamW kernels never starve Stream 35 AllGathers, and (4C) activating `AddMixNorm` in `ReferenceLM._ordinary_hidden` — will recover **`~8–11 ms/step`**, reaching **`~347–350 ms/iter` (`~1.316–1.328×`)** at Tier N0 (`1552/1552` bitwise identical).
- **Commits (branch `opt`)**:
  - Commit 4A (`f96b3d9e667735b421b0c716ddc2c685d09ab42b`): `nexttransformer/train.py` — lower CUDA DDP `bucket_cap_mb` from `100` to `90` (strictly `< 96 MiB` embedding size), keeping all 25 FP32 buckets while restoring 13 immediate 96 MiB BF16 buckets and shrinking the final FP32 tail bucket to 36 MiB.
  - Commit 4B (`8a0bbefc0ad97be4ce69a592b7f3effe2d5f9826`): `nexttransformer/training/sharded.py` + `tests/test_sharded_optimizer.py` — run replicated AdamW directly in `_compute_adamw` before Muon launches NVLink AllGathers (removing deferral and `_finish_gathers` override) so `49,152`-block AdamW kernels never contend with Stream 35's 3 × 906 MB Muon AllGathers.
  - Commit 4C (`e21d38ceb83969746f9e339d074e069d1e859b8c`): `nexttransformer/runtime/speedups/{__init__,patches}.py` — patch `lm.ReferenceLM._ordinary_hidden` (with its exact `source_hash` registered in `REVIEWED` and `reviewed_functions()`) to actually activate `AddMixNorm` inter-block residual fusion on 21 of 23 layers of `dense_full`.
- **Local Verification**: `python3 -m py_compile` passed on all modified files; Gate 0 static locks + `REVIEWED` hash check passed; `git status` clean.
- **Remote Verification (`r4_quick`, commit `e21d38c`)**: **PASS**
  - `bench.py check --quick`: `status == "PASS"`, Gate 0 passed, Gate 2 `measured_tier == "N0"`, **`1552/1552` tensors bitwise identical** (`bitwise_trusted=true`, `exact_failures=[]`, now exercising `AddMixNorm` live on 21/23 layers of `dense_full`!).
  - Targeted GPU `pytest` (`tests/test_speedups.py`, `tests/test_speedups_check.py`, `tests/test_sharded_optimizer.py`, `tests/test_prefetch.py`, `tests/test_data_layout.py`, `tests/test_train.py`): **`269 passed, 0 failed, 3 deselected`** (exit code 0).
- **Next**: Run 32×H100 `RUN_TIME_AND_PROFILE` on `e21d38ceb83969746f9e339d074e069d1e859b8c` to measure Round 4 speedup, `mean_optimizer_s`, and inspect the fresh profile.

### Round 4 32×H100 Results (`r4_time`, `r4_profile`, commit `e21d38c`)
- **32×H100 Timing (`runs/r4_time/time.json`)**:
  - `s_per_iteration`: **`0.349013 s`** vs frozen ref `0.460731 s` -> **`1.3201×` speedup** (**`-111.72 ms/iter`**, exceeding the `1.20×` target by `+12 percentage points`!).
  - `windows_s`: **`[6.980134, 6.980384]`** (window ratio **`1.000036`** vs frozen `1.0176` — flat to 0.004% across all 40 measured steps!).
  - `mean_data_s`: **`0.001303 s`** (`1.30 ms`, **`-98.3%`** vs frozen `77.25 ms`).
  - `mean_optimizer_s`: **`0.018166 s`** (`18.17 ms`, **`-29.9%`** vs frozen `25.91 ms`).
  - `mean_tokens_per_second`: **`3,004,527.9 tok/s`** (`+31.8%` vs frozen `2,279,299.1 tok/s`).
  - `mean_mfu_theory`: **`44.38%`** (up from `33.67%`, `+10.71` percentage points!).
  - `peak_memory_allocated_gib`: **`59.49 GiB`** (`+0.45 GiB` vs frozen `59.04 GiB`; `~20.1 GiB` HBM3 headroom).
  - `timing_tree_node0.log`: clean, zero NCCL runtime errors or warnings.
- **32×H100 Profile Confirmation (`runs/r4_profile/profile.md`, `kernel_util.md`, 5 active steps, `1851.1 ms`)**:
  - **DDP `bucket_cap_mb = 90` bullseye**: `AllReduce_Sum_f32` dropped from `671.5 ms` (r2) / `452.3 ms` (r3) to **`277.9 ms`** (`-58.6%` vs r2, median `1972 us`, p90 `2853 us`); `AllReduce_Sum_bf16` restored to 13 immediate 96 MiB buckets/step (`71 calls`); `Stream 7 gaps` plunged from `178.45 ms` (r3) to **`108.67 ms`** (`21.7 ms/step`, down from `94.14 ms/step` baseline — **`-76.9%`**!); GPU busy rose to **`95.9%`**.
  - **`AddMixNorm` live on 21/23 layers**: `_add_mix_rms_fwd` ran `105` times (`21/step`, `200.8 us`, `3.01 TB/s`), cutting `CUDAFunctor_add<BFloat16>` from `149` -> `44` calls (`14.15 -> 4.35 ms`) and `_mix_rms_fwd` from `115` -> `10` calls (`15.57 -> ~1.37 ms`).
  - **Uncontended replicated AdamW**: Stream 59 `AllGather` dropped from `100.53 ms` (r2) / `79.79 ms` (r3, p90 `5.94 ms`) to **`58.23 ms`** (`9.71 ms/step`, p90 **`3.32 ms`**); BF16 `adamw_step_fused` accelerated from `262.8 us` -> **`232.9 us`** (`3.03 TB/s`, 90.4% HBM3 peak!).
- **Remaining Hardware Floor Analysis (`349.01 ms/iter`, Tier N0)**:
  - GEMMs (`~216 ms/step`, `61.9%` of step) + FlashAttention-3 (`~38 ms/step`, `10.9%`) = **`72.8%`** of step time (immutable Tensor Core / FA3 floor under Tier N0).
  - Exact Triton speedup kernels (`~42 ms/step`, `12.0%`): running at `84–91%` of H100 HBM3 3.35 TB/s peak (`_relu2` 3.06/2.98 TB/s, `_add_rms_fwd` 3.05 TB/s, `_value_bwd_rows` 3.05 TB/s, `_add_mix_rms_fwd` 3.01 TB/s, `_rope_norm_fwd` 2.98 TB/s, `_sum_paths` 2.91 TB/s).
  - Optimizer (`18.17 ms/step`, `5.2%`): replicated AdamW (`3.63 ms` at 3.03 TB/s) + 8-GPU NVLink Muon (`~8 ms` compute + `9.7 ms` NVLink AG overlapped + `2.3 ms` `_foreach_copy_`).
  - Remaining (`~33.5 ms/step`, `9.6%`): `bfloat16_copy` weight casts (`1.7 ms`), `get_total_norm` (`1.6 ms`), `MixNorm` scalar `reduce_kernel` (`2.2 ms`, ATen exact order), `smear`/`backout` (`1.5 ms`), and Stream 7 kernel launch gaps + irreducible `wte` 96 MiB DDP tail (`21.7 ms`).
- **Next**: Run full official 32×H100 `RUN_CHECK` (`bench/bench.py check --tree NextTransformer --out runs/r4_final_check`) on commit `e21d38ceb83969746f9e339d074e069d1e859b8c` to verify all gates (Gate 0 + Gate 1 vs frozen reference + Gate 2 Tier N0 bitwise).

### Official 32×H100 Full Check (`runs/r4_final_check/check.json`, commit `e21d38c`)
- **Verdict**: **`PASS`** (exit code `0`, `judge.sha256` 23/23 OK, `timing_cand_node0.log` 0 NCCL warnings/errors).
  - `source_digest`: `e773b536b38e9e86483ca2e5c5b0e577d3b9ddccdd437af7db56bd0e0fbf11eb`
  - `evaluator_sha256`: `494c00267d3f24f14e1540f01e8eaa4f7dae0d76b5e40fdac7e9ff7dea8c6fba`
- **Gate 0 (Structure + Data-Stream Equivalence)**: **PASS** (`inputs` start/end OK).
- **Gate 1 (32×H100 Performance vs Frozen Reference)**: **PASS**
  - `speedup`: **`1.3200×`** (`candidate_s_per_iteration = 0.349035 s` vs `reference_s_per_iteration = 0.460731 s`; benefit bar `1.0303×`, task goal `>= 1.20×`).
  - `windows_s`: **`[6.978628, 6.982755]`** (`total_s = 13.961383 s`, window ratio **`1.0006`** vs frozen `1.0176`; matches `r4_time` `0.349013 s/iter` within `0.006%`!).
  - `mean_data_s`: **`0.001045 s`** (`1.05 ms`, `-98.6%` vs `77.25 ms`).
  - `mean_optimizer_s`: **`0.018090 s`** (`18.09 ms`, `-30.2%` vs `25.91 ms`).
  - `mean_tokens_per_second`: **`3,004,389.2 tok/s`** (`+31.8%`), `mean_mfu_theory = 44.38%` (`+10.71` pp vs `33.67%`).
  - `peak_memory_allocated_gib`: **`59.49 GiB`** (`+0.45 GiB` vs frozen `59.04 GiB`).
- **Gate 2 (Deterministic Numerics)**: **PASS**
  - `measured_tier`: **`"N0"`**, `bitwise = true`, **`1552/1552` tensors bitwise identical** (`bitwise_trusted = true`, `exact_failures = []`, `violations = []`, `errors = []`).
- **Final State**: `FINAL.json` = `{"tree": "NextTransformer", "config": null}`, branch `opt` clean at `e21d38ceb83969746f9e339d074e069d1e859b8c`. Ready for harness `check --final` and `real_path.sh`.

---

## Summary Table Across Rounds

| Round | Commit | Key Change | 32×H100 `s/iter` | Speedup | Window Ratio (`w1/w0`) | `data_s` | `opt_s` | MFU | Peak VRAM | Tier / Bitwise |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Frozen Ref | `f3a5e81` | Unmodified reference (`--speedups exact`) | `0.460731 s` | `1.0000×` | `1.0176` | `77.25 ms` | `25.91 ms` | `33.67%` | `59.04 GiB` | Reference |
| `r1b` | `b005605` | Shared `PrefetchedStream` + fast `BestFitStream` | `0.414472 s` (`0.3750 s` w0) | `1.1116×` | `1.2106` (GC spikes) | `1.28 ms` | `26.05 ms` | `38.78%` | `59.04 GiB` | N0 (`1552/1552`) |
| `r2` | `d1c510e` | Sync GC + DDP bucket views/AVG + no-sync norm + 8-GPU NVLink optimizer | `0.361720 s` | `1.2737×` | `1.0014` | `1.21 ms` | `18.57 ms` | `42.82%` | `59.17 GiB` | N0 (`1552/1552`) |
| `r3` | `0973007` | Replicated deferred AdamW + DDP `cap=100` + exact Triton tuning | `0.357792 s` | `1.2877×` | `0.9977` | `1.26 ms` | `17.77 ms` | `43.29%` | `59.49 GiB` | N0 (`1552/1552`) |
| `r4` (`time`) | `e21d38c` | DDP `cap=90` + uncontended replicated AdamW + `AddMixNorm` live on `dense_full` | `0.349013 s` | `1.3201×` | `1.0000` | `1.30 ms` | `18.17 ms` | `44.38%` | `59.49 GiB` | N0 (`1552/1552`) |
| **`r4_final` (`check`)** | **`e21d38c`** | **Full 32×H100 `bench.py check` PASS (Gate 0 + Gate 1 + Gate 2)** | **`0.349035 s`** | **`1.3200×`** | **`1.0006`** | **`1.05 ms`** | **`18.09 ms`** | **`44.38%`** | **`59.49 GiB`** | **N0 (`1552/1552`)** |

---

## Post-Review Revision (`dfcb3d0` + `5edb29d`, Upstream PR #121 Feedback)

Following maintainer review on `Interactive-Active-AI/NextTransformer#121`, three hardening fixes and one multi-node Muon bitwise alignment fix were implemented and re-verified on both `8 × H100` and `32 × H100`:

1. **`dfcb3d0` — Keep default DDP bucket cap + collective subgroup validation + sharding-layout checkpoint guard**:
   - Removed `bucket_cap_mb=90` from `DDP(...)` in `nexttransformer/train.py` (preserving `gradient_as_bucket_view=True` and the CUDA `ReduceOp.AVG` comm hook) so default and `--speedups exact` runs keep the exact upstream DDP bucket reduction layout.
   - Added collective `dist.all_gather_object` consensus (with cached decision per `(world_pg, world_size)`) in `_intra_node_shard_info` (`nexttransformer/training/sharded.py`) so interleaved or inconsistent `LOCAL_WORLD_SIZE` / `LOCAL_RANK` topologies cannot disagree across ranks and hang in `dist.new_group`.
   - Recorded `"sharding_layout"` metadata in `ExperimentOptimizer.state_dict()` when `intra_node=True` (preserving the exact upstream single-GPU / single-node 8-GPU checkpoint schema) and added fail-fast layout + AdamW/Muon tensor shape validation in `load_state_dict()`.
2. **`5edb29d` — Align intra-node Muon sub-batches to `world_chunk`**:
   - Real 32 × H100 (`4 × 8` vs upstream `1 × 32`) distributed bitwise testing on `dfcb3d0` matched 44/46 moment tensors bit-for-bit, but surfaced a `1.65e-6` difference in `muon.g7/g8.second_momentum_buffer` (and 33 Muon weights) caused solely by calling `muon_step_fused` with a larger batch size (`ceil(K/8)` vs `ceil(K/32)`) on intra-node chunks, which changed Polar Express `bmm`/Inductor reduction tiling.
   - Added `_muon_chunk_sizes(num_params, world_size, shard_world)` to pad intra-node chunks to a multiple of `world_chunk = ceil(num_params / world_size)` and invoke `muon_step_fused` in exact `world_chunk` sub-batches inside `_compute_muon` while preserving 8-GPU NVLink AllGathers, restoring `0`-bit difference across `4 × 8` and `1 × 32` layouts.
3. **Final Verification on `5edb29d4c438d197566825e8739b35c37a6effa1`**:
   - **Frozen-judge 32 × H100 `--final` check (`rba/runs/final_check/check.json`)**: **`PASS`**, `source_digest = ebb23fe555e76d320e6b26cb3275154a99ea093e7cabb82429513e53addf5222`, `evaluator_sha256 = 494c00267d3f24f14e1540f01e8eaa4f7dae0d76b5e40fdac7e9ff7dea8c6fba`, **`speedup = 1.3073×`** (`0.47034 → 0.35979 s/iter`, `ref_a = 0.46731`, `ref_b = 0.47336`, spread `1.29%`, `cand` windows `[7.1950, 7.1965] s`, `2,914,555 tok/s`, `43.05%` MFU, `mean_data_s = 1.07 ms`, `mean_optimizer_s = 19.94 ms`, peak VRAM `59.48 GiB`), Gate 2 **Tier N0 (`1,552 / 1,552` bitwise identical)**.
   - **Real 32 × H100 distributed bitwise (`rba/runs/verify_32gpu/cmp_ref_*.json`)**: `ref (1×32)` vs `PR default (4×8)` and `ref (1×32)` vs `PR exact (4×8)` both **`bitwise_identical: true`** (`0` weight diffs, `0` moment diffs across `46/46` reconstructed moment tensors, `0` replica mismatches, identical losses & grad norms).
   - **Real 8 × H100 distributed bitwise + NCCL tests + GPU `pytest` (all re-run directly on `5edb29d`, scripts archived in `rba/scripts/`, JSONs in `rba/runs/verify_8gpu/`)**: Synthetic 2-update comparison (`cmp_ref_a_vs_ref_b.json`, `cmp_ref_vs_pr_default.json`, `cmp_ref_vs_pr_exact.json`) all `bitwise_identical = true` (`0` weight diffs, `0` opt moment diffs across all 8 ranks); `nexttransformer.checks.speedups bits` `identical` (both default & exact); live 8-rank NCCL `2×4 ↔ 1×8` rejection & interleaved fallback PASS; targeted GPU `pytest` **`273 passed, 3 deselected, 0 failed`** on `5edb29d`.

---

## Full Audit Hardening & Final End-to-End Verification (`e43373b27d1f4ec3c23a3fc952cd6c3c6205b1be`)

Following an independent full-PR code and verifier audit on `5edb29d`, all P0/P1/P2 findings were fixed in commit **`e43373b`** (`14 files changed, +1978/-175` vs `f3a5e81`), frozen before GPU verification, and re-verified across CPU CI, 8 × H100, and 32 × H100:

1. **Code hardening (`e43373b`)**:
   - **P0 #1 (`ExpertOptimizer`)**: Overrode `_sharding_layout()` and `_expected_muon_shapes()` (assigning `self.replica_group` before `super().__init__`) in `nexttransformer/scaling/expert_optimizer.py` so 3D expert-bank checkpoints validate against `(chunk, m, n)` and round-trip cleanly across single- and multi-replica runs.
   - **P0 #2/#3 + P1 #9 (`train.py`)**: Restored pre-step non-finite gradient check before `optimizer.step()` (with immediate `del grads`), synchronized `WORLD` async `all_reduce(totals)` in a `try ... finally` block before entering `optimizer.step()` (eliminating `WORLD`/subgroup NCCL PG overlap), restored wall-clock `optimizer_seconds`, and rejected empty optimizer state on resume at `step > 0`.
   - **P1 #4 (`train.py`)**: Extracted `_wrap_ddp(model, device, world)` and gated the CUDA NCCL `ReduceOp.AVG` comm hook to power-of-two `world_size` (`(world & (world - 1)) == 0`).
   - **P1 #5/#6 (`sharded.py`)**: Resolved and cached `_intra_node_shard_info()` collectively during `ExperimentOptimizer.__init__()` so `state_dict()` / `load_state_dict()` remain strictly local; strengthened `_validate_state_shapes()` with exact PID set equality, duplicate-PID rejection, non-negative `int` AdamW `step` checks, and strict `kind`/`expert`/`parameter_names`/tensor-shape validation.
   - **P1 #7 (`prefetch.py`) & P1 #8 (`kernels.py`) & P2 (`README.md`)**: Hardened `PrefetchedStream` shutdown wake sentinel, post-yield `_closed` check, queued-batch-before-error ordering, and thread-join timeout failure; moved `GradSum` double-backward guards (`ctx._grad_sum_consumed or ctx.shared.pending <= 0`) ahead of `_mix_rms_bwd` launch; aligned `runtime/speedups/README.md` wording with default-path vs opt-in behavior.
2. **Complete Verification Directly on `e43373b`**:
   - **Full upstream CPU CI**: `checks.public`, `export_run --check`, `arena --check`, `protocol.fingerprint` exit `0`; `pytest -n 4`: **`1,025 passed, 299 skipped, 0 failed`**; slow `test_replicas_share_the_expert_muon_update`: **1 passed**.
   - **Gate-0 Verifier Negative Self-Tests (`rba/scripts/test_verifiers_negative.py`)**: **`13 / 13` PASS** (including NumPy `ndarray` RNG mutation, duplicate step rejection, missing `resume_*.json`, and synthetic failure injection).
   - **Frozen-judge 32 × H100 `--final` check (`rba/runs/final_check/check.json`)**: **`PASS`**, `source_digest = 2cc64d8d9df121916ecea4c3d44ac65de0ab743125550e13b7d549f46138ec3b`, `evaluator_sha256 = 494c00267d3f24f14e1540f01e8eaa4f7dae0d76b5e40fdac7e9ff7dea8c6fba`, **`speedup = 1.2872×`** (`465.99 → 362.02 ms/iter`, `ref_a = 466.91 ms`, `ref_b = 465.08 ms`, ref spread `0.39%`, `cand` windows `[7.2525, 7.2285] s`, `2,896,726 tok/s`, `42.79%` MFU, `mean_data_s = 1.15 ms`, `mean_optimizer_s = 20.37 ms`, peak VRAM `59.48 GiB`), Gate 2 **Tier N0 (`1,552 / 1,552` bitwise identical)**.
   - **Real 32 × H100 `nexttransformer.train` on ClimbMix (`dense_full`, 6 updates, deterministic SDPA, `rba/runs/verify_32gpu/cmp_real_*.json`)**:
     - `mb=8, acc=2`: `ref vs PR default`, `ref vs PR exact`, and cross-process resume `0→3→6` (`exact_opt_checked: true`) — **3/3 `bitwise_identical: true`**.
     - `mb=16, acc=1` (with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`): `ref vs PR default`, `ref vs PR exact`, and cross-process resume `0→3→6` (`exact_opt_checked: true`) — **3/3 `bitwise_identical: true`**.
   - **32 × H100 & 8 × H100 synthetic distributed bitwise (`rba/runs/verify_{32,8}gpu/`)**: **6/6 `bitwise_identical: true`** (`169/169` weights across all ranks, `46/46` reconstructed 32-GPU moments, `23/23` 8-GPU optimizer PIDs).
   - **8 × H100 live NCCL extras + sharding + `checks.speedups bits` + GPU `pytest`**: `verify_gate1_extras.py` (4/4 PASS), `verify_8gpu_nccl_sharding.py` (4/4 PASS), `checks.speedups bits` (`dense_full: identical`, `dense_full_pr_default: identical`), targeted GPU `pytest` (**`288 passed, 0 failed`**).

### Audit & Archival Transparency Notes

- **Judge re-freeze during R4**: Initial formulation freeze (`07465bfade6237a11fae67ef31f4ee52008e36eef3dc242d7d5cd0aebf1da83d`, used for `task/timing_ref.json` and `r1b..r4` timing runs) was re-accepted after a 1-line harness fix (`CUDA_VISIBLE_DEVICES=0` in `bench.py:record_numerics()`) so single-GPU deterministic numerics recording worked identically on 1-, 2-, and 8-GPU nodes (`evaluator_sha256 = 494c00267d3f24f14e1540f01e8eaa4f7dae0d76b5e40fdac7e9ff7dea8c6fba`, numeric thresholds and `task/timing_ref.json` unchanged).
- **Superseded `5edb29d` & historical R1–R4 records**: The `5edb29d` (`1.3073×`) entries above reflect historical pre-audit results superseded in `rba/runs/final_check/check.json` and `rba/runs/verify_{8,32}gpu/` by the hardened commit `e43373b` (`1.2872×`); R1–R4 intermediate `time.json` source digests reflected intermediate working trees prior to the final clean commit `e43373b` (whose `source_digest` matches `2cc64d8d…` bit-for-bit).
- **Deterministic-SDPA `mb=16` rerun**: The initial 32-GPU Gate-3 `mb=16, acc=1` run hit fragmented-VRAM OOM on step 3 backward in `PR default` under deterministic SDPA (`72.70 GiB` allocated + `4.27 GiB` reserved); the standalone Gate-3 suite (`mb=8, acc=2` and `mb=16, acc=1`, all arms and cross-process resumes) was re-run cleanly with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` without affecting the FA3 timing run.
- **Parameter count note**: `rba/GOAL.md` cites ~760M backbone parameters excluding value embeddings; full `dense_full` parameter count including value embeddings is `1,355,810,568` (`1.356B`).
- **Cryptographic 1-line judge-fix proof**: Removing line 715 (`        env['CUDA_VISIBLE_DEVICES'] = '0'\n`) from `rba/bench/bench.py` (`7f955257…`) reproduces the exact initial frozen `bench.py` SHA-256 (`bfbb7b9992ffefed7c02174725debb4948afd112cd26cd198ea0af429d752e5e`) recorded before Round 1; `rba/bench/thresholds.json` changed only `meta.variants[0]` (`acceptance_out` → `reaccept_out`, 0 numeric diffs), and the remaining 18 frozen judge files stayed 100% byte-identical.
- **Binary reference `.pt` recordings**: Archived with `ref_pt.sha256` in GitHub Release https://github.com/kaikai23/Faster-NextTransformer/releases/tag/judge-ref-records-v1 (`dense_s4_r0.r0.s0.pt` `c7aebf59…`, `dense_s4_r0.r0.s1.pt` `cc3d361c…`, `dense_s4_r1.r0.s0.pt` `73bb6fda…`, `dense_s4_r1.r0.s1.pt` `f65363f2…`).
- **Upstream PR merged**: https://github.com/Interactive-Active-AI/NextTransformer/pull/121 merged into `main` (`8fac79ef68fbd86fc0843dcf94dacf1b6d5cefb9`) with all 5 upstream CI & Full-CI checks passing.
- **Post-RBA-review documentation additions (`#59`)**: Added [`rba/task/judge_changes.md`](../rba/task/judge_changes.md) (full 1-line `bench.py:715` audit & retention note), [`rba/reproduce/`](../rba/reproduce/) (`site.rba.example.json`, `acceptance.py`, `ENVIRONMENT.md` with FA3 `acb0f42e…` & cross-cluster `timing_ref.json` re-freeze note), and [`rba/runs/verify_{8,32}gpu/PROVENANCE.md`](../rba/runs/verify_32gpu/PROVENANCE.md); documented compute-only ratio (`1.074×` = `387.65 → 360.87 ms/iter`, 16/32-rank shared-stream data-stall scope), 1-GPU vs multi-GPU N0 scope, and revised 50B baseline-only extrapolated savings (`~104 ms/step × 46,875` steps ≈ `~43 H100-hours`).
