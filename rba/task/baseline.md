# 32xH100 Reference Baseline & Profile

## Environment & Hardware
- Cluster: SII train132 pool (H100 80GB cuda13.2, pytorch:25.06-py3, job `liuyifei-rba-base-32gpu-train132`)
- Hardware: `32` GPUs (`4 nodes x 8 NVIDIA H100 80GB HBM3`), `compute_dtype=torch.bfloat16`
- Protocol: `mb=16`, `acc=1`, `eval_batch=16`, `native_attention=fa3`, `speedups=exact`
- Timing protocol: `5` warmup steps + `2 x 20` measured steps (`45` total steps per run)
- Model hash: `2952c26c3e3d133acc8b703c624eb64c48c1128d5cf9e1b9cbdc221704a96067`
- Protocol hash: `f8cd1b56fe75a6cf1fcc76aaa9ddd15c0ed054268071b67739a677476fd291dc`

## Timing Baseline (`task/timing_ref.json`)
- Mean `s_per_iteration`: **`0.460731 s`** (`total_s = 18.429217 s`, windows `[9.134196, 9.295021]`)
- Mean `tokens_per_second`: **`2,279,299.1 tok/s`** (`71,228.1 tok/s/GPU`)
- Mean `mfu_theory`: **`33.67%`**
- Peak VRAM: **`59.04 GiB`**
- Breakdown: `mean_data_s = 0.077246 s`, `mean_optimizer_s = 0.025909 s`
- Reference spread: **`0.015137`** (`1.51%`) -> required speedup threshold `max(1.02, 1 + 2*spread)` = **`1.030274x`** (`<= 0.447193 s/iter`)

| Run | s/iter | total_s | data_s | opt_s | tok/s | MFU | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref_a` | 0.465147 | 18.605871 | 0.077250 | 0.025935 | 2,259,491.7 | 33.37% | 59.04 GiB |
| `ref_b` | 0.458872 | 18.354867 | 0.077073 | 0.025954 | 2,287,420.3 | 33.79% | 59.04 GiB |
| `ref_c` | 0.458173 | 18.326913 | 0.077416 | 0.025837 | 2,290,985.3 | 33.84% | 59.04 GiB |

## Reference Profile (`runs/baseline_profile/`)
- Instrumented 5 active steps (after 5 warmup, not comparable to `time`): `mean step_seconds = 2.2617 s`, `data = 0.0693 s (3.1%)`, `optimizer = 1.8410 s (81.4%)`, `compute+comm = 0.3514 s`, `mfu_theory = 28.31%`, `peak_memory_gib = 59.04 GiB`.
- Kernel utilization (`kernel_util.md`, 2252.001 ms window, 11,579 kernels): GPU busy `95.3%` (`2145.144 ms`), `under-filled` classes `46.3%` (`1530.288 ms`, `2195` launches), `short` `0.3%`, `skewed` `0.4%`, `tail` `0.0%`.
- Top categories (`profile.md`, rank 0 ms): `other` `5558.64`, `nccl` `3031.79`, `gemm` `1169.46`, `attention` `379.03`, `elementwise/reduce` `234.64`, `norm` `179.53`, `triton` `50.90`, `memcpy/cast` `45.77`, `optimizer` `45.06`.
- Top GPU/host hotspots: `ProfilerStep*` (`19.3%`), `record_param_comms` (`13.9%`), `nccl:all_reduce` (`12.8%`), `ncclDevKernel_AllReduce_Sum_f32_RING_LL` (`11.2%`), `aten::mm` (`10.9%`), `DistributedDataParallel.forward` (`4.4%`), `nvjet_tst` GEMMs (`~8.1%` top-4 combined), `ncclDevKernel_AllReduce_Sum_bf16_RING_LL` (`1.5%`), `_flash_attn3_cuda_2d990fe::bwd` (`1.4%`), `ncclDevKernel_AllGather_RING_LL` (`1.2%`), `nccl:_all_gather_base` (`1.1%`).
