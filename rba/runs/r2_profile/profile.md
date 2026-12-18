# profile

tree /inspire/qb-ilm2/project/artificial-intelligence-engineering/v0336/liuyifei/rba-work/nexttransformer-32gpu/ws/NextTransformer, config None

world_size=32, device=NVIDIA H100 80GB HBM3, mb=16, acc=1, attention=fa3, speedups=exact

Measured 5 steps after 5 warmup steps (instrumented; not comparable to `time`):
- mean step_seconds: 2.0218 s
- mean data_seconds: 0.0015 s (0.1%)
- mean optimizer_seconds: 1.6792 s (83.1%)
- mean compute+comm_seconds: 0.3411 s
- mean mfu_theory: 34.69%, peak_memory_gib: 59.17 GiB
- per-step host seconds (all steps): [13.036489, 1.115912, 0.351292, 0.401659, 0.354858, 0.355197, 0.36153, 0.368519, 0.358494, 8.665388]
- per-step data seconds (all steps): [0.163709, 0.002862, 0.002414, 0.002437, 0.002024, 0.001802, 0.001618, 0.001601, 0.001255, 0.001336]

## kernel time by category (ms, rank 0)

| category | ms |
|---|---|
| other | 4771.7 |
| nccl | 1781.46 |
| gemm | 1165.62 |
| attention | 384.11 |
| elementwise/reduce | 208.26 |
| norm | 187.16 |
| memcpy/cast | 51.03 |
| triton | 30.04 |
| optimizer | 25.64 |

## top kernels (rank 0)

| ms | calls | share | kernel |
|---|---|---|---|
| 1714.828 | 5 | 19.5% | `ProfilerStep*` |
| 1104.471 | 2280 | 12.5% | `aten::mm` |
| 858.115 | 520 | 9.7% | `record_param_comms` |
| 774.553 | 425 | 8.8% | `nccl:all_reduce` |
| 671.475 | 374 | 7.6% | `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 490.674 | 5 | 5.6% | `DistributedDataParallel.forward` |
| 322.01 | 245 | 3.7% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN` |
| 282.946 | 690 | 3.2% | `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` |
| 278.543 | 1689 | 3.2% | `Command Buffer Full` |
| 248.673 | 620 | 2.8% | `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NNN` |
| 151.342 | 71 | 1.7% | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 147.261 | 115 | 1.7% | `_flash_attn3_cuda_2d990fe::bwd` |
| 134.989 | 492 | 1.5% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_splitK_NTN` |
| 133.742 | 243 | 1.5% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NNN` |
| 127.865 | 123 | 1.5% | `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<flash::CollectiveMainloopBwdSm90<2, 2, 2, cute::tuple<cute::` |
| 100.53 | 108 | 1.1% | `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 92.094 | 5 | 1.0% | `Optimizer.step#ExperimentOptimizer.step` |
| 83.562 | 90 | 0.9% | `nccl:_all_gather_base` |
| 50.292 | 123 | 0.6% | `_relu2_bwd` |
| 46.964 | 115 | 0.5% | `ReluSquareBackward` |
| 45.207 | 123 | 0.5% | `_mix_rms_bwd` |
| 42.234 | 115 | 0.5% | `MixNormBackward` |
| 39.656 | 115 | 0.5% | `_flash_attn3_cuda_2d990fe::fwd` |
| 39.656 | 115 | 0.5% | `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<2, cute::tuple<cute::C<1>, ` |
| 33.621 | 300 | 0.4% | `aten::bmm` |
| 30.247 | 115 | 0.3% | `ReluSquare` |
| 30.247 | 115 | 0.3% | `_relu2_fwd` |
| 27.177 | 246 | 0.3% | `_rope_norm_bwd` |
| 25.899 | 2410 | 0.3% | `aten::copy_` |
| 25.4 | 230 | 0.3% | `RopeNormScaleBackward` |
| 22.027 | 5 | 0.3% | `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` |
| 21.232 | 5 | 0.2% | `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` |
| 20.565 | 115 | 0.2% | `AddNorm` |
| 20.565 | 115 | 0.2% | `_add_rms_fwd` |
| 19.402 | 5 | 0.2% | `## Call CompiledFxGraph fhbshog3fq4xpdhpq63bfdi4fvnsrt3j2emkjqwpggcboqrojc73 ##` |

## top CPU ops (self time, rank 0)

| ms | calls | op |
|---|---|---|
| 605.718 | 11 | `cudaDeviceSynchronize` |
| 512.22 | 1689 | `Command Buffer Full` |
| 446.577 | 5 | `ProfilerStep*` |
| 104.572 | 5140 | `cuLaunchKernelEx` |
| 103.2 | 4490 | `cudaLaunchKernel` |
| 72.833 | 5 | `DistributedDataParallel.forward` |
| 71.105 | 1895 | `cudaMemcpyAsync` |
| 51.28 | 2280 | `aten::mm` |
| 41.096 | 845 | `autograd::engine::evaluate_function: torch::autograd::AccumulateGrad` |
| 39.762 | 1830 | `cudaMemsetAsync` |
| 32.835 | 760 | `WeightCastBackward` |
| 27.953 | 520 | `record_param_comms` |
| 16.259 | 230 | `RopeNormScale` |
| 15.682 | 115 | `_flash_attn3_cuda_2d990fe::_flash_attn_forward` |
| 15.332 | 3590 | `aten::empty_strided` |
| 13.188 | 115 | `MixNorm` |
| 13.112 | 115 | `ProjectionsBackward` |
| 12.534 | 115 | `MixNormBackward` |
| 12.344 | 2410 | `aten::copy_` |
| 12.286 | 230 | `RopeNormScaleBackward` |
| 12.28 | 115 | `AddNorm` |
| 11.9 | 2880 | `aten::empty` |
| 10.996 | 115 | `_flash_attn3_cuda_2d990fe::_flash_attn_backward` |
| 10.402 | 5 | `Optimizer.step#ExperimentOptimizer.step` |
| 9.903 | 760 | `WeightCast` |

## kernel utilization report

# Kernel utilization (timing_profile.trace.json)

- device 0 (NVIDIA H100 80GB HBM3), SMs: 132, peak bandwidth used for ratios: 3.35 TB/s
- window 1909.336 ms, 11083 kernels (6 per ms), 146 kernel classes, 3 streams
- GPU busy (union of kernels): 1859.300 ms = 97.4% of the window; sum of kernel durations 2717.250 ms
- kernel time in `short` classes: 5.005 ms (0.2%), 1973 launches
- kernel time in `under-filled` classes: 932.537 ms (34.3%), 2219 launches
- kernel time in `tail` classes: 0.017 ms (0.0%), 6 launches
- kernel time in `skewed` classes: 0.993 ms (0.0%), 47 launches

## Kernel classes (by total time)

| kernel | calls | total ms | % | median us | p90 us | blocks | SM cov | waves | regs | smem KB | GB/s | % peak BW | flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 374 | 671.475 | 24.7 | 1547.8 | 2722.1 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN` | 245 | 322.010 | 11.9 | 1451.3 | 1526.9 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` | 690 | 282.946 | 10.4 | 220.8 | 809.1 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NNN` | 620 | 248.673 | 9.2 | 259.1 | 914.8 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 71 | 151.342 | 5.6 | 2220.6 | 2679.5 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_splitK_NTN` | 492 | 134.989 | 5.0 | 204.5 | 392.9 | 128 | 0.97 | 0.97 | 168 | 184.1 |  |  |  |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NNN` | 243 | 133.742 | 4.9 | 823.6 | 983.6 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<flash::Collec...` | 123 | 127.865 | 4.7 | 1035.2 | 1105.6 | 3072 | 1.00 | 23.27 | 168 | 195.0 |  |  |  |
| `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 108 | 100.530 | 3.7 | 546.8 | 2751.7 | 24 | 0.17 | 0.18 | 96 | 101.4 |  |  | under-filled |
| `_relu2_bwd` | 123 | 50.292 | 1.9 | 404.7 | 429.4 | 24576 | 1.00 | 186.18 | 40 | 0.0 |  |  |  |
| `_mix_rms_bwd` | 123 | 45.207 | 1.7 | 367.3 | 381.0 | 16384 | 1.00 | 124.12 | 56 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::Collec...` | 115 | 39.656 | 1.5 | 339.6 | 358.3 | 132 | 1.00 | 1.00 | 168 | 163.0 |  |  |  |
| `_relu2_fwd` | 115 | 30.247 | 1.1 | 263.1 | 263.8 | 24576 | 1.00 | 186.18 | 31 | 0.0 |  |  |  |
| `_rope_norm_bwd` | 246 | 27.177 | 1.0 | 108.3 | 118.5 | 24576 | 1.00 | 186.18 | 64 | 0.0 |  |  |  |
| `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` | 5 | 22.027 | 0.8 | 4410.1 | 4575.1 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` | 5 | 21.232 | 0.8 | 4226.1 | 4400.9 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `_add_rms_fwd` | 115 | 20.565 | 0.8 | 178.9 | 182.1 | 16384 | 1.00 | 124.12 | 33 | 0.0 |  |  |  |
| `_add_rms_bwd` | 123 | 17.893 | 0.7 | 143.6 | 156.0 | 16384 | 1.00 | 124.12 | 40 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPreprocess<cute::tuple<cute::C<64>, cute::C<12...` | 123 | 17.513 | 0.6 | 143.0 | 148.1 | 6144 | 1.00 | 46.55 | 64 | 0.0 |  |  |  |
| `_sum_paths` | 123 | 16.978 | 0.6 | 138.9 | 147.6 | 6144 | 1.00 | 46.55 | 45 | 0.0 |  |  |  |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::BFloat16, at::native::func_w...` | 263 | 15.828 | 0.6 | 62.5 | 65.9 | 528 | 0.98 | 4.00 | 32 | 2.0 |  |  |  |
| `_rope_norm_fwd` | 230 | 15.628 | 0.6 | 68.0 | 69.9 | 24576 | 1.00 | 186.18 | 38 | 0.1 |  |  |  |
| `_mix_rms_fwd` | 115 | 15.592 | 0.6 | 137.0 | 138.4 | 16384 | 1.00 | 124.12 | 32 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>,...` | 149 | 14.211 | 0.5 | 94.0 | 99.3 | 49152 | 1.00 | 372.36 | 34 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 204 | 13.992 | 0.5 | 77.3 | 83.3 | 320 | 0.96 | 2.42 | 32 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPostprocessConvertdQ<cute::tuple<cute::C<64>, ...` | 123 | 12.164 | 0.4 | 97.3 | 103.8 | 6144 | 1.00 | 46.55 | 56 | 48.1 |  |  |  |
| `_ce_fwd` | 5 | 9.855 | 0.4 | 1969.1 | 2035.2 | 32768 | 1.00 | 248.24 | 48 | 0.1 |  |  |  |
| `_ce_bwd` | 5 | 9.084 | 0.3 | 1815.0 | 1870.1 | 524288 | 1.00 | 3971.88 | 48 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::bfloat16_copy_kernel_cuda(at::T...` | 770 | 8.430 | 0.3 | 6.8 | 21.2 | 2304 | 0.90 | 17.45 | 32 | 0.0 |  |  |  |
| `_widen` | 813 | 8.050 | 0.3 | 6.0 | 18.9 | 288 | 0.91 | 2.18 | 32 | 8.0 |  |  |  |
| `_value_fwd` | 60 | 6.619 | 0.2 | 110.3 | 110.7 | 6144 | 1.00 | 46.55 | 50 | 0.0 |  |  |  |
| `_value_bwd_rows` | 64 | 6.403 | 0.2 | 99.4 | 102.0 | 24576 | 1.00 | 186.18 | 32 | 4.0 |  |  |  |
| `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, f...` | 498 | 6.248 | 0.2 | 8.2 | 20.6 | 528 | 0.99 | 4.00 | 32 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 204 | 6.174 | 0.2 | 30.5 | 31.5 | 320 | 1.00 | 2.42 | 32 | 2.0 |  |  |  |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NTT` | 30 | 5.821 | 0.2 | 197.3 | 206.7 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `_group_sum` | 70 | 5.334 | 0.2 | 75.7 | 78.6 | 98304 | 1.00 | 744.73 | 30 | 0.0 |  |  |  |
| `nvjet_tst_144x128_64x6_1x2_h_bz_TNN` | 30 | 5.182 | 0.2 | 182.1 | 191.3 | 132 | 1.00 | 1.00 | 168 | 220.2 |  |  |  |
| `nvjet_tst_192x192_64x4_2x1_v_bz_coopB_TNN` | 30 | 4.717 | 0.2 | 162.2 | 169.2 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::Bi...` | 38 | 4.241 | 0.2 | 146.7 | 174.1 | 98256 | 0.85 | 744.36 | 18 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 192 | 3.674 | 0.1 | 18.9 | 19.6 | 320 | 0.98 | 2.42 | 32 | 2.0 |  |  |  |

## Repeated kernel chains (fusion candidates)

Back-to-back kernels on one stream (each shorter than 20 us, gaps at most 10 us) that recur as the same sequence. `span` runs from the first kernel's start to the last kernel's end; `gap share` is the part of the span between kernels (negative: the members overlap in time, e.g. programmatic dependent launch); `SM cov` is the mean grid coverage of the members; `flagged` counts members in short or under-filled classes.

| # | stream | kernels | occurrences | span us | kernel us | gap share | SM cov | flagged | total ms | % of kernel time | members |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 15 | 12 | 319.8 | 281.7 | 12% | 0.98 | 0/15 | 3.837 | 0.1 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 2 | 7 | 5 | 107 | 25.6 | 7.6 | 70% | 0.02 | 5/5 | 2.739 | 0.1 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 3 | 7 | 3 | 111 | 24.7 | 20.6 | 16% | 0.90 | 0/3 | 2.737 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 4 | 7 | 3 | 87 | 26.4 | 16.8 | 36% | 0.94 | 0/3 | 2.293 | 0.1 | `void cublasLt::splitKreduce_kernel<32...` -> `_widen` -> `_widen` |
| 5 | 7 | 5 | 64 | 32.9 | 23.0 | 30% | 0.72 | 4/5 | 2.107 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cublasLt::splitKreduce_kernel<32...` |
| 6 | 7 | 16 | 5 | 155.7 | 79.8 | 49% | 0.26 | 16/16 | 0.778 | 0.0 | `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 7 | 7 | 3 | 57 | 13.0 | 8.8 | 32% | 0.98 | 2/3 | 0.739 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 8 | 7 | 16 | 6 | 85.3 | 55.9 | 35% | 0.17 | 14/16 | 0.512 | 0.0 | `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `void at::native::(anonymous namespace...` -> `triton_per_fused__to_copy_lerp_linalg...` -> `triton_per_fused__to_copy_clamp_min_c...` -> `triton_per_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_3` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` |
| 9 | 7 | 15 | 6 | 76.5 | 43.7 | 43% | 0.15 | 14/15 | 0.459 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::lpnorm_cleanup<float...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` |
| 10 | 7 | 16 | 6 | 74.5 | 51.9 | 30% | 0.25 | 11/16 | 0.447 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_3` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_5` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_7` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` |
| 11 | 7 | 16 | 6 | 68.3 | 45.3 | 34% | 0.25 | 11/16 | 0.410 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_7` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_9` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_10` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_11` -> `void cutlass::Kernel2<cutlass_80_wmma...` |
| 12 | 7 | 16 | 5 | 77.5 | 35.8 | 54% | 0.16 | 16/16 | 0.388 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 13 | 7 | 16 | 5 | 74.9 | 38.0 | 49% | 0.13 | 16/16 | 0.374 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `at::native::(anonymous namespace)::wr...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::index_elementwise_ke...` -> `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::index_elementwise_ke...` |
| 14 | 7 | 16 | 5 | 68.9 | 32.6 | 53% | 0.21 | 16/16 | 0.344 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 15 | 7 | 8 | 6 | 54.1 | 33.8 | 38% | 0.81 | 3/8 | 0.325 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `nvjet_tst_64x8_64x16_1x1_v_bz_splitK_NNT` -> `void cublasLt::splitKreduce_kernel<32...` -> `void cutlass::Kernel2<cutlass_75_tens...` -> `_widen` |
| 16 | 7 | 14 | 5 | 58.7 | 27.5 | 53% | 0.23 | 14/14 | 0.293 | 0.0 | `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 17 | 7 | 4 | 6 | 44.9 | 37.4 | 17% | 0.52 | 2/4 | 0.270 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::lpnorm_cleanup<c10::...` -> `void at::native::vectorized_elementwi...` |
| 18 | 7 | 8 | 6 | 31.2 | 20.0 | 36% | 0.13 | 7/8 | 0.187 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_11` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_per_fused__to_copy_add_linalg_...` -> `triton_per_fused__to_copy_add_clamp_m...` -> `triton_per_fused__to_copy_add_clamp_m...` -> `triton_poi_fused__to_copy_add_clamp_m...` |
| 19 | 7 | 7 | 6 | 24.8 | 10.4 | 58% | 0.01 | 7/7 | 0.149 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` |
| 20 | 7 | 4 | 5 | 15.4 | 7.8 | 49% | 0.36 | 4/4 | 0.077 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::index_elementwise_ke...` |
| 21 | 7 | 4 | 5 | 14.6 | 6.1 | 58% | 0.28 | 4/4 | 0.073 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` |
| 22 | 7 | 3 | 5 | 13.2 | 4.3 | 67% | 0.02 | 3/3 | 0.066 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |

## Streams

| stream | kernels | busy ms | gaps ms | gaps > 1 us | median gap us |
|---:|---:|---:|---:|---:|---:|
| 7 | 10518 | 1789.705 | 118.976 | 10502 | 2.9 |
| 23 | 457 | 827.014 | 1063.859 | 456 | 505.0 |
| 115 | 108 | 100.530 | 1724.756 | 107 | 40.0 |

Flags: `short` median < 5 us; `under-filled` grid covers < 50% of the SMs; `tail` 1-1.5 waves at one block per SM; `skewed` mean > 2x median (waiting inside the kernel, e.g. a collective on a lagging rank or a PDL wait; use the median); `bw-poor` < 30% of peak bandwidth (bytes model).
SM coverage and waves assume one resident block per SM; persistent kernels launch one grid per SM by design.

