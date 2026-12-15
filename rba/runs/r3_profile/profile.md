# profile

tree /inspire/qb-ilm2/project/artificial-intelligence-engineering/v0336/liuyifei/rba-work/nexttransformer-32gpu/ws/NextTransformer, config None

world_size=32, device=NVIDIA H100 80GB HBM3, mb=16, acc=1, attention=fa3, speedups=exact

Measured 5 steps after 5 warmup steps (instrumented; not comparable to `time`):
- mean step_seconds: 1.8948 s
- mean data_seconds: 0.0015 s (0.1%)
- mean optimizer_seconds: 1.5525 s (81.9%)
- mean compute+comm_seconds: 0.3409 s
- mean mfu_theory: 34.64%, peak_memory_gib: 59.49 GiB
- per-step host seconds (all steps): [17.503229, 0.493818, 0.345342, 0.381639, 0.393451, 0.375247, 0.349186, 0.362208, 0.361094, 8.026516]
- per-step data seconds (all steps): [0.170771, 0.002886, 0.002416, 0.002347, 0.003341, 0.00174, 0.001695, 0.001538, 0.00121, 0.001136]

## kernel time by category (ms, rank 0)

| category | ms |
|---|---|
| other | 4438.74 |
| nccl | 1231.39 |
| gemm | 1134.1 |
| attention | 378.43 |
| elementwise/reduce | 203.53 |
| norm | 169.96 |
| memcpy/cast | 80.82 |
| triton | 30.43 |
| optimizer | 25.91 |

## top kernels (rank 0)

| ms | calls | share | kernel |
|---|---|---|---|
| 1714.056 | 5 | 21.6% | `ProfilerStep*` |
| 1073.803 | 2280 | 13.6% | `aten::mm` |
| 588.359 | 190 | 7.4% | `record_param_comms` |
| 522.088 | 165 | 6.6% | `nccl:all_reduce` |
| 489.128 | 5 | 6.2% | `DistributedDataParallel.forward` |
| 452.253 | 128 | 5.7% | `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 325.609 | 245 | 4.1% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN` |
| 286.124 | 690 | 3.6% | `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` |
| 254.654 | 1737 | 3.2% | `Command Buffer Full` |
| 239.224 | 620 | 3.0% | `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NNN` |
| 144.216 | 115 | 1.8% | `_flash_attn3_cuda_2d990fe::bwd` |
| 135.02 | 243 | 1.7% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NNN` |
| 125.066 | 123 | 1.6% | `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<flash::CollectiveMainloopBwdSm90<2, 2, 2, cute::tuple<cute::` |
| 110.982 | 39 | 1.4% | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 104.317 | 492 | 1.3% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_splitK_NTN` |
| 88.724 | 5 | 1.1% | `Optimizer.step#ExperimentOptimizer.step` |
| 79.794 | 24 | 1.0% | `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 66.271 | 20 | 0.8% | `nccl:_all_gather_base` |
| 50.656 | 123 | 0.6% | `_relu2_bwd` |
| 47.153 | 115 | 0.6% | `ReluSquareBackward` |
| 42.495 | 123 | 0.5% | `_mix_rms_bwd` |
| 40.018 | 115 | 0.5% | `_flash_attn3_cuda_2d990fe::fwd` |
| 40.018 | 115 | 0.5% | `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<2, cute::tuple<cute::C<1>, ` |
| 39.816 | 115 | 0.5% | `MixNormBackward` |
| 31.32 | 300 | 0.4% | `aten::bmm` |
| 30.246 | 115 | 0.4% | `ReluSquare` |
| 30.246 | 115 | 0.4% | `_relu2_fwd` |
| 26.485 | 246 | 0.3% | `_rope_norm_bwd` |
| 26.309 | 2410 | 0.3% | `aten::copy_` |
| 24.791 | 230 | 0.3% | `RopeNormScaleBackward` |
| 22.337 | 5 | 0.3% | `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` |
| 21.47 | 5 | 0.3% | `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` |
| 20.521 | 78 | 0.3% | `triton_poi_fused__to_copy_add_copy_copy__div_lerp_mul_neg_pow_rsub_sqrt_0` |
| 17.996 | 123 | 0.2% | `_add_rms_bwd` |
| 17.146 | 123 | 0.2% | `void cutlass::device_kernel<flash::FlashAttnBwdPreprocess<cute::tuple<cute::C<64>, cute::C<128> >, cutlass::bfloat16_t, float, cutlass::arch` |

## top CPU ops (self time, rank 0)

| ms | calls | op |
|---|---|---|
| 602.705 | 11 | `cudaDeviceSynchronize` |
| 520.287 | 1737 | `Command Buffer Full` |
| 385.444 | 5 | `ProfilerStep*` |
| 143.855 | 4810 | `cuLaunchKernelEx` |
| 89.661 | 4490 | `cudaLaunchKernel` |
| 75.452 | 5 | `DistributedDataParallel.forward` |
| 51.004 | 2280 | `aten::mm` |
| 48.131 | 1830 | `cudaMemsetAsync` |
| 38.507 | 2225 | `aten::to` |
| 38.493 | 1895 | `cudaMemcpyAsync` |
| 34.556 | 65 | `aten::index_select` |
| 29.747 | 760 | `WeightCastBackward` |
| 24.178 | 735 | `cuLaunchKernel` |
| 23.467 | 230 | `RopeNormScale` |
| 20.817 | 845 | `autograd::engine::evaluate_function: torch::autograd::AccumulateGrad` |
| 18.456 | 115 | `_flash_attn3_cuda_2d990fe::_flash_attn_forward` |
| 15.722 | 3590 | `aten::empty_strided` |
| 15.384 | 115 | `MixNorm` |
| 12.796 | 115 | `AddNorm` |
| 12.232 | 115 | `MixNormBackward` |
| 12.216 | 230 | `RopeNormScaleBackward` |
| 11.916 | 2880 | `aten::empty` |
| 11.825 | 2410 | `aten::copy_` |
| 11.555 | 115 | `ProjectionsBackward` |
| 11.11 | 190 | `record_param_comms` |

## kernel utilization report

# Kernel utilization (timing_profile.trace.json)

- device 0 (NVIDIA H100 80GB HBM3), SMs: 132, peak bandwidth used for ratios: 3.35 TB/s
- window 1941.129 ms, 10721 kernels (6 per ms), 146 kernel classes, 3 streams
- GPU busy (union of kernels): 1809.859 ms = 93.2% of the window; sum of kernel durations 2407.686 ms
- kernel time in `short` classes: 7.687 ms (0.3%), 1973 launches
- kernel time in `under-filled` classes: 652.720 ms (27.1%), 1857 launches
- kernel time in `tail` classes: 0.017 ms (0.0%), 6 launches
- kernel time in `skewed` classes: 3.877 ms (0.2%), 47 launches

## Kernel classes (by total time)

| kernel | calls | total ms | % | median us | p90 us | blocks | SM cov | waves | regs | smem KB | GB/s | % peak BW | flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 128 | 452.253 | 18.8 | 3500.2 | 5637.5 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN` | 245 | 325.609 | 13.5 | 1496.8 | 1576.1 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` | 690 | 286.124 | 11.9 | 225.0 | 823.0 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NNN` | 620 | 239.224 | 9.9 | 227.6 | 824.6 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NNN` | 243 | 135.020 | 5.6 | 832.8 | 988.6 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<flash::Collec...` | 123 | 125.066 | 5.2 | 1002.6 | 1102.9 | 3072 | 1.00 | 23.27 | 168 | 195.0 |  |  |  |
| `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 39 | 110.982 | 4.6 | 3121.5 | 3974.8 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_splitK_NTN` | 492 | 104.317 | 4.3 | 201.1 | 221.2 | 128 | 0.97 | 0.97 | 168 | 184.1 |  |  |  |
| `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 24 | 79.794 | 3.3 | 3749.6 | 5935.8 | 24 | 0.14 | 0.18 | 96 | 101.4 |  |  | under-filled |
| `_relu2_bwd` | 123 | 50.656 | 2.1 | 401.6 | 440.1 | 24576 | 1.00 | 186.18 | 40 | 0.0 |  |  |  |
| `_mix_rms_bwd` | 123 | 42.495 | 1.8 | 343.9 | 369.1 | 16384 | 1.00 | 124.12 | 64 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::Collec...` | 115 | 40.018 | 1.7 | 346.4 | 360.6 | 132 | 1.00 | 1.00 | 168 | 163.0 |  |  |  |
| `_relu2_fwd` | 115 | 30.246 | 1.3 | 263.1 | 263.8 | 24576 | 1.00 | 186.18 | 31 | 0.0 |  |  |  |
| `_rope_norm_bwd` | 246 | 26.485 | 1.1 | 107.0 | 111.7 | 24576 | 1.00 | 186.18 | 64 | 0.0 |  |  |  |
| `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` | 5 | 22.337 | 0.9 | 4444.6 | 4570.2 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` | 5 | 21.470 | 0.9 | 4277.1 | 4400.1 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `triton_poi_fused__to_copy_add_copy_copy__div_lerp_mul_neg_pow_rsub_sqrt_0` | 78 | 20.521 | 0.9 | 262.8 | 282.8 | 49152 | 1.00 | 372.36 | 48 | 0.0 |  |  |  |
| `_add_rms_bwd` | 123 | 17.996 | 0.7 | 143.7 | 159.0 | 16384 | 1.00 | 124.12 | 40 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPreprocess<cute::tuple<cute::C<64>, cute::C<12...` | 123 | 17.146 | 0.7 | 137.4 | 147.7 | 6144 | 1.00 | 46.55 | 64 | 0.0 |  |  |  |
| `_sum_paths` | 123 | 16.713 | 0.7 | 138.4 | 140.2 | 6144 | 1.00 | 46.55 | 45 | 0.0 |  |  |  |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::BFloat16, at::native::func_w...` | 263 | 16.272 | 0.7 | 64.7 | 70.0 | 528 | 0.98 | 4.00 | 32 | 2.0 |  |  |  |
| `_rope_norm_fwd` | 230 | 15.629 | 0.6 | 68.0 | 69.9 | 24576 | 1.00 | 186.18 | 38 | 0.1 |  |  |  |
| `_mix_rms_fwd` | 115 | 15.574 | 0.6 | 136.9 | 138.1 | 16384 | 1.00 | 124.12 | 32 | 0.0 |  |  |  |
| `_add_rms_fwd` | 115 | 15.214 | 0.6 | 132.1 | 133.3 | 16384 | 1.00 | 124.12 | 37 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>,...` | 149 | 14.154 | 0.6 | 93.6 | 99.9 | 49152 | 1.00 | 372.36 | 34 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 204 | 14.130 | 0.6 | 78.1 | 83.7 | 320 | 0.96 | 2.42 | 32 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPostprocessConvertdQ<cute::tuple<cute::C<64>, ...` | 123 | 11.966 | 0.5 | 96.9 | 97.6 | 6144 | 1.00 | 46.55 | 56 | 48.1 |  |  |  |
| `_ce_bwd` | 5 | 8.813 | 0.4 | 1759.0 | 1796.3 | 131072 | 1.00 | 992.97 | 40 | 0.0 |  |  |  |
| `_ce_fwd` | 5 | 8.704 | 0.4 | 1737.1 | 1783.0 | 32768 | 1.00 | 248.24 | 29 | 0.1 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::bfloat16_copy_kernel_cuda(at::T...` | 770 | 8.585 | 0.4 | 6.8 | 21.3 | 2304 | 0.90 | 17.45 | 32 | 0.0 |  |  |  |
| `_widen` | 813 | 8.081 | 0.3 | 6.0 | 19.0 | 288 | 0.91 | 2.18 | 32 | 8.0 |  |  |  |
| `_value_fwd` | 60 | 6.615 | 0.3 | 110.3 | 110.8 | 6144 | 1.00 | 46.55 | 50 | 0.0 |  |  |  |
| `_value_bwd_rows` | 64 | 6.353 | 0.3 | 99.3 | 99.8 | 24576 | 1.00 | 186.18 | 32 | 4.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 204 | 6.162 | 0.3 | 30.4 | 31.5 | 320 | 1.00 | 2.42 | 32 | 2.0 |  |  |  |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NTT` | 30 | 5.969 | 0.2 | 198.3 | 211.0 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_144x128_64x6_1x2_h_bz_TNN` | 30 | 5.725 | 0.2 | 189.8 | 199.5 | 132 | 1.00 | 1.00 | 168 | 220.2 |  |  |  |
| `_group_sum` | 70 | 5.443 | 0.2 | 75.4 | 83.1 | 98304 | 1.00 | 744.73 | 30 | 0.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::Bi...` | 38 | 4.304 | 0.2 | 147.2 | 174.1 | 98256 | 0.85 | 744.36 | 18 | 0.0 |  |  |  |
| `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, f...` | 498 | 4.238 | 0.2 | 8.0 | 8.7 | 528 | 0.99 | 4.00 | 32 | 0.0 |  |  |  |
| `nvjet_tst_192x192_64x4_2x1_v_bz_coopB_TNN` | 30 | 3.733 | 0.2 | 123.9 | 130.2 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |

## Repeated kernel chains (fusion candidates)

Back-to-back kernels on one stream (each shorter than 20 us, gaps at most 10 us) that recur as the same sequence. `span` runs from the first kernel's start to the last kernel's end; `gap share` is the part of the span between kernels (negative: the members overlap in time, e.g. programmatic dependent launch); `SM cov` is the mean grid coverage of the members; `flagged` counts members in short or under-filled classes.

| # | stream | kernels | occurrences | span us | kernel us | gap share | SM cov | flagged | total ms | % of kernel time | members |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 5 | 35 | 104.7 | 93.8 | 10% | 0.98 | 0/5 | 3.665 | 0.2 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 2 | 7 | 3 | 111 | 24.6 | 20.7 | 16% | 0.90 | 0/3 | 2.736 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 3 | 7 | 5 | 103 | 26.1 | 7.7 | 71% | 0.02 | 5/5 | 2.688 | 0.1 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 4 | 7 | 5 | 64 | 32.9 | 22.9 | 31% | 0.72 | 4/5 | 2.106 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cublasLt::splitKreduce_kernel<32...` |
| 5 | 7 | 3 | 77 | 24.1 | 14.9 | 38% | 0.94 | 0/3 | 1.853 | 0.1 | `void cublasLt::splitKreduce_kernel<32...` -> `_widen` -> `_widen` |
| 6 | 7 | 16 | 5 | 159.5 | 82.6 | 48% | 0.26 | 16/16 | 0.797 | 0.0 | `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 7 | 7 | 3 | 57 | 12.7 | 8.8 | 31% | 0.98 | 2/3 | 0.724 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 8 | 7 | 15 | 6 | 75.6 | 43.3 | 43% | 0.15 | 14/15 | 0.454 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::lpnorm_cleanup<float...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` |
| 9 | 7 | 16 | 5 | 77.4 | 39.8 | 49% | 0.13 | 16/16 | 0.387 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `at::native::(anonymous namespace)::wr...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::index_elementwise_ke...` -> `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::index_elementwise_ke...` |
| 10 | 7 | 16 | 5 | 73.8 | 35.7 | 52% | 0.16 | 16/16 | 0.369 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 11 | 7 | 16 | 5 | 70.5 | 33.1 | 53% | 0.21 | 16/16 | 0.352 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 12 | 7 | 8 | 6 | 52.3 | 34.3 | 34% | 0.81 | 3/8 | 0.314 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `nvjet_tst_64x8_64x16_1x1_v_bz_splitK_NNT` -> `void cublasLt::splitKreduce_kernel<32...` -> `void cutlass::Kernel2<cutlass_75_tens...` -> `_widen` |
| 13 | 7 | 14 | 5 | 58.8 | 28.2 | 52% | 0.23 | 14/14 | 0.294 | 0.0 | `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 14 | 7 | 16 | 6 | 47.0 | 29.6 | 37% | 0.21 | 12/16 | 0.282 | 0.0 | `void at::native::(anonymous namespace...` -> `triton_per_fused__to_copy_lerp_linalg...` -> `triton_per_fused__to_copy_clamp_min_c...` -> `triton_per_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_3` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_5` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` |
| 15 | 7 | 16 | 6 | 46.4 | 29.5 | 36% | 0.25 | 11/16 | 0.278 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_5` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_7` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_9` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_10` -> `void cutlass::Kernel2<cutlass_80_wmma...` |
| 16 | 7 | 4 | 6 | 44.8 | 37.1 | 17% | 0.52 | 2/4 | 0.269 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::lpnorm_cleanup<c10::...` -> `void at::native::vectorized_elementwi...` |
| 17 | 7 | 14 | 6 | 37.9 | 23.2 | 39% | 0.19 | 11/14 | 0.227 | 0.0 | `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_9` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_10` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_11` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_per_fused__to_copy_add_linalg_...` -> `triton_per_fused__to_copy_add_clamp_m...` -> `triton_per_fused__to_copy_add_clamp_m...` -> `triton_poi_fused__to_copy_add_clamp_m...` |
| 18 | 7 | 6 | 6 | 30.9 | 16.3 | 47% | 0.30 | 5/6 | 0.185 | 0.0 | `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `void at::native::(anonymous namespace...` |
| 19 | 7 | 7 | 6 | 24.8 | 10.4 | 58% | 0.01 | 7/7 | 0.149 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` |
| 20 | 7 | 4 | 5 | 15.7 | 7.9 | 50% | 0.36 | 4/4 | 0.079 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::index_elementwise_ke...` |
| 21 | 7 | 4 | 5 | 14.0 | 6.2 | 56% | 0.28 | 4/4 | 0.070 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` |
| 22 | 7 | 3 | 5 | 13.1 | 4.3 | 67% | 0.02 | 3/3 | 0.065 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |

## Streams

| stream | kernels | busy ms | gaps ms | gaps > 1 us | median gap us |
|---:|---:|---:|---:|---:|---:|
| 7 | 10518 | 1762.681 | 178.448 | 10472 | 2.8 |
| 23 | 179 | 565.212 | 1355.989 | 178 | 4334.5 |
| 35 | 24 | 79.794 | 1777.306 | 23 | 466.2 |

Flags: `short` median < 5 us; `under-filled` grid covers < 50% of the SMs; `tail` 1-1.5 waves at one block per SM; `skewed` mean > 2x median (waiting inside the kernel, e.g. a collective on a lagging rank or a PDL wait; use the median); `bw-poor` < 30% of peak bandwidth (bytes model).
SM coverage and waves assume one resident block per SM; persistent kernels launch one grid per SM by design.

