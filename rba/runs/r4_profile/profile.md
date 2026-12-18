# profile

tree /inspire/qb-ilm2/project/artificial-intelligence-engineering/v0336/liuyifei/rba-work/nexttransformer-32gpu/ws/NextTransformer, config None

world_size=32, device=NVIDIA H100 80GB HBM3, mb=16, acc=1, attention=fa3, speedups=exact

Measured 5 steps after 5 warmup steps (instrumented; not comparable to `time`):
- mean step_seconds: 1.8966 s
- mean data_seconds: 0.0015 s (0.1%)
- mean optimizer_seconds: 1.5649 s (82.5%)
- mean compute+comm_seconds: 0.3302 s
- mean mfu_theory: 35.84%, peak_memory_gib: 59.48 GiB
- per-step host seconds (all steps): [14.701625, 0.655175, 0.341224, 0.373317, 0.355355, 0.344142, 0.35276, 0.356354, 0.345016, 8.084926]
- per-step data seconds (all steps): [0.169519, 0.002543, 0.002043, 0.001833, 0.001576, 0.001423, 0.001317, 0.001328, 0.001762, 0.001695]

## kernel time by category (ms, rank 0)

| category | ms |
|---|---|
| other | 4258.64 |
| gemm | 1101.97 |
| nccl | 995.81 |
| attention | 414.51 |
| elementwise/reduce | 212.34 |
| norm | 174.62 |
| memcpy/cast | 85.95 |
| optimizer | 25.18 |
| triton | 11.99 |

## top kernels (rank 0)

| ms | calls | share | kernel |
|---|---|---|---|
| 1660.409 | 5 | 22.2% | `ProfilerStep*` |
| 1044.472 | 2280 | 13.9% | `aten::mm` |
| 500.875 | 5 | 6.7% | `DistributedDataParallel.forward` |
| 473.918 | 220 | 6.3% | `record_param_comms` |
| 425.524 | 195 | 5.7% | `nccl:all_reduce` |
| 295.096 | 690 | 3.9% | `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` |
| 277.895 | 134 | 3.7% | `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 268.402 | 1773 | 3.6% | `Command Buffer Full` |
| 249.259 | 620 | 3.3% | `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NNN` |
| 248.909 | 245 | 3.3% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN` |
| 185.764 | 71 | 2.5% | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 160.35 | 115 | 2.1% | `_flash_attn3_cuda_2d990fe::bwd` |
| 141.191 | 123 | 1.9% | `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<flash::CollectiveMainloopBwdSm90<2, 2, 2, cute::tuple<cute::` |
| 135.942 | 243 | 1.8% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NNN` |
| 127.735 | 492 | 1.7% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_splitK_NTN` |
| 90.718 | 5 | 1.2% | `Optimizer.step#ExperimentOptimizer.step` |
| 58.232 | 24 | 0.8% | `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 50.22 | 123 | 0.7% | `_relu2_bwd` |
| 48.395 | 20 | 0.6% | `nccl:_all_gather_base` |
| 46.945 | 115 | 0.6% | `ReluSquareBackward` |
| 41.902 | 123 | 0.6% | `_mix_rms_bwd` |
| 41.159 | 115 | 0.5% | `_flash_attn3_cuda_2d990fe::fwd` |
| 41.159 | 115 | 0.5% | `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<2, cute::tuple<cute::C<1>, ` |
| 36.101 | 105 | 0.5% | `AddMixNormBackward` |
| 32.327 | 300 | 0.4% | `aten::bmm` |
| 30.242 | 115 | 0.4% | `ReluSquare` |
| 30.242 | 115 | 0.4% | `_relu2_fwd` |
| 27.778 | 246 | 0.4% | `_rope_norm_bwd` |
| 26.716 | 2410 | 0.4% | `aten::copy_` |
| 25.832 | 230 | 0.3% | `RopeNormScaleBackward` |
| 22.911 | 5 | 0.3% | `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` |
| 22.119 | 5 | 0.3% | `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` |
| 21.291 | 105 | 0.3% | `AddMixNorm` |
| 21.291 | 105 | 0.3% | `_add_mix_rms_fwd` |
| 18.338 | 123 | 0.2% | `void cutlass::device_kernel<flash::FlashAttnBwdPreprocess<cute::tuple<cute::C<64>, cute::C<128> >, cutlass::bfloat16_t, float, cutlass::arch` |

## top CPU ops (self time, rank 0)

| ms | calls | op |
|---|---|---|
| 583.176 | 11 | `cudaDeviceSynchronize` |
| 495.693 | 1773 | `Command Buffer Full` |
| 389.92 | 5 | `ProfilerStep*` |
| 121.675 | 4385 | `cudaLaunchKernel` |
| 103.203 | 4840 | `cuLaunchKernelEx` |
| 83.478 | 5 | `DistributedDataParallel.forward` |
| 78.348 | 1895 | `cudaMemcpyAsync` |
| 51.1 | 2280 | `aten::mm` |
| 34.095 | 1830 | `cudaMemsetAsync` |
| 30.513 | 760 | `WeightCastBackward` |
| 24.577 | 845 | `autograd::engine::evaluate_function: torch::autograd::AccumulateGrad` |
| 21.647 | 230 | `RopeNormScale` |
| 18.2 | 115 | `_flash_attn3_cuda_2d990fe::_flash_attn_forward` |
| 16.358 | 3695 | `aten::empty_strided` |
| 14.767 | 105 | `AddMixNorm` |
| 14.651 | 2410 | `aten::copy_` |
| 13.03 | 220 | `record_param_comms` |
| 12.652 | 115 | `AddNorm` |
| 12.522 | 230 | `RopeNormScaleBackward` |
| 12.121 | 2880 | `aten::empty` |
| 11.702 | 115 | `Projections` |
| 11.532 | 115 | `ProjectionsBackward` |
| 11.386 | 115 | `_flash_attn3_cuda_2d990fe::_flash_attn_backward` |
| 10.642 | 760 | `WeightCast` |
| 9.6 | 105 | `AddMixNormBackward` |

## kernel utilization report

# Kernel utilization (timing_profile.trace.json)

- device 0 (NVIDIA H100 80GB HBM3), SMs: 132, peak bandwidth used for ratios: 3.35 TB/s
- window 1851.117 ms, 10648 kernels (6 per ms), 146 kernel classes, 3 streams
- GPU busy (union of kernels): 1776.054 ms = 95.9% of the window; sum of kernel durations 2264.870 ms
- kernel time in `short` classes: 7.190 ms (0.3%), 1973 launches
- kernel time in `under-filled` classes: 530.035 ms (23.4%), 1889 launches
- kernel time in `tail` classes: 0.017 ms (0.0%), 6 launches
- kernel time in `skewed` classes: 3.380 ms (0.1%), 47 launches

## Kernel classes (by total time)

| kernel | calls | total ms | % | median us | p90 us | blocks | SM cov | waves | regs | smem KB | GB/s | % peak BW | flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` | 690 | 295.096 | 13.0 | 230.4 | 851.0 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 134 | 277.895 | 12.3 | 1971.7 | 2853.1 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NNN` | 620 | 249.259 | 11.0 | 244.0 | 849.8 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN` | 245 | 248.909 | 11.0 | 832.7 | 1590.7 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 71 | 185.764 | 8.2 | 2666.9 | 3425.8 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<flash::Collec...` | 123 | 141.191 | 6.2 | 1144.5 | 1200.1 | 3072 | 1.00 | 23.27 | 168 | 195.0 |  |  |  |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NNN` | 243 | 135.942 | 6.0 | 839.1 | 1027.3 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_splitK_NTN` | 492 | 127.735 | 5.6 | 212.1 | 415.3 | 128 | 0.97 | 0.97 | 168 | 184.1 |  |  |  |
| `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 24 | 58.232 | 2.6 | 3102.9 | 3317.8 | 24 | 0.14 | 0.18 | 96 | 101.4 |  |  | under-filled |
| `_relu2_bwd` | 123 | 50.220 | 2.2 | 395.7 | 437.5 | 24576 | 1.00 | 186.18 | 40 | 0.0 |  |  |  |
| `_mix_rms_bwd` | 123 | 41.902 | 1.9 | 344.1 | 347.2 | 16384 | 1.00 | 124.12 | 64 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::Collec...` | 115 | 41.159 | 1.8 | 359.4 | 376.0 | 132 | 1.00 | 1.00 | 168 | 163.0 |  |  |  |
| `_relu2_fwd` | 115 | 30.242 | 1.3 | 263.0 | 263.8 | 24576 | 1.00 | 186.18 | 31 | 0.0 |  |  |  |
| `_rope_norm_bwd` | 246 | 27.778 | 1.2 | 111.0 | 124.4 | 24576 | 1.00 | 186.18 | 64 | 0.0 |  |  |  |
| `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` | 5 | 22.911 | 1.0 | 4533.6 | 4811.4 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` | 5 | 22.119 | 1.0 | 4316.8 | 4633.9 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `_add_mix_rms_fwd` | 105 | 21.291 | 0.9 | 200.8 | 206.3 | 16384 | 1.00 | 124.12 | 36 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPreprocess<cute::tuple<cute::C<64>, cute::C<12...` | 123 | 18.338 | 0.8 | 150.8 | 154.5 | 6144 | 1.00 | 46.55 | 64 | 0.0 |  |  |  |
| `_add_rms_bwd` | 123 | 18.176 | 0.8 | 145.4 | 155.1 | 16384 | 1.00 | 124.12 | 40 | 0.0 |  |  |  |
| `triton_poi_fused__to_copy_add_copy_copy__div_lerp_mul_neg_pow_rsub_sqrt_0` | 78 | 18.174 | 0.8 | 232.9 | 233.9 | 49152 | 1.00 | 372.36 | 48 | 0.0 |  |  |  |
| `_sum_paths` | 123 | 16.742 | 0.7 | 138.9 | 140.7 | 6144 | 1.00 | 46.55 | 45 | 0.0 |  |  |  |
| `_rope_norm_fwd` | 230 | 15.692 | 0.7 | 68.2 | 69.8 | 24576 | 1.00 | 186.18 | 38 | 0.1 |  |  |  |
| `_add_rms_fwd` | 115 | 15.226 | 0.7 | 132.4 | 133.1 | 16384 | 1.00 | 124.12 | 37 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 204 | 13.738 | 0.6 | 73.2 | 81.9 | 320 | 0.96 | 2.42 | 32 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPostprocessConvertdQ<cute::tuple<cute::C<64>, ...` | 123 | 12.310 | 0.5 | 97.3 | 108.7 | 6144 | 1.00 | 46.55 | 56 | 48.1 |  |  |  |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::BFloat16, at::native::func_w...` | 263 | 11.988 | 0.5 | 48.6 | 51.0 | 528 | 0.98 | 4.00 | 32 | 2.0 |  |  |  |
| `_ce_bwd` | 5 | 9.047 | 0.4 | 1773.6 | 1885.9 | 131072 | 1.00 | 992.97 | 40 | 0.0 |  |  |  |
| `_ce_fwd` | 5 | 8.986 | 0.4 | 1763.5 | 1885.3 | 32768 | 1.00 | 248.24 | 29 | 0.1 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::bfloat16_copy_kernel_cuda(at::T...` | 770 | 8.580 | 0.4 | 6.8 | 21.3 | 2304 | 0.90 | 17.45 | 32 | 0.0 |  |  |  |
| `_widen` | 813 | 8.080 | 0.4 | 6.2 | 18.7 | 288 | 0.91 | 2.18 | 32 | 8.0 |  |  |  |
| `_value_fwd` | 60 | 6.639 | 0.3 | 110.6 | 111.3 | 6144 | 1.00 | 46.55 | 50 | 0.0 |  |  |  |
| `_value_bwd_rows` | 64 | 6.499 | 0.3 | 100.2 | 108.6 | 24576 | 1.00 | 186.18 | 32 | 4.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 204 | 6.248 | 0.3 | 30.9 | 31.9 | 320 | 1.00 | 2.42 | 32 | 2.0 |  |  |  |
| `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NTT` | 30 | 6.182 | 0.3 | 206.7 | 215.1 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_144x128_64x6_1x2_h_bz_TNN` | 30 | 5.860 | 0.3 | 196.1 | 201.9 | 132 | 1.00 | 1.00 | 168 | 220.2 |  |  |  |
| `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, f...` | 498 | 5.641 | 0.2 | 8.4 | 21.7 | 528 | 0.99 | 4.00 | 32 | 0.0 |  |  |  |
| `_group_sum` | 70 | 5.110 | 0.2 | 71.8 | 78.4 | 98304 | 1.00 | 744.73 | 30 | 0.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::Bi...` | 38 | 4.359 | 0.2 | 151.0 | 181.3 | 98256 | 0.85 | 744.36 | 18 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>,...` | 44 | 4.349 | 0.2 | 97.8 | 109.1 | 49152 | 1.00 | 372.36 | 34 | 0.0 |  |  |  |
| `nvjet_tst_192x192_64x4_2x1_v_bz_coopB_TNN` | 30 | 3.876 | 0.2 | 129.2 | 134.2 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |

## Repeated kernel chains (fusion candidates)

Back-to-back kernels on one stream (each shorter than 20 us, gaps at most 10 us) that recur as the same sequence. `span` runs from the first kernel's start to the last kernel's end; `gap share` is the part of the span between kernels (negative: the members overlap in time, e.g. programmatic dependent launch); `SM cov` is the mean grid coverage of the members; `flagged` counts members in short or under-filled classes.

| # | stream | kernels | occurrences | span us | kernel us | gap share | SM cov | flagged | total ms | % of kernel time | members |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 5 | 33 | 106.6 | 95.1 | 11% | 0.98 | 0/5 | 3.517 | 0.2 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 2 | 7 | 5 | 107 | 27.0 | 7.0 | 74% | 0.02 | 5/5 | 2.890 | 0.1 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 3 | 7 | 3 | 110 | 24.8 | 20.7 | 17% | 0.90 | 0/3 | 2.723 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 4 | 7 | 5 | 64 | 35.4 | 24.0 | 32% | 0.72 | 4/5 | 2.268 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cublasLt::splitKreduce_kernel<32...` |
| 5 | 7 | 3 | 76 | 25.5 | 15.4 | 40% | 0.94 | 0/3 | 1.941 | 0.1 | `void cublasLt::splitKreduce_kernel<32...` -> `_widen` -> `_widen` |
| 6 | 7 | 3 | 58 | 13.0 | 9.0 | 31% | 0.98 | 2/3 | 0.756 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 7 | 7 | 16 | 4 | 170.9 | 84.0 | 51% | 0.26 | 16/16 | 0.684 | 0.0 | `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 8 | 7 | 15 | 6 | 78.4 | 44.0 | 44% | 0.15 | 14/15 | 0.470 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::lpnorm_cleanup<float...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` |
| 9 | 7 | 16 | 5 | 82.6 | 38.9 | 53% | 0.15 | 16/16 | 0.413 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `at::native::(anonymous namespace)::wr...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::index_elementwise_ke...` -> `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 10 | 7 | 16 | 5 | 80.4 | 36.5 | 55% | 0.16 | 16/16 | 0.402 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 11 | 7 | 16 | 5 | 77.7 | 33.9 | 56% | 0.21 | 16/16 | 0.389 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 12 | 7 | 5 | 5 | 67.9 | 57.1 | 16% | 0.62 | 2/5 | 0.339 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::lpnorm_cleanup<c10::...` -> `void at::native::vectorized_elementwi...` |
| 13 | 7 | 8 | 6 | 54.9 | 34.2 | 38% | 0.81 | 3/8 | 0.330 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `nvjet_tst_64x8_64x16_1x1_v_bz_splitK_NNT` -> `void cublasLt::splitKreduce_kernel<32...` -> `void cutlass::Kernel2<cutlass_75_tens...` -> `_widen` |
| 14 | 7 | 14 | 5 | 65.0 | 28.3 | 56% | 0.23 | 14/14 | 0.325 | 0.0 | `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 15 | 7 | 16 | 6 | 51.0 | 28.8 | 44% | 0.17 | 14/16 | 0.306 | 0.0 | `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `triton_poi_fused_add_copy__div_lerp_m...` -> `void at::native::(anonymous namespace...` -> `triton_per_fused__to_copy_lerp_linalg...` -> `triton_per_fused__to_copy_clamp_min_c...` -> `triton_per_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_3` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` |
| 16 | 7 | 16 | 6 | 50.1 | 30.3 | 39% | 0.25 | 11/16 | 0.301 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_3` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_5` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_7` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` |
| 17 | 7 | 16 | 6 | 49.8 | 30.0 | 40% | 0.25 | 11/16 | 0.299 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_7` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_div_linalg_vecto...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_9` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_10` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_11` -> `void cutlass::Kernel2<cutlass_80_wmma...` |
| 18 | 7 | 8 | 5 | 40.5 | 20.7 | 49% | 0.19 | 8/8 | 0.202 | 0.0 | `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::index_elementwise_ke...` |
| 19 | 7 | 7 | 6 | 25.7 | 10.6 | 59% | 0.01 | 7/7 | 0.154 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` |
| 20 | 7 | 8 | 6 | 22.8 | 13.6 | 41% | 0.13 | 7/8 | 0.137 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_poi_fused_add_mul_11` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `triton_per_fused__to_copy_add_linalg_...` -> `triton_per_fused__to_copy_add_clamp_m...` -> `triton_per_fused__to_copy_add_clamp_m...` -> `triton_poi_fused__to_copy_add_clamp_m...` |
| 21 | 7 | 4 | 5 | 16.9 | 8.5 | 50% | 0.36 | 4/4 | 0.085 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::index_elementwise_ke...` |
| 22 | 7 | 4 | 5 | 14.4 | 6.3 | 57% | 0.28 | 4/4 | 0.072 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` |
| 23 | 7 | 3 | 4 | 15.0 | 4.3 | 71% | 0.02 | 3/3 | 0.060 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |

## Streams

| stream | kernels | busy ms | gaps ms | gaps > 1 us | median gap us |
|---:|---:|---:|---:|---:|---:|
| 7 | 10413 | 1742.017 | 108.670 | 10412 | 3.1 |
| 23 | 211 | 464.620 | 1368.338 | 210 | 2759.8 |
| 59 | 24 | 58.232 | 1707.168 | 23 | 484.1 |

Flags: `short` median < 5 us; `under-filled` grid covers < 50% of the SMs; `tail` 1-1.5 waves at one block per SM; `skewed` mean > 2x median (waiting inside the kernel, e.g. a collective on a lagging rank or a PDL wait; use the median); `bw-poor` < 30% of peak bandwidth (bytes model).
SM coverage and waves assume one resident block per SM; persistent kernels launch one grid per SM by design.

