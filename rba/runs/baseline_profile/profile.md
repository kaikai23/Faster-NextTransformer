# profile

tree /inspire/qb-ilm2/project/artificial-intelligence-engineering/v0336/liuyifei/rba-work/nexttransformer-32gpu/ws/targets/reference, config None

world_size=32, device=NVIDIA H100 80GB HBM3, mb=16, acc=1, attention=fa3, speedups=exact

Measured 5 steps after 5 warmup steps (instrumented; not comparable to `time`):
- mean step_seconds: 2.2617 s
- mean data_seconds: 0.0693 s (3.1%)
- mean optimizer_seconds: 1.8410 s (81.4%)
- mean compute+comm_seconds: 0.3514 s
- mean mfu_theory: 28.31%, peak_memory_gib: 59.04 GiB
- per-step host seconds (all steps): [13.658292, 0.422133, 0.431499, 0.459781, 0.438186, 0.449461, 0.43442, 0.433447, 0.454414, 9.536697]
- per-step data seconds (all steps): [0.19517, 0.047979, 0.057388, 0.043815, 0.061716, 0.079916, 0.061576, 0.056143, 0.064368, 0.0844]

## kernel time by category (ms, rank 0)

| category | ms |
|---|---|
| other | 5558.64 |
| nccl | 3031.79 |
| gemm | 1169.46 |
| attention | 379.03 |
| elementwise/reduce | 234.64 |
| norm | 179.53 |
| triton | 50.9 |
| memcpy/cast | 45.77 |
| optimizer | 45.06 |

## top kernels (rank 0)

| ms | calls | share | kernel |
|---|---|---|---|
| 2104.735 | 5 | 19.3% | `ProfilerStep*` |
| 1510.022 | 515 | 13.9% | `record_param_comms` |
| 1389.61 | 425 | 12.8% | `nccl:all_reduce` |
| 1220.231 | 350 | 11.2% | `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 1186.414 | 2505 | 10.9% | `aten::mm` |
| 478.086 | 5 | 4.4% | `DistributedDataParallel.forward` |
| 314.554 | 230 | 2.9% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN` |
| 282.027 | 690 | 2.6% | `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` |
| 245.665 | 580 | 2.3% | `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NNN` |
| 172.022 | 460 | 1.6% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_splitK_NTN` |
| 165.509 | 65 | 1.5% | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 150.031 | 115 | 1.4% | `_flash_attn3_cuda_2d990fe::bwd` |
| 136.027 | 100 | 1.2% | `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)` |
| 127.975 | 5 | 1.2% | `Optimizer.step#ExperimentOptimizer.step` |
| 122.344 | 115 | 1.1% | `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<flash::CollectiveMainloopBwdSm90<2, 2, 2, cute::tuple<cute::` |
| 120.412 | 90 | 1.1% | `nccl:_all_gather_base` |
| 112.016 | 165 | 1.0% | `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NNN` |
| 46.561 | 115 | 0.4% | `ReluSquareBackward` |
| 46.561 | 115 | 0.4% | `_relu2_bwd` |
| 42.345 | 115 | 0.4% | `MixNormBackward` |
| 42.345 | 115 | 0.4% | `_mix_rms_bwd` |
| 39.485 | 115 | 0.4% | `_flash_attn3_cuda_2d990fe::fwd` |
| 39.485 | 115 | 0.4% | `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<2, cute::tuple<cute::C<1>, ` |
| 30.239 | 115 | 0.3% | `ReluSquare` |
| 30.239 | 115 | 0.3% | `_relu2_fwd` |
| 27.954 | 2485 | 0.3% | `aten::copy_` |
| 26.39 | 230 | 0.2% | `RopeNormScaleBackward` |
| 26.39 | 230 | 0.2% | `_rope_norm_bwd` |
| 21.971 | 5 | 0.2% | `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` |
| 21.204 | 5 | 0.2% | `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` |
| 20.677 | 115 | 0.2% | `AddNorm` |
| 20.677 | 115 | 0.2% | `_add_rms_fwd` |
| 18.149 | 1025 | 0.2% | `aten::mul` |
| 17.813 | 1935 | 0.2% | `Memcpy DtoD (Device -> Device)` |
| 16.865 | 115 | 0.2% | `AddNormBackward` |

## top CPU ops (self time, rank 0)

| ms | calls | op |
|---|---|---|
| 729.546 | 5 | `ProfilerStep*` |
| 640.476 | 15 | `cudaStreamSynchronize` |
| 486.584 | 1320 | `Command Buffer Full` |
| 260.662 | 5655 | `cudaLaunchKernel` |
| 170.734 | 1960 | `cudaMemcpyAsync` |
| 110.284 | 16 | `cudaDeviceSynchronize` |
| 89.216 | 5140 | `cuLaunchKernelEx` |
| 52.392 | 2505 | `aten::mm` |
| 44.066 | 1705 | `cudaMemsetAsync` |
| 43.823 | 5 | `DistributedDataParallel.forward` |
| 31.197 | 760 | `WeightCastBackward` |
| 25.686 | 515 | `record_param_comms` |
| 15.094 | 3585 | `aten::empty_strided` |
| 13.671 | 2485 | `aten::copy_` |
| 12.663 | 230 | `RopeNormScale` |
| 12.375 | 230 | `RopeNormScaleBackward` |
| 11.991 | 2965 | `aten::empty` |
| 11.954 | 115 | `_flash_attn3_cuda_2d990fe::_flash_attn_forward` |
| 11.612 | 115 | `ProjectionsBackward` |
| 11.443 | 845 | `autograd::engine::evaluate_function: torch::autograd::AccumulateGrad` |
| 11.244 | 115 | `MixNormBackward` |
| 10.881 | 115 | `_flash_attn3_cuda_2d990fe::_flash_attn_backward` |
| 9.877 | 5 | `Optimizer.step#ExperimentOptimizer.step` |
| 8.958 | 1025 | `aten::mul` |
| 8.47 | 115 | `MixNorm` |

## kernel utilization report

# Kernel utilization (timing_profile.trace.json)

- device 0 (NVIDIA H100 80GB HBM3), SMs: 132, peak bandwidth used for ratios: 3.35 TB/s
- window 2252.001 ms, 11579 kernels (5 per ms), 175 kernel classes, 2 streams
- GPU busy (union of kernels): 2145.144 ms = 95.3% of the window; sum of kernel durations 3302.779 ms
- kernel time in `short` classes: 8.616 ms (0.3%), 2090 launches
- kernel time in `under-filled` classes: 1530.288 ms (46.3%), 2195 launches
- kernel time in `tail` classes: 0.013 ms (0.0%), 5 launches
- kernel time in `skewed` classes: 13.743 ms (0.4%), 980 launches

## Kernel classes (by total time)

| kernel | calls | total ms | % | median us | p90 us | blocks | SM cov | waves | regs | smem KB | GB/s | % peak BW | flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 350 | 1220.231 | 36.9 | 2417.1 | 3910.3 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN` | 230 | 314.554 | 9.5 | 1449.1 | 1542.3 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` | 690 | 282.027 | 8.5 | 221.3 | 809.3 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NNN` | 580 | 245.665 | 7.4 | 261.3 | 924.1 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_splitK_NTN` | 460 | 172.022 | 5.2 | 381.5 | 396.8 | 128 | 0.97 | 0.97 | 168 | 184.1 |  |  |  |
| `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 65 | 165.509 | 5.0 | 2522.6 | 2956.0 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 100 | 136.027 | 4.1 | 817.4 | 4433.4 | 16 | 0.11 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<flash::Collec...` | 115 | 122.344 | 3.7 | 1071.0 | 1133.6 | 3072 | 1.00 | 23.27 | 168 | 195.0 |  |  |  |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NNN` | 165 | 112.016 | 3.4 | 933.2 | 980.4 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `_relu2_bwd` | 115 | 46.561 | 1.4 | 398.1 | 424.5 | 24576 | 1.00 | 186.18 | 40 | 0.0 |  |  |  |
| `_mix_rms_bwd` | 115 | 42.345 | 1.3 | 365.1 | 387.4 | 16384 | 1.00 | 124.12 | 48 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::Collec...` | 115 | 39.485 | 1.2 | 338.4 | 356.3 | 132 | 1.00 | 1.00 | 168 | 163.0 |  |  |  |
| `_relu2_fwd` | 115 | 30.239 | 0.9 | 263.0 | 263.6 | 24576 | 1.00 | 186.18 | 31 | 0.0 |  |  |  |
| `_rope_norm_bwd` | 230 | 26.390 | 0.8 | 115.1 | 118.5 | 24576 | 1.00 | 186.18 | 64 | 0.0 |  |  |  |
| `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` | 5 | 21.971 | 0.7 | 4404.8 | 4531.7 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` | 5 | 21.204 | 0.6 | 4229.4 | 4356.4 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `_add_rms_fwd` | 115 | 20.677 | 0.6 | 180.0 | 182.8 | 16384 | 1.00 | 124.12 | 33 | 0.0 |  |  |  |
| `_add_rms_bwd` | 115 | 16.865 | 0.5 | 143.8 | 157.6 | 16384 | 1.00 | 124.12 | 40 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPreprocess<cute::tuple<cute::C<64>, cute::C<12...` | 115 | 16.189 | 0.5 | 138.8 | 148.1 | 6144 | 1.00 | 46.55 | 64 | 0.0 |  |  |  |
| `_sum_paths` | 115 | 16.175 | 0.5 | 142.0 | 148.6 | 6144 | 1.00 | 46.55 | 48 | 0.0 |  |  |  |
| `_rope_norm_fwd` | 230 | 15.632 | 0.5 | 67.9 | 69.8 | 24576 | 1.00 | 186.18 | 38 | 0.1 |  |  |  |
| `_mix_rms_fwd` | 115 | 15.594 | 0.5 | 137.0 | 138.4 | 16384 | 1.00 | 124.12 | 32 | 0.0 |  |  |  |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::BFloat16, at::native::func_w...` | 245 | 14.719 | 0.4 | 63.2 | 66.7 | 528 | 0.98 | 4.00 | 32 | 2.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>,...` | 145 | 13.668 | 0.4 | 93.3 | 97.7 | 49152 | 1.00 | 372.36 | 34 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 204 | 13.436 | 0.4 | 72.7 | 79.3 | 320 | 0.96 | 2.42 | 32 | 0.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::native::BinaryFun...` | 65 | 13.395 | 0.4 | 206.0 | 207.4 | 98304 | 1.00 | 744.73 | 26 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPostprocessConvertdQ<cute::tuple<cute::C<64>, ...` | 115 | 11.498 | 0.3 | 99.3 | 103.6 | 6144 | 1.00 | 46.55 | 56 | 48.1 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 170 | 10.218 | 0.3 | 61.0 | 61.8 | 320 | 1.00 | 2.42 | 28 | 0.0 |  |  |  |
| `_ce_fwd` | 5 | 9.722 | 0.3 | 1965.9 | 2016.1 | 32768 | 1.00 | 248.24 | 48 | 0.1 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, float, flo...` | 765 | 9.122 | 0.3 | 5.1 | 27.1 | 2304 | 0.90 | 17.45 | 32 | 0.0 |  |  | skewed |
| `_ce_bwd` | 5 | 8.995 | 0.3 | 1815.1 | 1855.9 | 524288 | 1.00 | 3971.88 | 48 | 0.0 |  |  |  |
| `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, f...` | 465 | 8.558 | 0.3 | 18.3 | 20.3 | 528 | 0.99 | 4.00 | 32 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::bfloat16_copy_kernel_cuda(at::T...` | 770 | 8.424 | 0.3 | 6.8 | 21.1 | 2304 | 0.90 | 17.45 | 32 | 0.0 |  |  |  |
| `_widen` | 760 | 7.555 | 0.2 | 6.0 | 19.3 | 288 | 0.92 | 2.18 | 32 | 8.0 |  |  |  |
| `_value_fwd` | 60 | 6.607 | 0.2 | 110.1 | 110.8 | 6144 | 1.00 | 46.55 | 50 | 0.0 |  |  |  |
| `_value_bwd_rows` | 60 | 6.097 | 0.2 | 99.9 | 105.4 | 24576 | 1.00 | 186.18 | 32 | 4.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 170 | 5.064 | 0.2 | 30.0 | 30.8 | 320 | 1.00 | 2.42 | 32 | 2.0 |  |  |  |
| `_group_sum` | 65 | 4.909 | 0.1 | 75.3 | 78.0 | 98304 | 1.00 | 744.73 | 30 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::AUnaryFunctor<c10::BFloat16, c1...` | 185 | 4.485 | 0.1 | 2.4 | 67.0 | 384 | 1.00 | 2.91 | 32 | 0.0 |  |  | short skewed |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::Bi...` | 35 | 3.860 | 0.1 | 145.1 | 171.7 | 98256 | 0.85 | 744.36 | 18 | 0.0 |  |  |  |

## Repeated kernel chains (fusion candidates)

Back-to-back kernels on one stream (each shorter than 20 us, gaps at most 10 us) that recur as the same sequence. `span` runs from the first kernel's start to the last kernel's end; `gap share` is the part of the span between kernels (negative: the members overlap in time, e.g. programmatic dependent launch); `SM cov` is the mean grid coverage of the members; `flagged` counts members in short or under-filled classes.

| # | stream | kernels | occurrences | span us | kernel us | gap share | SM cov | flagged | total ms | % of kernel time | members |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 7 | 104 | 55.4 | 46.0 | 17% | 0.92 | 0/7 | 5.758 | 0.2 | `void cublasLt::splitKreduce_kernel<32...` -> `_widen` -> `void at::native::vectorized_elementwi...` -> `_widen` -> `void at::native::vectorized_elementwi...` -> `_widen` -> `void at::native::vectorized_elementwi...` |
| 2 | 7 | 15 | 10 | 302.0 | 277.0 | 8% | 0.98 | 0/15 | 3.020 | 0.1 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 3 | 7 | 3 | 115 | 23.7 | 20.6 | 13% | 0.90 | 0/3 | 2.721 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 4 | 7 | 5 | 100 | 17.7 | 7.5 | 58% | 0.04 | 5/5 | 1.773 | 0.1 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 5 | 7 | 5 | 60 | 29.0 | 23.4 | 19% | 0.72 | 4/5 | 1.739 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cublasLt::splitKreduce_kernel<32...` |
| 6 | 7 | 3 | 60 | 11.6 | 8.7 | 25% | 0.98 | 2/3 | 0.697 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 7 | 7 | 16 | 5 | 129.2 | 78.3 | 39% | 0.19 | 16/16 | 0.646 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `at::native::(anonymous namespace)::fi...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` |
| 8 | 7 | 3 | 13 | 29.0 | 25.3 | 13% | 0.67 | 1/3 | 0.377 | 0.0 | `triton_red_fused_linalg_vector_norm_3` -> `triton_per_fused__to_copy_lerp_linalg...` -> `triton_poi_fused_add_div_linalg_vecto...` |
| 9 | 7 | 15 | 5 | 59.1 | 42.0 | 29% | 0.15 | 14/15 | 0.296 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::lpnorm_cleanup<float...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` |
| 10 | 7 | 16 | 5 | 55.1 | 35.1 | 36% | 0.17 | 16/16 | 0.276 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 11 | 7 | 16 | 5 | 53.1 | 36.3 | 32% | 0.13 | 16/16 | 0.265 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `at::native::(anonymous namespace)::wr...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::index_elementwise_ke...` -> `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::index_elementwise_ke...` |
| 12 | 7 | 16 | 5 | 47.6 | 30.5 | 36% | 0.21 | 16/16 | 0.238 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 13 | 7 | 9 | 5 | 45.9 | 35.7 | 22% | 0.72 | 3/9 | 0.230 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `nvjet_tst_64x8_64x16_1x1_v_bz_splitK_NNT` -> `void cublasLt::splitKreduce_kernel<32...` -> `void cutlass::Kernel2<cutlass_75_tens...` -> `_widen` -> `void at::native::vectorized_elementwi...` |
| 14 | 7 | 4 | 5 | 42.7 | 38.5 | 10% | 0.51 | 2/4 | 0.214 | 0.0 | `triton_red_fused__to_copy_add_linalg_...` -> `triton_per_fused__to_copy_lerp_linalg...` -> `triton_red_fused__to_copy_add_clamp_m...` -> `triton_red_fused__to_copy_add_clamp_m...` |
| 15 | 7 | 4 | 5 | 41.2 | 36.5 | 11% | 0.54 | 2/4 | 0.206 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::lpnorm_cleanup<c10::...` -> `void at::native::vectorized_elementwi...` |
| 16 | 7 | 14 | 5 | 40.3 | 25.3 | 37% | 0.23 | 14/14 | 0.202 | 0.0 | `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 17 | 7 | 8 | 5 | 38.2 | 23.1 | 40% | 0.34 | 8/8 | 0.191 | 0.0 | `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 18 | 7 | 6 | 5 | 20.3 | 8.9 | 56% | 0.26 | 4/6 | 0.101 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` |
| 19 | 7 | 8 | 5 | 19.1 | 11.0 | 42% | 0.02 | 8/8 | 0.095 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 20 | 7 | 5 | 5 | 12.4 | 8.0 | 36% | 0.01 | 5/5 | 0.062 | 0.0 | `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 21 | 7 | 4 | 5 | 10.8 | 7.2 | 33% | 0.36 | 4/4 | 0.054 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::index_elementwise_ke...` |
| 22 | 7 | 4 | 5 | 10.0 | 6.1 | 39% | 0.29 | 4/4 | 0.050 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` |

## Streams

| stream | kernels | busy ms | gaps ms | gaps > 1 us | median gap us |
|---:|---:|---:|---:|---:|---:|
| 7 | 11059 | 1777.498 | 470.685 | 10924 | 1.9 |
| 23 | 520 | 1525.281 | 726.045 | 519 | 23.9 |

Flags: `short` median < 5 us; `under-filled` grid covers < 50% of the SMs; `tail` 1-1.5 waves at one block per SM; `skewed` mean > 2x median (waiting inside the kernel, e.g. a collective on a lagging rank or a PDL wait; use the median); `bw-poor` < 30% of peak bandwidth (bytes model).
SM coverage and waves assume one resident block per SM; persistent kernels launch one grid per SM by design.

