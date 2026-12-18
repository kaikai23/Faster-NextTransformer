# Kernel utilization (timing_profile.trace.json)

- device 0 (NVIDIA H100 80GB HBM3), SMs: 132, peak bandwidth used for ratios: 3.35 TB/s
- window 1903.505 ms, 11585 kernels (6 per ms), 175 kernel classes, 2 streams
- GPU busy (union of kernels): 1840.979 ms = 96.7% of the window; sum of kernel durations 2563.694 ms
- kernel time in `short` classes: 8.631 ms (0.3%), 2077 launches
- kernel time in `under-filled` classes: 875.196 ms (34.1%), 2198 launches
- kernel time in `tail` classes: 0.014 ms (0.0%), 5 launches
- kernel time in `skewed` classes: 13.669 ms (0.5%), 980 launches

## Kernel classes (by total time)

| kernel | calls | total ms | % | median us | p90 us | blocks | SM cov | waves | regs | smem KB | GB/s | % peak BW | flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 350 | 569.206 | 22.2 | 1500.7 | 2238.8 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NTN` | 230 | 311.205 | 12.1 | 1443.5 | 1530.2 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `nvjet_tst_192x192_64x4_1x2_h_bz_coopB_TNN` | 690 | 281.827 | 11.0 | 221.4 | 810.1 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NNN` | 580 | 228.985 | 8.9 | 253.9 | 857.9 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 65 | 156.098 | 6.1 | 2424.8 | 2869.7 | 16 | 0.12 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)` | 101 | 142.163 | 5.5 | 827.7 | 4531.4 | 16 | 0.11 | 0.12 | 96 | 101.4 |  |  | under-filled |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<flash::Collec...` | 115 | 119.193 | 4.6 | 1022.5 | 1132.6 | 3072 | 1.00 | 23.27 | 168 | 195.0 |  |  |  |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_splitK_NTN` | 460 | 118.497 | 4.6 | 199.4 | 384.7 | 128 | 0.97 | 0.97 | 168 | 184.1 |  |  |  |
| `nvjet_tst_192x192_64x3_2x1_v_bz_coopB_NNN` | 165 | 108.134 | 4.2 | 835.4 | 983.1 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `_relu2_bwd` | 115 | 47.159 | 1.8 | 398.3 | 434.7 | 24576 | 1.00 | 186.18 | 40 | 0.0 |  |  |  |
| `_mix_rms_bwd` | 115 | 42.362 | 1.7 | 369.8 | 378.8 | 16384 | 1.00 | 124.12 | 48 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::Collec...` | 115 | 39.428 | 1.5 | 339.0 | 354.8 | 132 | 1.00 | 1.00 | 168 | 163.0 |  |  |  |
| `_relu2_fwd` | 115 | 30.241 | 1.2 | 263.1 | 263.7 | 24576 | 1.00 | 186.18 | 31 | 0.0 |  |  |  |
| `_rope_norm_bwd` | 230 | 25.215 | 1.0 | 107.0 | 118.2 | 24576 | 1.00 | 186.18 | 64 | 0.0 |  |  |  |
| `nvjet_tst_192x192_64x4_1x1_v_bz_coopB_TNN` | 5 | 21.968 | 0.9 | 4407.4 | 4415.6 | 132 | 1.00 | 1.00 | 168 | 208.2 |  |  |  |
| `nvjet_tst_192x192_64x3_1x2_h_bz_coopB_NTN` | 5 | 21.107 | 0.8 | 4232.2 | 4246.2 | 132 | 1.00 | 1.00 | 168 | 184.2 |  |  |  |
| `_add_rms_fwd` | 115 | 20.708 | 0.8 | 180.3 | 183.0 | 16384 | 1.00 | 124.12 | 33 | 0.0 |  |  |  |
| `_add_rms_bwd` | 115 | 16.845 | 0.7 | 144.4 | 155.4 | 16384 | 1.00 | 124.12 | 40 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPreprocess<cute::tuple<cute::C<64>, cute::C<12...` | 115 | 16.422 | 0.6 | 143.4 | 148.3 | 6144 | 1.00 | 46.55 | 64 | 0.0 |  |  |  |
| `_sum_paths` | 115 | 15.754 | 0.6 | 138.6 | 140.5 | 6144 | 1.00 | 46.55 | 48 | 0.0 |  |  |  |
| `_rope_norm_fwd` | 230 | 15.619 | 0.6 | 67.8 | 69.8 | 24576 | 1.00 | 186.18 | 38 | 0.1 |  |  |  |
| `_mix_rms_fwd` | 115 | 15.574 | 0.6 | 136.9 | 138.1 | 16384 | 1.00 | 124.12 | 32 | 0.0 |  |  |  |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::BFloat16, at::native::func_w...` | 245 | 14.786 | 0.6 | 62.6 | 65.8 | 528 | 0.98 | 4.00 | 32 | 2.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::native::BinaryFun...` | 65 | 14.073 | 0.5 | 216.6 | 217.8 | 98304 | 1.00 | 744.73 | 26 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>,...` | 145 | 13.739 | 0.5 | 93.4 | 99.4 | 49152 | 1.00 | 372.36 | 34 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 204 | 13.379 | 0.5 | 71.7 | 79.6 | 320 | 0.96 | 2.42 | 32 | 0.0 |  |  |  |
| `void cutlass::device_kernel<flash::FlashAttnBwdPostprocessConvertdQ<cute::tuple<cute::C<64>, ...` | 115 | 11.420 | 0.4 | 97.3 | 104.4 | 6144 | 1.00 | 46.55 | 56 | 48.1 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 170 | 10.243 | 0.4 | 61.1 | 61.9 | 320 | 1.00 | 2.42 | 28 | 0.0 |  |  |  |
| `_ce_fwd` | 5 | 9.805 | 0.4 | 1965.6 | 1969.0 | 32768 | 1.00 | 248.24 | 48 | 0.1 |  |  |  |
| `_ce_bwd` | 5 | 9.054 | 0.4 | 1814.4 | 1816.5 | 524288 | 1.00 | 3971.88 | 48 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, float, flo...` | 765 | 9.049 | 0.4 | 5.1 | 27.1 | 2304 | 0.90 | 17.45 | 32 | 0.0 |  |  | skewed |
| `void at::native::vectorized_elementwise_kernel<8, at::native::bfloat16_copy_kernel_cuda(at::T...` | 770 | 8.433 | 0.3 | 6.8 | 21.1 | 2304 | 0.90 | 17.45 | 32 | 0.0 |  |  |  |
| `_widen` | 760 | 7.580 | 0.3 | 6.1 | 19.1 | 288 | 0.92 | 2.18 | 32 | 8.0 |  |  |  |
| `_value_fwd` | 60 | 6.621 | 0.3 | 110.3 | 110.9 | 6144 | 1.00 | 46.55 | 50 | 0.0 |  |  |  |
| `_value_bwd_rows` | 60 | 5.998 | 0.2 | 99.4 | 100.3 | 24576 | 1.00 | 186.18 | 32 | 4.0 |  |  |  |
| `void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, f...` | 465 | 5.371 | 0.2 | 8.0 | 20.1 | 528 | 0.99 | 4.00 | 32 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous name...` | 170 | 5.097 | 0.2 | 30.2 | 31.0 | 320 | 1.00 | 2.42 | 32 | 2.0 |  |  |  |
| `_group_sum` | 65 | 4.931 | 0.2 | 75.7 | 77.3 | 98304 | 1.00 | 744.73 | 30 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<8, at::native::AUnaryFunctor<c10::BFloat16, c1...` | 185 | 4.480 | 0.2 | 2.2 | 66.5 | 384 | 1.00 | 2.91 | 32 | 0.0 |  |  | short skewed |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::Bi...` | 35 | 3.895 | 0.2 | 146.7 | 172.9 | 98256 | 0.85 | 744.36 | 18 | 0.0 |  |  |  |

## Repeated kernel chains (fusion candidates)

Back-to-back kernels on one stream (each shorter than 20 us, gaps at most 10 us) that recur as the same sequence. `span` runs from the first kernel's start to the last kernel's end; `gap share` is the part of the span between kernels (negative: the members overlap in time, e.g. programmatic dependent launch); `SM cov` is the mean grid coverage of the members; `flagged` counts members in short or under-filled classes.

| # | stream | kernels | occurrences | span us | kernel us | gap share | SM cov | flagged | total ms | % of kernel time | members |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 7 | 115 | 43.8 | 36.0 | 18% | 0.92 | 0/7 | 5.038 | 0.2 | `void cublasLt::splitKreduce_kernel<32...` -> `_widen` -> `void at::native::vectorized_elementwi...` -> `_widen` -> `void at::native::vectorized_elementwi...` -> `_widen` -> `void at::native::vectorized_elementwi...` |
| 2 | 7 | 15 | 10 | 306.1 | 281.2 | 8% | 0.98 | 0/15 | 3.061 | 0.1 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 3 | 7 | 3 | 110 | 23.7 | 20.7 | 13% | 0.90 | 0/3 | 2.609 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 4 | 7 | 5 | 100 | 17.7 | 7.7 | 56% | 0.04 | 5/5 | 1.767 | 0.1 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 5 | 7 | 5 | 60 | 27.3 | 22.8 | 17% | 0.72 | 4/5 | 1.639 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cublasLt::splitKreduce_kernel<32...` |
| 6 | 7 | 3 | 58 | 11.8 | 8.8 | 25% | 0.98 | 2/3 | 0.682 | 0.0 | `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 7 | 7 | 16 | 5 | 132.8 | 81.6 | 39% | 0.19 | 16/16 | 0.664 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `at::native::(anonymous namespace)::fi...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` |
| 8 | 7 | 3 | 10 | 28.8 | 26.2 | 9% | 0.67 | 1/3 | 0.288 | 0.0 | `triton_red_fused_linalg_vector_norm_3` -> `triton_per_fused__to_copy_lerp_linalg...` -> `triton_poi_fused_add_div_linalg_vecto...` |
| 9 | 7 | 16 | 5 | 55.4 | 35.6 | 36% | 0.17 | 16/16 | 0.277 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 10 | 7 | 16 | 5 | 55.1 | 38.3 | 30% | 0.13 | 16/16 | 0.275 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `at::native::(anonymous namespace)::wr...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::index_elementwise_ke...` -> `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::index_elementwise_ke...` |
| 11 | 7 | 16 | 5 | 50.2 | 32.9 | 34% | 0.21 | 16/16 | 0.251 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::cuda::cub::calc_block_sums<5...` -> `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` |
| 12 | 7 | 9 | 5 | 46.6 | 35.5 | 24% | 0.72 | 3/9 | 0.233 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `nvjet_tst_64x8_64x16_1x1_v_bz_splitK_NNT` -> `void cublasLt::splitKreduce_kernel<32...` -> `void cutlass::Kernel2<cutlass_75_tens...` -> `_widen` -> `void at::native::vectorized_elementwi...` |
| 13 | 7 | 14 | 5 | 42.6 | 27.7 | 35% | 0.23 | 14/14 | 0.213 | 0.0 | `void at::native::index_elementwise_ke...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at_cuda_detail::cub::DeviceScanI...` -> `void at_cuda_detail::cub::DeviceScanK...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 14 | 7 | 4 | 5 | 41.5 | 37.5 | 10% | 0.54 | 2/4 | 0.207 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::(anonymous namespace...` -> `void at::native::lpnorm_cleanup<c10::...` -> `void at::native::vectorized_elementwi...` |
| 15 | 7 | 8 | 5 | 39.7 | 24.3 | 39% | 0.34 | 8/8 | 0.199 | 0.0 | `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 16 | 7 | 14 | 5 | 39.2 | 24.3 | 38% | 0.09 | 14/14 | 0.196 | 0.0 | `void at::native::lpnorm_cleanup<float...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` |
| 17 | 7 | 4 | 4 | 43.5 | 39.3 | 10% | 0.51 | 2/4 | 0.174 | 0.0 | `triton_red_fused__to_copy_add_linalg_...` -> `triton_per_fused__to_copy_lerp_linalg...` -> `triton_red_fused__to_copy_add_clamp_m...` -> `triton_red_fused__to_copy_add_clamp_m...` |
| 18 | 7 | 8 | 5 | 19.6 | 11.7 | 40% | 0.02 | 8/8 | 0.098 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 19 | 7 | 6 | 5 | 19.0 | 8.4 | 56% | 0.26 | 4/6 | 0.095 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` |
| 20 | 7 | 5 | 5 | 12.9 | 8.3 | 36% | 0.01 | 5/5 | 0.065 | 0.0 | `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 21 | 7 | 4 | 5 | 11.4 | 7.8 | 32% | 0.36 | 4/4 | 0.057 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::index_elementwise_ke...` |
| 22 | 7 | 4 | 5 | 9.9 | 6.1 | 39% | 0.29 | 4/4 | 0.050 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` |

## Streams

| stream | kernels | busy ms | gaps ms | gaps > 1 us | median gap us |
|---:|---:|---:|---:|---:|---:|
| 7 | 11064 | 1693.441 | 210.065 | 10842 | 1.6 |
| 23 | 521 | 870.253 | 1032.536 | 520 | 393.5 |

Flags: `short` median < 5 us; `under-filled` grid covers < 50% of the SMs; `tail` 1-1.5 waves at one block per SM; `skewed` mean > 2x median (waiting inside the kernel, e.g. a collective on a lagging rank or a PDL wait; use the median); `bw-poor` < 30% of peak bandwidth (bytes model).
SM coverage and waves assume one resident block per SM; persistent kernels launch one grid per SM by design.
