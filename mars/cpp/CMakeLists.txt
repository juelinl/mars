find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_FLAGS "-march=native")
check_cxx_source_compiles("
#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512DQ__) || !defined(__AVX512VL__) || !defined(__AVX512CD__)
#error CPU backend requires AVX-512 F/BW/DQ/VL/CD
#endif
int main() { return 0; }
" MARS_CPU_HAS_AVX512)
cmake_pop_check_state()
if(NOT MARS_CPU_HAS_AVX512)
  message(FATAL_ERROR "The CPU backend requires an AVX-512 F/BW/DQ/VL/CD build host (AMX is optional, chosen at run time; "
                      "README, Requirements). Use MARS_BUILD_CPU=OFF for a GPU-only build.")
endif()
# One static library per module; dependencies are PUBLIC, so a program links only the top module
# it uses. The layers, each linking only the ones below it:
#   core, exec, config, trace <- kernels, io <- storage <- search <- construction <- apps
# tools/check_layering.py enforces the include rules.
function(mars_module target)
 # One include root for all project code ("core/...", "io/...", "search/...",
 # including core/rabitq), plus the vendored Eigen (<Eigen/...>).
 target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen)
 target_compile_options(${target} PUBLIC -march=native)
 # 64-byte function alignment keeps the hot loops' placement, and so their timing, stable when
 # other code is linked in or out.
 target_compile_options(${target} PRIVATE -falign-functions=64)
endfunction()

# Vendored {fmt} 12.2.0 (third_party/fmt/README.md): printed lines, JSON rows and messages. Its
# headers are a system include directory, so their warnings stay out of the project's.
add_library(mars_fmt_lib STATIC third_party/fmt/src/format.cc)
target_include_directories(mars_fmt_lib SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/fmt/include)
set_target_properties(mars_fmt_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mars_core_lib STATIC
 core/io.cpp
 core/quantization.cpp
 core/query.cpp
 core/rabitq/fht_avx.cpp)
mars_module(mars_core_lib)
# core/print.hpp writes the programs' lines with {fmt}.
target_link_libraries(mars_core_lib PUBLIC mars_fmt_lib)

# Execution: exec::team, the workers a query runs on (OpenMP or exec::pool backend).
add_library(mars_exec_lib STATIC exec/pool.cpp)
mars_module(mars_exec_lib)
target_link_libraries(mars_exec_lib PUBLIC OpenMP::OpenMP_CXX Threads::Threads)

# Typed settings (MARS_* keys from a device profile file or KEY=VALUE pairs); the environment is
# not read.
add_library(mars_config_lib STATIC config/settings.cpp)
mars_module(mars_config_lib)
target_link_libraries(mars_config_lib PUBLIC mars_fmt_lib)

# Per-query trace: stage records, span timer, JSON fields.
add_library(mars_trace_lib STATIC trace/trace.cpp)
mars_module(mars_trace_lib)
target_link_libraries(mars_trace_lib PUBLIC mars_fmt_lib)

# Reads: fetch modes, io_uring, aligned read buffers.
add_library(mars_io_lib STATIC
 io/aligned_buffer_pool.cpp
 io/bulk_read.cpp
 io/fetch.cpp
 io/load_steps.cpp
 io/striped_file.cpp
 io/fetch_job.cpp
 io/uring_reader.cpp)
mars_module(mars_io_lib)
target_link_libraries(mars_io_lib PUBLIC mars_core_lib mars_config_lib mars_exec_lib OpenMP::OpenMP_CXX Threads::Threads)
# io_uring is required: every SSD read path uses it, and liburing 2.15 is vendored, so it always
# builds. There is no pread-only build, since an io_uring fetch mode silently reading with pread
# would mislabel results.
if(DEFINED MARS_CPU_URING AND NOT MARS_CPU_URING)
 message(FATAL_ERROR "MARS_CPU_URING=OFF is no longer supported: io_uring is required (vendored liburing)")
endif()
option(MARS_SYSTEM_URING "Link the system liburing (>= 2.4) instead of third_party/liburing" OFF)
if(MARS_SYSTEM_URING)
 find_path(URING_INCLUDE_DIR liburing.h REQUIRED)
 find_library(URING_LIBRARY uring REQUIRED)
 add_library(mars_uring_lib INTERFACE)
 target_include_directories(mars_uring_lib INTERFACE ${URING_INCLUDE_DIR})
 target_link_libraries(mars_uring_lib INTERFACE ${URING_LIBRARY})
else()
 # Vendored liburing 2.15 (third_party/README.md).
 enable_language(C)
 set(URING_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/liburing)
 add_library(mars_uring_lib STATIC
  ${URING_DIR}/src/setup.c ${URING_DIR}/src/queue.c ${URING_DIR}/src/register.c
  ${URING_DIR}/src/syscall.c ${URING_DIR}/src/version.c)
 target_include_directories(mars_uring_lib SYSTEM PUBLIC ${URING_DIR}/src/include)
 target_include_directories(mars_uring_lib PRIVATE ${URING_DIR}/src)
 target_compile_definitions(mars_uring_lib PRIVATE _GNU_SOURCE)
 target_compile_options(mars_uring_lib PRIVATE -include ${URING_DIR}/config-host.h -O3 -w)
 set_target_properties(mars_uring_lib PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endif()
target_link_libraries(mars_io_lib PUBLIC mars_uring_lib)


# Pure compute kernels (kernels/): depend on core only.
add_library(mars_kernels_lib STATIC
 kernels/rerank/residual.cpp
 kernels/rerank/residual_fp32_avx512.cpp
 kernels/rerank/residual_fp64_scalar.cpp
 kernels/rerank/residual_int16_vnni.cpp
 kernels/rerank/residual_int8_amx.cpp
 kernels/refine/one_bit_amx.cpp
 kernels/refine/one_bit_vnni.cpp
 kernels/gemm/nearest.cpp
 kernels/gemm/nearest_avx512.cpp
 kernels/gemm/nearest_amx.cpp
 kernels/gemm/nearest_avx512bf16.cpp
 kernels/routing/leaf_int8.cpp
 kernels/routing/leaf_int8_vnni.cpp
 kernels/routing/leaf_int8_amx.cpp
 kernels/signs/unpack_signs_scalar.cpp
 kernels/signs/unpack_signs_avx512.cpp
 kernels/plan.cpp
 kernels/registry.cpp)
mars_module(mars_kernels_lib)
# Instruction sets beyond the build host's -march=native; dispatch is at run time.
set_source_files_properties(kernels/rerank/residual_int16_vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx512vnni;-mavx512bw")
set_source_files_properties(kernels/rerank/residual_int8_amx.cpp PROPERTIES COMPILE_OPTIONS "-mamx-tile;-mamx-int8;-mavx512bw")
# AMX CPUs all have AVX-512 VBMI (the sign decoder's byte permute).
set_source_files_properties(kernels/refine/one_bit_amx.cpp PROPERTIES COMPILE_OPTIONS "-mamx-tile;-mamx-int8;-mavx512bw;-mavx512vbmi")
# Cascade Lake has VNNI but not VBMI: the VNNI refinement decodes signs with AVX-512 BW only.
set_source_files_properties(kernels/refine/one_bit_vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx512vnni;-mavx512bw")
set_source_files_properties(kernels/gemm/nearest_amx.cpp PROPERTIES COMPILE_OPTIONS "-mamx-tile;-mamx-bf16")
set_source_files_properties(kernels/routing/leaf_int8_vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx512vnni;-mavx512bw")
set_source_files_properties(kernels/routing/leaf_int8_amx.cpp PROPERTIES COMPILE_OPTIONS "-mamx-tile;-mamx-int8")
# The placement kNN graph's Chamfer kernels (kernels/chamfer/chamfer.hpp): AMX-INT8, AMX-BF16 and
# AVX-512 popcount, chosen at run time. Only construction/knn_kernels.cpp is compiled with them;
# knn_graph.cpp has a portable one.
set_source_files_properties(construction/knn_kernels.cpp PROPERTIES COMPILE_OPTIONS "-mamx-tile;-mamx-int8;-mamx-bf16;-mavx512bf16;-mavx512vpopcntdq")
# The LUT Chamfer scorer: AVX-512BW only (CPUs without VPOPCNTDQ run it).
set_source_files_properties(construction/knn_lut.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw")
# The mean start's int16 inner product: AVX-512 VNNI.
set_source_files_properties(construction/mean_dot_vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vnni")
set_source_files_properties(kernels/gemm/nearest_avx512bf16.cpp PROPERTIES COMPILE_OPTIONS "-mavx512bf16")
# The placement orders round their float32 distances exactly as numpy does, so that they match a
# numpy reference: no fused multiply-adds.
set_source_files_properties(construction/placement_order.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_link_libraries(mars_kernels_lib PUBLIC mars_core_lib)

# On-disk formats and the IVF tier: bundle, persisted IVF and its caches.
add_library(mars_storage_lib STATIC
 storage/bundle.cpp
 storage/ivf_lookup.cpp
 storage/partition_prefetch.cpp
 storage/persisted_ivf.cpp)
mars_module(mars_storage_lib)
target_link_libraries(mars_storage_lib PUBLIC mars_io_lib)

# The query path: searcher, search flow, stages.
add_library(mars_search_lib STATIC
 search/index.cpp
 search/ivf_tier.cpp
 search/search.cpp
 search/searcher.cpp
 search/schedule/schedule.cpp
 search/schedule/coroutine/pipeline.cpp
 search/stages/query_prep/query_prep.cpp
 search/stages/routing/route.cpp
 search/stages/routing/ivf_pg.cpp
 search/stages/routing/ivf_coarse.cpp
 search/stages/routing/ivf_router.cpp
 search/stages/routing/ivf_router_builder.cpp
 search/stages/routing/rabitq_ivf.cpp
 search/stages/routing/rabitq_ivf_builder.cpp
 search/stages/ivf_scan/ivf_scan.cpp
 search/stages/ivf_scan/bucket_owned_scan.cpp
 search/stages/ivf_scan/direct_cluster_scan.cpp
 search/stages/ivf_scan/scan_plan.cpp
 search/stages/reduce/partitioned.cpp
 search/stages/reduce/bins.cpp
 search/stages/reduce/sorted_merge.cpp
 search/stages/doc_filter/adaptive_shortlist.cpp
 search/stages/doc_filter/doc_filter.cpp
 search/stages/doc_filter/flat_store.cpp
 search/stages/doc_filter/shortlist.cpp
 search/stages/rerank/progressive.cpp
 search/stages/rerank/residual_store.cpp
 search/stages/rerank/residual_format.cpp
 search/stages/rerank/rerank.cpp)
mars_module(mars_search_lib)
target_link_libraries(mars_search_lib PUBLIC mars_storage_lib mars_kernels_lib mars_trace_lib ${CMAKE_DL_LIBS})

# Index construction (mars_build).
add_library(mars_construction_lib STATIC
 construction/bundle_build.cpp
 construction/hkm.cpp
 construction/hkm_pass.cpp
 construction/ivf_lookup_build.cpp
 construction/knn_graph.cpp
 construction/knn_kernels.cpp
 construction/knn_lut.cpp
 construction/mean_nndescent.cpp
 construction/mean_dot_vnni.cpp
 construction/onepass_build.cpp
 construction/packed_ivf.cpp
 construction/placement_order.cpp
 construction/raw_reader.cpp)
mars_module(mars_construction_lib)
target_link_libraries(mars_construction_lib PUBLIC mars_search_lib)

# Everything the CPU programs and tests use.
add_library(mars_native_lib INTERFACE)
target_link_libraries(mars_native_lib INTERFACE mars_construction_lib)

option(MARS_CPU_TESTS "Build CPU correctness tests" ON)
if(MARS_CPU_TESTS)
 # Module dependency rules (the layers above).
 find_package(Python3 COMPONENTS Interpreter)
 if(Python3_Interpreter_FOUND)
  add_test(NAME layering COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/check_layering.py)
 endif()
 add_executable(fetch_trickle_test tests/fetch_trickle_test.cpp)
 target_link_libraries(fetch_trickle_test PRIVATE mars_native_lib)
 add_test(NAME fetch_trickle COMMAND fetch_trickle_test)
 set_tests_properties(fetch_trickle PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
 add_executable(uring_reader_test tests/uring_reader_test.cpp)
 target_link_libraries(uring_reader_test PRIVATE mars_native_lib)
 add_test(NAME uring_reader COMMAND uring_reader_test)
 set_tests_properties(uring_reader PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)

 add_executable(coarse_select_test tests/coarse_select_test.cpp)
 target_link_libraries(coarse_select_test PRIVATE mars_native_lib)
 add_test(NAME coarse_select COMMAND coarse_select_test)
 add_executable(exec_team_test tests/exec_team_test.cpp)
 target_link_libraries(exec_team_test PRIVATE mars_exec_lib mars_core_lib)
 add_test(NAME exec_team COMMAND exec_team_test)
 set_tests_properties(exec_team PROPERTIES TIMEOUT 30)
 add_executable(stage2_batch_test tests/stage2_batch_test.cpp)
 target_link_libraries(stage2_batch_test PRIVATE mars_native_lib)
 add_test(NAME stage2_batch COMMAND stage2_batch_test)
endif()

add_executable(mars_search apps/mars_search.cpp apps/search_options.cpp)
target_link_libraries(mars_search PRIVATE mars_native_lib)
set_target_properties(mars_search PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_executable(mars_build apps/mars_build.cpp)
target_link_libraries(mars_build PRIVATE mars_native_lib)
set_target_properties(mars_build PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_executable(mars_bundle apps/mars_bundle.cpp)
target_link_libraries(mars_bundle PRIVATE mars_native_lib)
set_target_properties(mars_bundle PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(MARS_CPU_TESTS)
 add_executable(shortlist_test tests/shortlist_test.cpp)
 target_link_libraries(shortlist_test PRIVATE mars_native_lib)
 add_test(NAME shortlist COMMAND shortlist_test)
 add_executable(residual_store_test tests/residual_store_test.cpp)
 target_link_libraries(residual_store_test PRIVATE mars_native_lib)
 add_test(NAME residual_store COMMAND residual_store_test)
 add_executable(residual_planes_test tests/residual_planes_test.cpp)
 target_link_libraries(residual_planes_test PRIVATE mars_native_lib)
 add_test(NAME residual_planes COMMAND residual_planes_test)
 add_executable(raw_reader_test tests/raw_reader_test.cpp)
 target_link_libraries(raw_reader_test PRIVATE mars_native_lib)
 add_test(NAME raw_reader COMMAND raw_reader_test)
 add_executable(open_loop_test tests/open_loop_test.cpp)
 target_link_libraries(open_loop_test PRIVATE mars_native_lib)
 add_test(NAME open_loop COMMAND open_loop_test)
endif()

if(MARS_CPU_TESTS)
 add_executable(nearest_test tests/nearest_test.cpp)
 target_link_libraries(nearest_test PRIVATE mars_native_lib)
 add_test(NAME nearest COMMAND nearest_test)
endif()

if(MARS_CPU_TESTS)
 add_executable(persisted_ivf_test tests/persisted_ivf_test.cpp)
 target_link_libraries(persisted_ivf_test PRIVATE mars_native_lib)
 add_test(NAME persisted_ivf COMMAND persisted_ivf_test)
endif()

if(MARS_CPU_TESTS)
 add_executable(bucket_owned_scan_test tests/bucket_owned_scan_test.cpp)
 target_link_libraries(bucket_owned_scan_test PRIVATE mars_native_lib)
 add_test(NAME bucket_owned_scan COMMAND bucket_owned_scan_test)
 set_tests_properties(bucket_owned_scan PROPERTIES TIMEOUT 120)
 # The inline fetch mode (the default: the scan threads' own rings) under a tight ring limit, and
 # the pread mode.
 add_test(NAME bucket_owned_scan_inline_tight
          COMMAND bucket_owned_scan_test MARS_FETCH_BACKEND=inline MARS_URING_DEPTH=4)
 set_tests_properties(bucket_owned_scan_inline_tight PROPERTIES TIMEOUT 120)
 add_test(NAME bucket_owned_scan_pread COMMAND bucket_owned_scan_test MARS_FETCH_BACKEND=pread)
 set_tests_properties(bucket_owned_scan_pread PROPERTIES TIMEOUT 120)
endif()

if(MARS_CPU_TESTS)
 add_executable(token_score_runs_test tests/token_score_runs_test.cpp)
 target_link_libraries(token_score_runs_test PRIVATE mars_native_lib)
 add_test(NAME token_score_runs COMMAND token_score_runs_test)
 # The pread partition loader with the load-all barrier before the scan.
 add_test(NAME bucket_fetch_barrier COMMAND bucket_owned_scan_test barrier MARS_FETCH_BACKEND=pread)
 set_tests_properties(bucket_fetch_barrier PROPERTIES TIMEOUT 180)
 add_executable(settings_test tests/settings_test.cpp)
 target_link_libraries(settings_test PRIVATE mars_native_lib)
 add_test(NAME settings COMMAND settings_test)
 add_executable(flat_store_test tests/flat_store_test.cpp)
 target_link_libraries(flat_store_test PRIVATE mars_native_lib)
 add_test(NAME flat_store COMMAND flat_store_test)
 set(flat_backends pread)
 foreach(backend ${flat_backends})
  add_test(NAME flat_store_${backend} COMMAND flat_store_test MARS_FETCH_BACKEND=${backend})
 endforeach()
 add_executable(fastscan_amx_test tests/fastscan_amx_test.cpp)
 target_link_libraries(fastscan_amx_test PRIVATE mars_native_lib)
 add_test(NAME fastscan_amx COMMAND fastscan_amx_test)
 add_executable(kernels_test tests/kernels_test.cpp)
 target_link_libraries(kernels_test PRIVATE mars_native_lib)
 add_test(NAME kernels COMMAND kernels_test)
 add_executable(residual_kernel_test tests/residual_kernel_test.cpp)
 target_link_libraries(residual_kernel_test PRIVATE mars_native_lib)
 add_test(NAME residual_kernel COMMAND residual_kernel_test)
 add_executable(refine_amx_test tests/refine_amx_test.cpp)
 target_link_libraries(refine_amx_test PRIVATE mars_native_lib)
 add_test(NAME refine_amx COMMAND refine_amx_test)
 add_executable(refine_vnni_test tests/refine_vnni_test.cpp)
 target_link_libraries(refine_vnni_test PRIVATE mars_native_lib)
 add_test(NAME refine_vnni COMMAND refine_vnni_test)
 add_executable(ivf_flat_test tests/ivf_flat_test.cpp)
 target_link_libraries(ivf_flat_test PRIVATE mars_native_lib)
 add_test(NAME ivf_flat COMMAND ivf_flat_test)
 add_executable(placement_order_test tests/placement_order_test.cpp)
 target_link_libraries(placement_order_test PRIVATE mars_native_lib)
 add_test(NAME placement_order COMMAND placement_order_test)
 add_executable(striped_writer_test tests/striped_writer_test.cpp)
 target_link_libraries(striped_writer_test PRIVATE mars_native_lib)
 add_test(NAME striped_writer COMMAND striped_writer_test)
 add_executable(onepass_test tests/onepass_test.cpp)
 target_link_libraries(onepass_test PRIVATE mars_native_lib)
 add_test(NAME onepass COMMAND onepass_test)
 add_executable(knn_kernels_test tests/knn_kernels_test.cpp)
 target_link_libraries(knn_kernels_test PRIVATE mars_native_lib)
 add_test(NAME knn_kernels COMMAND knn_kernels_test)
 add_executable(mars_build_test tests/mars_build_test.cpp)
 target_link_libraries(mars_build_test PRIVATE mars_native_lib)
 add_test(NAME mars_build COMMAND mars_build_test)
 add_executable(bundle_test tests/bundle_test.cpp)
 target_link_libraries(bundle_test PRIVATE mars_native_lib)
 add_test(NAME bundle COMMAND bundle_test)
 add_executable(rabitq_ivf_test tests/rabitq_ivf_test.cpp)
 target_link_libraries(rabitq_ivf_test PRIVATE mars_native_lib)
 add_test(NAME rabitq_ivf COMMAND rabitq_ivf_test)
 add_executable(ivf_router_test tests/ivf_router_test.cpp)
 target_link_libraries(ivf_router_test PRIVATE mars_native_lib)
 add_test(NAME ivf_router COMMAND ivf_router_test)
 set_tests_properties(ivf_router PROPERTIES TIMEOUT 300)
 add_executable(rescale_test tests/rescale_test.cpp)
 target_link_libraries(rescale_test PRIVATE mars_native_lib)
 add_test(NAME rescale COMMAND rescale_test)
 add_executable(max_update_test tests/max_update_test.cpp)
target_link_libraries(max_update_test PRIVATE mars_native_lib)
add_test(NAME max_update COMMAND max_update_test)
add_executable(bits1_scan_test tests/bits1_scan_test.cpp)
 target_link_libraries(bits1_scan_test PRIVATE mars_native_lib)
 add_test(NAME bits1_scan COMMAND bits1_scan_test)
add_executable(bins_group_test tests/bins_group_test.cpp)
 target_link_libraries(bins_group_test PRIVATE mars_native_lib)
 add_test(NAME bins_group COMMAND bins_group_test)
add_executable(bits4_scan_test tests/bits4_scan_test.cpp)
 target_link_libraries(bits4_scan_test PRIVATE mars_native_lib)
 add_test(NAME bits4_scan COMMAND bits4_scan_test)
add_executable(fused_reduce_test tests/fused_reduce_test.cpp)
 target_link_libraries(fused_reduce_test PRIVATE mars_native_lib)
 add_test(NAME fused_reduce COMMAND fused_reduce_test)
add_executable(state32_reduce_test tests/state32_reduce_test.cpp)
 target_link_libraries(state32_reduce_test PRIVATE mars_native_lib)
 add_test(NAME state32_reduce COMMAND state32_reduce_test)
add_executable(partitioned_score_runs_test tests/partitioned_score_runs_test.cpp)
 target_link_libraries(partitioned_score_runs_test PRIVATE mars_native_lib)
 add_test(NAME partitioned_score_runs COMMAND partitioned_score_runs_test)
 # Both MARS_IVF_REDUCE configurations (ours and WARP's sorted-list merge), end to end; the
 # partitioned reduction over the csr regroup (the library default and exact path, the baseline
 # of mars_search's bins16), and the scalar epilogue over it.
 foreach(reduce merge partitioned)
  add_test(NAME bucket_reduce_${reduce} COMMAND bucket_owned_scan_test MARS_IVF_REDUCE=${reduce})
  set_tests_properties(bucket_reduce_${reduce} PROPERTIES TIMEOUT 180)
 endforeach()
 add_test(NAME bucket_reduce_partitioned_scalar
          COMMAND bucket_owned_scan_test scalar MARS_IVF_REDUCE=partitioned)
 set_tests_properties(bucket_reduce_partitioned_scalar PROPERTIES TIMEOUT 180)
 # Many small ranges on the small test corpus.
 add_test(NAME bucket_reduce_partitioned_narrow
          COMMAND bucket_owned_scan_test narrow MARS_IVF_REDUCE=partitioned)
 set_tests_properties(bucket_reduce_partitioned_narrow PROPERTIES TIMEOUT 180)
endif()

if(MARS_CPU_TESTS)
 add_executable(aligned_buffer_pool_test tests/aligned_buffer_pool_test.cpp)
 target_link_libraries(aligned_buffer_pool_test PRIVATE mars_native_lib)
 add_test(NAME aligned_buffer_pool COMMAND aligned_buffer_pool_test)
endif()
