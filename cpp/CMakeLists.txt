find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_FLAGS "-march=native")
check_cxx_source_compiles("
#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512DQ__) || !defined(__AVX512VL__) || !defined(__AVX512CD__)
#error MARS requires AVX-512 F/BW/DQ/VL/CD
#endif
int main() { return 0; }
" MARS_CPU_HAS_AVX512)
cmake_pop_check_state()
if(NOT MARS_CPU_HAS_AVX512)
  message(FATAL_ERROR "MARS needs an AVX-512 F/BW/DQ/VL/CD build host: it compiles with -march=native, "
                      "and this CPU lacks at least one of those features. AMX and AVX-512 VNNI are "
                      "used when present, chosen at run time (README, Requirements).")
endif()
# One static library per module; dependencies are PUBLIC, so a program links only the top module
# it uses. The layers, each linking only the ones below it:
#   core, exec, config, trace <- kernels, io <- storage <- search <- construction <- apps
# tools/check_layering.py enforces the include rules.
function(mars_module target)
 # One include root for all project code ("core/...", "io/...", "search/...",
 # including core/rabitq).
 target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
 # The public headers (include/mars/): the library implements them, and core/log.hpp uses
 # mars/log.hpp.
 target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR}/include)
 # The modules end up in libmars (a shared library) as well as in the programs: position-
 # independent, and hidden unless marked MARS_API (include/mars/version.hpp).
 set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON
                       CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
 target_compile_options(${target} PUBLIC -march=native)
 # Multiply-adds fused across statements, as GCC does in GNU mode, named so that the index files
 # do not depend on the compiler's default: clang's own (within one expression) moves the residual
 # scale factors by a few ulps. GCC 12, GCC 13 and clang 18 write the same files with it.
 target_compile_options(${target} PUBLIC -ffp-contract=fast)
 # 64-byte function alignment keeps the hot loops' placement, and so their timing, stable when
 # other code is linked in or out.
 target_compile_options(${target} PRIVATE -falign-functions=64)
endfunction()

# Vendored {fmt} 12.2.0 (.agents/third-party.md): printed lines, JSON rows and messages. Its
# headers are a system include directory, so their warnings stay out of the project's.
add_library(mars_fmt_lib STATIC third_party/fmt/src/format.cc)
target_include_directories(mars_fmt_lib SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/fmt/include)
set_target_properties(mars_fmt_lib PROPERTIES POSITION_INDEPENDENT_CODE ON
                      CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

add_library(mars_core_lib STATIC
 core/doc_format.cpp
 core/io.cpp
 core/log.cpp
 core/quantization.cpp
 core/query.cpp
 core/rabitq/fht_avx.cpp)
mars_module(mars_core_lib)
# core/print.hpp writes the programs' lines with {fmt}.
target_link_libraries(mars_core_lib PUBLIC mars_fmt_lib)

# Execution: exec::team, the workers a query runs on, and exec::pool, the threads they share.
add_library(mars_exec_lib STATIC exec/pool.cpp)
mars_module(mars_exec_lib)
target_link_libraries(mars_exec_lib PUBLIC Threads::Threads)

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
 io/bulk_read.cpp
 io/fetch.cpp
 io/load_steps.cpp
 io/striped_file.cpp
 io/fetch_job.cpp
 io/uring_reader.cpp)
mars_module(mars_io_lib)
target_link_libraries(mars_io_lib PUBLIC mars_core_lib mars_config_lib mars_exec_lib Threads::Threads)
# io_uring is required for SSD vector tiers, and liburing 2.15 is vendored, so it always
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
 # Vendored liburing 2.15 (.agents/third-party.md).
 enable_language(C)
 set(URING_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/liburing)
 add_library(mars_uring_lib STATIC
  ${URING_DIR}/src/setup.c ${URING_DIR}/src/queue.c ${URING_DIR}/src/register.c
  ${URING_DIR}/src/syscall.c ${URING_DIR}/src/version.c)
 target_include_directories(mars_uring_lib SYSTEM PUBLIC ${URING_DIR}/src/include)
 target_include_directories(mars_uring_lib PRIVATE ${URING_DIR}/src)
 target_compile_definitions(mars_uring_lib PRIVATE _GNU_SOURCE)
 target_compile_options(mars_uring_lib PRIVATE -include ${URING_DIR}/config-host.h -O3 -w)
 set_target_properties(mars_uring_lib PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON
                       C_VISIBILITY_PRESET hidden)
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
 kernels/refine/one_bit_avx512bw.cpp
 kernels/gemm/nearest.cpp
 kernels/gemm/nearest_avx512.cpp
 kernels/gemm/nearest_amx.cpp
 kernels/gemm/nearest_avx512bf16.cpp
 kernels/routing/leaf_int8.cpp
 kernels/routing/leaf_int8_vnni.cpp
 kernels/routing/leaf_int8_amx.cpp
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
set_source_files_properties(construction/knn_kernels.cpp PROPERTIES COMPILE_OPTIONS "-mamx-tile;-mamx-int8;-mavx512vpopcntdq")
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
 storage/persisted_ivf.cpp)
mars_module(mars_storage_lib)
# OpenMP from here on only in what writes an index (the tier images, the build): opening and
# searching one runs on exec teams.
target_link_libraries(mars_storage_lib PUBLIC mars_io_lib OpenMP::OpenMP_CXX)

# The query path: searcher, search flow, stages.
add_library(mars_search_lib STATIC
 search/corpus_shape.cpp
 search/ivf_store.cpp
 search/config.cpp
 search/search.cpp
 search/one_bit_index.cpp
 search/rotation.cpp
 search/searcher.cpp
 search/tuning.cpp
 search/schedule/schedule.cpp
 search/stages/query_prep/query_prep.cpp
 search/stages/routing/route.cpp
 search/stages/routing/ivf_coarse.cpp
 search/stages/routing/ivf_router.cpp
 search/stages/routing/ivf_router_builder.cpp
 search/stages/ivf_scan/ivf_scan.cpp
 search/stages/ivf_scan/leaf_owned_scan.cpp
 search/stages/ivf_scan/direct_leaf_scan.cpp
 search/stages/ivf_scan/scan_plan.cpp
 search/stages/reduce/bins.cpp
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
 construction/build_config.cpp
 construction/build_output.cpp
 construction/build_spill.cpp
 construction/build_stages.cpp
 construction/hkm.cpp
 construction/hkm_pass.cpp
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
target_link_libraries(mars_native_lib INTERFACE mars_construction_lib mars_api_lib)

# libmars: the public C++ API (include/mars/, implemented in api/) over every module. The modules
# are linked privately, so a program using libmars needs neither their headers nor -march=native;
# only MARS_API symbols are exported.
# The engine (api/engine.hpp), the load path libmars and the benchmark programs share, and the
# tuner (api/tuner.hpp) both index::tune and mars_tune run.
add_library(mars_api_lib STATIC api/calibration.cpp api/engine.cpp api/tuner.cpp)
mars_module(mars_api_lib)
target_link_libraries(mars_api_lib PUBLIC mars_construction_lib)
# The public API's code, compiled once: into libmars and into the Python module.
add_library(mars_public_objects OBJECT api/build.cpp api/cpu.cpp api/index.cpp api/inspect.cpp
            api/passages.cpp api/version.cpp)
target_include_directories(mars_public_objects PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mars_public_objects PRIVATE mars_api_lib)
target_compile_options(mars_public_objects PRIVATE -falign-functions=64)
set_target_properties(mars_public_objects PROPERTIES POSITION_INDEPENDENT_CODE ON
                      CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
add_library(mars SHARED $<TARGET_OBJECTS:mars_public_objects>)
add_library(mars::mars ALIAS mars)
target_include_directories(mars PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
                                       $<INSTALL_INTERFACE:include>)
target_link_libraries(mars PRIVATE mars_api_lib)
set_target_properties(mars PROPERTIES VERSION 0.1 SOVERSION 0
                      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
# The CPU check runs before anything needs AVX-512, so it is compiled for any x86-64 CPU.
set_source_files_properties(api/cpu.cpp PROPERTIES COMPILE_OPTIONS "-march=x86-64")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
install(TARGETS mars EXPORT marsTargets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/mars DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT marsTargets NAMESPACE mars:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mars)
file(WRITE ${CMAKE_BINARY_DIR}/marsConfig.cmake
     "include(\"\${CMAKE_CURRENT_LIST_DIR}/marsTargets.cmake\")\n")
write_basic_package_version_file(${CMAKE_BINARY_DIR}/marsConfigVersion.cmake VERSION 0.1
                                 COMPATIBILITY SameMinorVersion)
# The Python module mars._core (python/): bindings over the public API (python/src/core.cpp includes
# only <mars/...>), with the library compiled in, so the package needs no libmars. Built by
# pip / scikit-build-core (pyproject.toml), which installs the "python" component.
option(MARS_PYTHON "Build the Python module" OFF)
if(MARS_PYTHON)
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core NB_STATIC ${PROJECT_SOURCE_DIR}/python/src/core.cpp
                      $<TARGET_OBJECTS:mars_public_objects>)
  target_include_directories(_core PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(_core PRIVATE mars_api_lib)
  install(TARGETS _core LIBRARY DESTINATION mars COMPONENT python)
endif()

# The public API's example (examples/), built against libmars like any user program.
add_executable(example_search ${PROJECT_SOURCE_DIR}/examples/search.cpp)
target_link_libraries(example_search PRIVATE mars::mars)
set_target_properties(example_search PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
                      BUILD_RPATH "$ORIGIN")
install(FILES ${CMAKE_BINARY_DIR}/marsConfig.cmake ${CMAKE_BINARY_DIR}/marsConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mars)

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

add_executable(mars_search apps/mars_search.cpp apps/search_options.cpp apps/engine.cpp)
target_link_libraries(mars_search PRIVATE mars_native_lib)
set_target_properties(mars_search PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_executable(mars_tune apps/mars_tune.cpp apps/search_options.cpp apps/engine.cpp)
target_link_libraries(mars_tune PRIVATE mars_native_lib)
set_target_properties(mars_tune PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
# mars_build and mars_bundle use the public API only: it links libmars (found next to it, $ORIGIN) and {fmt}
# for its printing.
add_executable(mars_build apps/mars_build.cpp)
target_include_directories(mars_build PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mars_build PRIVATE mars::mars mars_fmt_lib)
set_target_properties(mars_build PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
                      BUILD_RPATH "$ORIGIN")
add_executable(mars_bundle apps/mars_bundle.cpp)
target_include_directories(mars_bundle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mars_bundle PRIVATE mars::mars mars_fmt_lib)
set_target_properties(mars_bundle PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
                      BUILD_RPATH "$ORIGIN")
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
 add_executable(leaf_owned_scan_test tests/leaf_owned_scan_test.cpp)
 target_link_libraries(leaf_owned_scan_test PRIVATE mars_native_lib)
 add_test(NAME leaf_owned_scan COMMAND leaf_owned_scan_test)
 set_tests_properties(leaf_owned_scan PROPERTIES TIMEOUT 120)
 # The scan threads' own rings under a tight ring limit.
 add_test(NAME leaf_owned_scan_tight COMMAND leaf_owned_scan_test MARS_URING_DEPTH=4)
 set_tests_properties(leaf_owned_scan_tight PROPERTIES TIMEOUT 120)
endif()

if(MARS_CPU_TESTS)
 add_executable(settings_test tests/settings_test.cpp)
 target_link_libraries(settings_test PRIVATE mars_native_lib)
 add_test(NAME settings COMMAND settings_test)
 add_executable(flat_store_test tests/flat_store_test.cpp)
 target_link_libraries(flat_store_test PRIVATE mars_native_lib)
 add_test(NAME flat_store COMMAND flat_store_test)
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
 add_executable(placement_order_test tests/placement_order_test.cpp)
 target_link_libraries(placement_order_test PRIVATE mars_native_lib)
 add_test(NAME placement_order COMMAND placement_order_test)
 add_executable(striped_writer_test tests/striped_writer_test.cpp)
 target_link_libraries(striped_writer_test PRIVATE mars_native_lib)
 add_test(NAME striped_writer COMMAND striped_writer_test)
 add_executable(onepass_test tests/onepass_test.cpp)
 target_link_libraries(onepass_test PRIVATE mars_native_lib)
 add_test(NAME onepass COMMAND onepass_test)
 add_executable(build_stages_test tests/build_stages_test.cpp)
 target_link_libraries(build_stages_test PRIVATE mars_native_lib)
 add_test(NAME build_stages COMMAND build_stages_test)
 add_executable(knn_kernels_test tests/knn_kernels_test.cpp)
 target_link_libraries(knn_kernels_test PRIVATE mars_native_lib)
 add_test(NAME knn_kernels COMMAND knn_kernels_test)
 add_executable(mars_build_test tests/mars_build_test.cpp)
 target_link_libraries(mars_build_test PRIVATE mars_native_lib)
 add_test(NAME mars_build COMMAND mars_build_test)
 # The golden end-to-end test (tests/golden_test.cpp): `golden_test cpp/tests/golden --update`
 # rewrites the stored files on purpose.
 add_executable(golden_test tests/golden_test.cpp)
 target_link_libraries(golden_test PRIVATE mars_native_lib)
 add_test(NAME golden COMMAND golden_test ${PROJECT_SOURCE_DIR}/cpp/tests/golden)
 # The public API on the golden corpus, through libmars only.
 add_executable(api_test tests/api_test.cpp)
 target_link_libraries(api_test PRIVATE mars::mars)
 add_test(NAME api COMMAND api_test ${PROJECT_SOURCE_DIR}/cpp/tests/golden)
 set_tests_properties(api PROPERTIES TIMEOUT 300)
 add_executable(bundle_test tests/bundle_test.cpp)
 target_link_libraries(bundle_test PRIVATE mars_native_lib)
 add_test(NAME bundle COMMAND bundle_test)
 add_executable(ivf_router_test tests/ivf_router_test.cpp)
 target_link_libraries(ivf_router_test PRIVATE mars_native_lib)
 add_test(NAME ivf_router COMMAND ivf_router_test)
 set_tests_properties(ivf_router PROPERTIES TIMEOUT 300)
 add_executable(rescale_test tests/rescale_test.cpp)
 target_link_libraries(rescale_test PRIVATE mars_native_lib)
 add_test(NAME rescale COMMAND rescale_test)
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
 # Many small ranges on the small test corpus.
 add_test(NAME leaf_scan_narrow COMMAND leaf_owned_scan_test narrow)
 set_tests_properties(leaf_scan_narrow PROPERTIES TIMEOUT 180)
endif()

if(MARS_CPU_TESTS)
endif()
