# Builds upstream EMVB (perf_emvb, its faiss fork, cnpy) and the adapter mvr_emvb with the same compiler flags.
# setup.sh fetches upstream/ and upstream/external/* at the pinned commits and applies patches/ first.
cmake_minimum_required(VERSION 3.23.1)
project(EMVB_MVR CXX C)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(CMAKE_CXX_EXTENSIONS YES)
if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif ()
# upstream/CMakeLists.txt sets these for its own targets; mvr_emvb gets the identical set so that its scores are the
# same floats as perf_emvb's (-ffast-math): see the byte-for-byte check in REPRODUCE.md
set(EMVB_C_FLAGS "-O3 -ffast-math -march=native -mavx512f -mavx512vl -mavx512bw -funroll-loops -fopenmp -g")
set(EMVB_CXX_FLAGS "${EMVB_C_FLAGS} -ggdb -Wall -Wextra -Wno-missing-braces")
find_package(MKL CONFIG REQUIRED)
add_subdirectory(upstream)
add_executable(mvr_emvb adapter/mvr_emvb.cpp)
separate_arguments(EMVB_CXX_FLAGS_LIST UNIX_COMMAND "${EMVB_CXX_FLAGS}")
target_compile_options(mvr_emvb PRIVATE ${EMVB_CXX_FLAGS_LIST})
target_include_directories(mvr_emvb PRIVATE upstream upstream/include upstream/external/faiss upstream/external/cnpy)
target_link_libraries(mvr_emvb cnpy faiss $<LINK_ONLY:MKL::MKL>)
