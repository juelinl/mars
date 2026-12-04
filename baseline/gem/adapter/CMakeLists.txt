# Adapter build: upstream GEM (../upstream, fetched and patched by setup.sh) as a subproject plus gem_mvr.
#   cmake -S adapter -B build -DCMAKE_BUILD_TYPE=Release -DGEM_NATIVE_ARCH=ON -DBUILD_TESTING=OFF
cmake_minimum_required(VERSION 3.18)
project(gem_mvr LANGUAGES CXX)
find_package(OpenMP REQUIRED)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../upstream upstream)
add_executable(gem_mvr gem_mvr.cpp)
target_compile_features(gem_mvr PRIVATE cxx_std_17)
target_include_directories(gem_mvr PRIVATE ${CBLAS_INCLUDE_DIR})
target_link_libraries(gem_mvr PRIVATE gem::gem gem_cnpy OpenMP::OpenMP_CXX ${OPENBLAS_LIBRARY})
if(GEM_NATIVE_ARCH)
    target_compile_options(gem_mvr PRIVATE -march=native)
endif()
