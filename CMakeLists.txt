cmake_minimum_required(VERSION 3.24)
project(MARS LANGUAGES CXX)

# C++20 throughout.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# MARS runs on Linux (io_uring) and x86-64 CPUs with AVX-512; the programs are built with
# -march=native for the build host (cpp/CMakeLists.txt checks its AVX-512 features).
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    message(FATAL_ERROR "MARS needs Linux on x86-64 with AVX-512 F/BW/DQ/VL/CD (this host: "
                        "${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}). AMX and AVX-512 VNNI are used "
                        "when present. On Windows, build and run in WSL2 (README, Requirements).")
endif()
enable_testing()
add_subdirectory(cpp)
