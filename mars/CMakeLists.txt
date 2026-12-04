cmake_minimum_required(VERSION 3.24)
project(MARS LANGUAGES CXX)

# C++20 throughout.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MARS_BUILD_CPU "Build the CPU engine, its programs and tests" ON)
if(MARS_BUILD_CPU)
    enable_testing()
    add_subdirectory(cpp)
endif()
