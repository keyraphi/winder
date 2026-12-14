cmake_minimum_required(VERSION 3.25)
project(winder VERSION 0.1.0 LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Find required packages
find_package(CUDAToolkit REQUIRED)
find_package(
    Python 3.12
    REQUIRED
    COMPONENTS Interpreter Development.Module
    OPTIONAL_COMPONENTS Development.SABIModule
)

# Enable CUDA
enable_language(CUDA)
# set(CUDA_ARCHITECTURES 
#     75-real      # Turing (RTX 20-series, T4)
#     80-real      # Ampere Data Center (A100)
#     86-real      # Ampere Consumer (RTX 30-series)
#     89-real      # Ada Lovelace (RTX 40-series, L4)
#     90-real      # Hopper (H100)
#     100-real     # Datacenter Blackwell (B200, GB200)
#     103-real     # Blackwell Ultra (B300, GB300)
#     120-real     # Blackwell Base (B200)
#     121-real     # Blackwell Extended / Spark Architecture (GB10)
#     121-virtual  # Future-proof PTX blanket layer
# )
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

# Include nanobind
include(FetchContent)
FetchContent_Declare(
    nanobind
    GIT_REPOSITORY https://github.com/wjakob/nanobind
    GIT_TAG v3.1.0
    SYSTEM
)
FetchContent_MakeAvailable(nanobind)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(src/cpp)
