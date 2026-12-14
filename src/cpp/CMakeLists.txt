# Keep kernels separate, speeding up incremental builds.
file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu")
add_library(winder_kernels STATIC ${KERNEL_SOURCES})
add_library(winder_backend STATIC winding_numbers_backend.cu gradient_backend.cu winder_brute_force.cu utils.cu payload_backend.cu payload_gradient_backend.cu)
# make sure to use position independent code (pic)
set_target_properties(winder_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_target_properties(winder_backend PROPERTIES POSITION_INDEPENDENT_CODE ON)

# CUDA Compilation Flags
set(WINDER_CUDA_FLAGS
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
    $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>
)

# Compress device fatbins aggressively on CUDA 12.8+ (keeps multi-arch wheels small).
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
    list(APPEND WINDER_CUDA_FLAGS $<$<COMPILE_LANGUAGE:CUDA>:--compress-mode=size>)
endif()

# Optional parallel per-arch compilation inside nvcc (e.g., -DWINDER_NVCC_THREADS=4).
set(WINDER_NVCC_THREADS "" CACHE STRING "nvcc --threads value for multi-arch builds")
if(NOT WINDER_NVCC_THREADS STREQUAL "")
    list(APPEND WINDER_CUDA_FLAGS $<$<COMPILE_LANGUAGE:CUDA>:--threads=${WINDER_NVCC_THREADS}>)
endif()

target_compile_options(winder_kernels PRIVATE ${WINDER_CUDA_FLAGS})
target_compile_options(winder_backend PRIVATE ${WINDER_CUDA_FLAGS})

target_link_libraries(winder_backend PRIVATE winder_kernels)

# Handle Include Directories
target_include_directories(winder_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(winder_backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Main nanobind Module (uses Python 3.12+ Stable ABI when built via scikit-build-core)
set(WINDER_NB_ARGS "")
if(SKBUILD_SABI_VERSION)
    list(APPEND WINDER_NB_ARGS STABLE_ABI)
endif()

nanobind_add_module(winder_module
    ${WINDER_NB_ARGS}
    winder.cpp
)

set(WINDER_STUB_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/winder_module.pyi")
nanobind_add_stub(
    winder_module_stub
    MODULE winder_module
    OUTPUT "${WINDER_STUB_OUTPUT}"
    DEPENDS winder_module
    PYTHON_PATH $<TARGET_FILE_DIR:winder_module> ${CMAKE_CURRENT_SOURCE_DIR}/..
)

# Link statically against cudart so wheels have zero runtime libcudart.so dependency
# and never conflict with PyTorch/JAX/CuPy bundled CUDA runtimes.
target_link_libraries(
    winder_module
    PRIVATE winder_kernels winder_backend CUDA::cudart_static
)
target_compile_options(winder_module PRIVATE ${WINDER_CUDA_FLAGS})

# for clangd and backend host code
target_include_directories(winder_module PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Define the option (OFF by default)
option(WINDER_DEV_MODE "Enable development mode (verbose PTX info)" OFF)

if(WINDER_DEV_MODE)
    message(STATUS "Winder: Development mode enabled")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -rdynamic")
    set(CUDA_SEPARATE_COMPILATION ON)

    set(CUDA_BASE_DEV_FLAGS "-res-usage" "-lineinfo" "-Xcompiler" "-rdynamic")

    target_compile_options(
        winder_kernels
        PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_BASE_DEV_FLAGS}>
    )
    target_compile_options(
        winder_backend
        PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_BASE_DEV_FLAGS}>
    )

    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        message(
            STATUS
            "Winder: CUDA Debugging enabled (Optimizations disabled)"
        )
        add_definitions(-DDEBUG)
        set(CUDA_DEBUG_ONLY_FLAGS "-G" "-g")

        target_compile_options(
            winder_kernels
            PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_DEBUG_ONLY_FLAGS}>
        )
        target_compile_options(
            winder_backend
            PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_DEBUG_ONLY_FLAGS}>
        )
    endif()
endif()


# Install logic
if(UNIX)
    set_target_properties(winder_module PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()
install(TARGETS winder_module LIBRARY DESTINATION .)
install(FILES "${WINDER_STUB_OUTPUT}" DESTINATION .)
