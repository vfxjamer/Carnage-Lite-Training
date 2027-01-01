cmake_minimum_required(VERSION 3.21)

project("Carnage" CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python3 COMPONENTS Interpreter REQUIRED)

execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import os, torch; print(torch.utils.cmake_prefix_path); print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"
    RESULT_VARIABLE TORCH_PATH_RESULT
    OUTPUT_VARIABLE _carnage_torch_paths
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE TORCH_PATH_ERROR
)
if(_carnage_torch_paths)
    string(REPLACE "\n" ";" _carnage_torch_paths_list "${_carnage_torch_paths}")
    list(GET _carnage_torch_paths_list 0 TORCH_INSTALL_PREFIX)
    list(LENGTH _carnage_torch_paths_list _carnage_torch_paths_len)
    if(_carnage_torch_paths_len GREATER 1)
        list(GET _carnage_torch_paths_list 1 CARNAGE_TORCH_LIB_DIR)
    endif()
endif()

if(NOT TORCH_PATH_RESULT EQUAL 0 OR NOT TORCH_INSTALL_PREFIX)
    message(FATAL_ERROR
        "Could not locate PyTorch's CMake package. Make sure Python can import torch.\n"
        "Python: ${Python3_EXECUTABLE}\n"
        "Error: ${TORCH_PATH_ERROR}"
    )
endif()

list(APPEND CMAKE_PREFIX_PATH "${TORCH_INSTALL_PREFIX}")
message(STATUS "PyTorch CMake prefix: ${TORCH_INSTALL_PREFIX}")

# GigaLearnCPP owns the actual Torch linkage. We only discover Torch here so
# its package configuration and CUDA libraries are available to the subtree.
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        find_program(CARNAGE_NVIDIA_SMI_EXECUTABLE nvidia-smi)
        if(CARNAGE_NVIDIA_SMI_EXECUTABLE)
            execute_process(
                COMMAND "${CARNAGE_NVIDIA_SMI_EXECUTABLE}" --query-gpu=compute_cap --format=csv,noheader,nounits
                OUTPUT_VARIABLE _carnage_cuda_compute_caps
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            string(REGEX MATCH "[0-9]+\\.[0-9]+" _carnage_first_compute_cap "${_carnage_cuda_compute_caps}")
            if(_carnage_first_compute_cap)
                string(REPLACE "." "" _carnage_cuda_arch "${_carnage_first_compute_cap}")
                set(CMAKE_CUDA_ARCHITECTURES "${_carnage_cuda_arch}" CACHE STRING "CUDA architectures for Carnage" FORCE)
            endif()
        endif()
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
            set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures for Carnage (default T4 sm_75)" FORCE)
        endif()
    endif()
    enable_language(CUDA)
    message(STATUS "CUDA toolkit found: ${CUDAToolkit_VERSION} (arch: ${CMAKE_CUDA_ARCHITECTURES})")
    message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")
else()
    message(STATUS "CUDA toolkit not found - building CPU-only")
endif()

find_package(Torch REQUIRED)

option(CARNAGE_USE_ROCKETGPU "Use RocketGPU physics backend (CUDA BatchSim + CPU compat)" ON)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/RocketGPU/CMakeLists.txt")
    if(CUDAToolkit_FOUND AND CARNAGE_USE_ROCKETGPU)
        set(ROCKETGPU_USE_CUDA ON CACHE BOOL "" FORCE)
    else()
        set(ROCKETGPU_USE_CUDA OFF CACHE BOOL "" FORCE)
    endif()
    set(ROCKETGPU_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
    set(ROCKETGPU_BUILD_BENCH OFF CACHE BOOL "" FORCE)
    set(ROCKETGPU_BUILD_RUST OFF CACHE BOOL "" FORCE)
    add_subdirectory(thirdparty/RocketGPU)
endif()

add_subdirectory(thirdparty/GigaLearnCPP-Leak/GigaLearnCPP)
add_subdirectory(thirdparty/GigaLearnCPP-Leak/RLBotCPP)

# Carnage's fixed training schedule is also used by the bundled skill tracker.
target_include_directories(GigaLearnCPP PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

file(GLOB CARNAGE_SRC "src/*.cpp" "src/*.h")

add_executable(Carnage ${CARNAGE_SRC})

if(MSVC)
    target_link_options(Carnage PRIVATE /STACK:8388608)
    target_compile_options(Carnage PRIVATE $<$<CONFIG:Release>:/O2 /arch:AVX2 /Ob3>)
else()
    target_compile_options(Carnage PRIVATE $<$<CONFIG:Release>:-O3 -march=native>)
endif()

# Do not link Torch::Torch here: the bundled GigaLearnCPP CMake target already
# links the Torch libraries and the pip wheel may not export Torch::Torch as an
# imported target on all Linux/Colab configurations.
target_link_libraries(Carnage PRIVATE GigaLearnCPP RLBotCPP "${TORCH_LIBRARIES}")
target_include_directories(Carnage PRIVATE "src" ${TORCH_INCLUDE_DIRS})
if(UNIX AND DEFINED CARNAGE_TORCH_LIB_DIR AND EXISTS "${CARNAGE_TORCH_LIB_DIR}")
    set_property(TARGET GigaLearnCPP APPEND PROPERTY BUILD_RPATH "${CARNAGE_TORCH_LIB_DIR}")
    set_property(TARGET Carnage APPEND PROPERTY BUILD_RPATH "${CARNAGE_TORCH_LIB_DIR}")
endif()

add_custom_command(TARGET Carnage POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "$<TARGET_FILE_DIR:GigaLearnCPP>"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>"
    COMMENT "Copying GigaLearnCPP libraries to output..."
)

add_custom_command(TARGET Carnage POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/collision_meshes"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/collision_meshes"
    COMMENT "Copying collision meshes to output..."
)

add_custom_command(TARGET Carnage POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/thirdparty/GigaLearnCPP-Leak/GigaLearnCPP/python_scripts"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/python_scripts"
    COMMENT "Copying Python scripts to output..."
)
