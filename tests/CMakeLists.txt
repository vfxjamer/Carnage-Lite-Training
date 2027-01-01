cmake_minimum_required(VERSION 3.21)
project(CarnageScheduleTests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
    RESULT_VARIABLE TORCH_PATH_RESULT
    OUTPUT_VARIABLE TORCH_INSTALL_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE TORCH_PATH_ERROR
)
if(NOT TORCH_PATH_RESULT EQUAL 0 OR NOT TORCH_INSTALL_PREFIX)
    message(FATAL_ERROR "Could not locate PyTorch's CMake package: ${TORCH_PATH_ERROR}")
endif()
list(APPEND CMAKE_PREFIX_PATH "${TORCH_INSTALL_PREFIX}")

find_package(CUDAToolkit QUIET)
find_package(Torch REQUIRED)

add_executable(CarnageScheduleTests TrainingScheduleTests.cpp)
target_include_directories(CarnageScheduleTests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
add_test(NAME CarnageScheduleTests COMMAND CarnageScheduleTests)

if(CUDAToolkit_FOUND)
    set(ROCKETGPU_USE_CUDA ON CACHE BOOL "" FORCE)
else()
    set(ROCKETGPU_USE_CUDA OFF CACHE BOOL "" FORCE)
endif()
set(ROCKETGPU_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(ROCKETGPU_BUILD_BENCH OFF CACHE BOOL "" FORCE)
set(ROCKETGPU_BUILD_RUST OFF CACHE BOOL "" FORCE)
add_subdirectory(
    "${CMAKE_CURRENT_LIST_DIR}/../thirdparty/RocketGPU"
    "${CMAKE_CURRENT_BINARY_DIR}/RocketGPU"
)

add_subdirectory(
    "${CMAKE_CURRENT_LIST_DIR}/../thirdparty/GigaLearnCPP-Leak/GigaLearnCPP"
    "${CMAKE_CURRENT_BINARY_DIR}/GigaLearnCPP"
)
target_include_directories(GigaLearnCPP PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")

add_executable(CarnageRewardMetricsTests RewardEpisodeMetricsTests.cpp)
target_include_directories(CarnageRewardMetricsTests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
target_link_libraries(CarnageRewardMetricsTests PRIVATE RLGymCPP)
add_test(NAME CarnageRewardMetricsTests COMMAND CarnageRewardMetricsTests)

add_executable(CarnageReplayStateTests ReplayStateSetterTests.cpp)
target_include_directories(CarnageReplayStateTests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
target_link_libraries(CarnageReplayStateTests PRIVATE RLGymCPP)
add_test(NAME CarnageReplayStateTests COMMAND CarnageReplayStateTests)
set_tests_properties(CarnageReplayStateTests PROPERTIES
    ENVIRONMENT "ROCKETGPU_COLLISION_MESH_DIR=${CMAKE_CURRENT_LIST_DIR}/../collision_meshes"
)

add_executable(KickoffOnlyTests KickoffOnlyTests.cpp)
target_include_directories(KickoffOnlyTests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
target_link_libraries(KickoffOnlyTests PRIVATE RLGymCPP)
add_test(NAME KickoffOnlyTests COMMAND KickoffOnlyTests)

add_executable(CarnageGigaLearnCpuTests GigaLearnCpuTests.cpp)
target_include_directories(CarnageGigaLearnCpuTests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../src"
    "${CMAKE_CURRENT_LIST_DIR}/../thirdparty/GigaLearnCPP-Leak/GigaLearnCPP/src"
)
target_link_libraries(CarnageGigaLearnCpuTests PRIVATE GigaLearnCPP "${TORCH_LIBRARIES}")
if(MSVC)
    target_compile_options(CarnageGigaLearnCpuTests PRIVATE $<$<CONFIG:Release>:/O2 /arch:AVX2>)
endif()
add_custom_command(TARGET CarnageGigaLearnCpuTests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "$<TARGET_FILE_DIR:GigaLearnCPP>"
        "$<TARGET_FILE_DIR:CarnageGigaLearnCpuTests>"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_LIST_DIR}/../collision_meshes"
        "$<TARGET_FILE_DIR:CarnageGigaLearnCpuTests>/collision_meshes"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_LIST_DIR}/../thirdparty/GigaLearnCPP-Leak/GigaLearnCPP/python_scripts"
        "$<TARGET_FILE_DIR:CarnageGigaLearnCpuTests>/python_scripts"
    COMMENT "Staging runtime assets for CarnageGigaLearnCpuTests..."
)
add_test(
    NAME CarnageGigaLearnCpuTests
    COMMAND CarnageGigaLearnCpuTests
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:CarnageGigaLearnCpuTests>"
)
