cmake_minimum_required(VERSION 3.18)
project(CarnageScheduleTests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

add_executable(CarnageScheduleTests TrainingScheduleTests.cpp)
target_include_directories(CarnageScheduleTests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
add_test(NAME CarnageScheduleTests COMMAND CarnageScheduleTests)

add_subdirectory(
    "${CMAKE_CURRENT_LIST_DIR}/../thirdparty/GigaLearnCPP-Leak/GigaLearnCPP/RLGymCPP"
    "${CMAKE_CURRENT_BINARY_DIR}/RLGymCPP"
)

add_executable(CarnageRewardMetricsTests RewardEpisodeMetricsTests.cpp)
target_include_directories(CarnageRewardMetricsTests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
target_link_libraries(CarnageRewardMetricsTests PRIVATE RLGymCPP)
add_test(NAME CarnageRewardMetricsTests COMMAND CarnageRewardMetricsTests)

add_executable(CarnageReplayStateTests ReplayStateSetterTests.cpp)
target_include_directories(CarnageReplayStateTests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
target_link_libraries(CarnageReplayStateTests PRIVATE RLGymCPP)
add_test(NAME CarnageReplayStateTests COMMAND CarnageReplayStateTests)

add_executable(KickoffOnlyTests KickoffOnlyTests.cpp)
target_include_directories(KickoffOnlyTests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
target_link_libraries(KickoffOnlyTests PRIVATE RLGymCPP)
add_test(NAME KickoffOnlyTests COMMAND KickoffOnlyTests)
