cmake_minimum_required (VERSION 3.8)

project("RLGymCPP")

# Add all headers and code files
file(GLOB_RECURSE FILES_SRC "src/*.cpp" "src/*.h")
add_library(RLGymCPP STATIC ${FILES_SRC})
target_include_directories(RLGymCPP PUBLIC "src/")

# Set C++ version to 20
set_target_properties(RLGymCPP PROPERTIES LINKER_LANGUAGE CXX)
set_target_properties(RLGymCPP PROPERTIES CXX_STANDARD 20)
set_target_properties(RLGymCPP PROPERTIES POSITION_INDEPENDENT_CODE ON)
if (MSVC)
	target_compile_options(RLGymCPP PRIVATE $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:/O2 /arch:AVX2 /Ob3 /GL>)
	set_target_properties(RLGymCPP PROPERTIES STATIC_LIBRARY_OPTIONS "$<$<CONFIG:Release>:/LTCG>")
else()
	target_compile_options(RLGymCPP PRIVATE $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-O3 -march=native -flto>)
endif()

if (TARGET rocketgpu)
	target_sources(RLGymCPP PRIVATE "src/RLGymCPP/EnvSet/RocketGPUBridge.cu")
	target_link_libraries(RLGymCPP rocketgpu CUDA::cudart)
	target_compile_definitions(RLGymCPP PUBLIC RLGC_ROCKETGPU_SUPPORT=1)
	set_target_properties(RLGymCPP PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()

# Include RocketSim
add_subdirectory("RocketSim")
target_link_libraries(RLGymCPP RocketSim)

# Include thread pool library (https://github.com/DeveloperPaul123/thread-pool)
target_include_directories(RLGymCPP PUBLIC "thread_pool")