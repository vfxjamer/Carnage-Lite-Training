cmake_minimum_required (VERSION 3.8)

project("RocketSim")

# Add all headers and code files
file(GLOB_RECURSE FILES_ROCKETSIM "${PROJECT_SOURCE_DIR}/src/*.cpp" "${PROJECT_SOURCE_DIR}/src/*.h")

# Only include bullet headers when using MSVC, otherwise just code files
file(GLOB_RECURSE FILES_BULLET "${PROJECT_SOURCE_DIR}/libsrc/bullet3-3.24/*.cpp" "${PROJECT_SOURCE_DIR}/libsrc/bullet3-3.24/*.h")

add_library(RocketSim ${FILES_ROCKETSIM} ${FILES_BULLET})

set_target_properties(RocketSim PROPERTIES LINKER_LANGUAGE CXX)
set_target_properties(RocketSim PROPERTIES CXX_STANDARD 20)
set_target_properties(RocketSim PROPERTIES POSITION_INDEPENDENT_CODE ON)
if (MSVC)
	target_compile_options(RocketSim PRIVATE $<$<CONFIG:Release>:/O2 /arch:AVX2 /Ob3 /GL>)
	set_target_properties(RocketSim PROPERTIES STATIC_LIBRARY_OPTIONS "$<$<CONFIG:Release>:/LTCG>")
else()
	target_compile_options(RocketSim PRIVATE $<$<CONFIG:Release>:-O3 -march=native -flto>)
endif()