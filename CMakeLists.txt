cmake_minimum_required(VERSION 3.20)
project(nn VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Architecture detection for fp16
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-march=armv8.2-a+fp16" HAVE_ARM_FP16)
if(HAVE_ARM_FP16)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8.2-a+fp16")
endif()

# Dependencies
find_package(OpenCL REQUIRED)
find_package(OpenMP REQUIRED)
find_package(ZLIB)

# Optional: RKNN
find_library(RKNNRT rknnrt)
if(RKNNRT)
    message(STATUS "RKNN found: ${RKNNRT}")
    add_compile_definitions(NN_HAVE_RKNN=1)
else()
    message(STATUS "RKNN not found -- NPU-dependent ops will use CPU fallback")
endif()

# Optional: CLBlast (GPU GEMM fallback)
find_library(CLBLAST clblast)
if(CLBLAST)
    message(STATUS "CLBlast found: ${CLBLAST}")
    add_compile_definitions(NN_HAVE_CLBLAST=1)
else()
    message(STATUS "CLBlast not found")
endif()

# Collect source files
file(GLOB_RECURSE NN_SOURCES src/*.cpp)
file(GLOB_RECURSE NN_HEADERS include/*.hpp)

# Main library
add_library(nn SHARED ${NN_SOURCES} ${NN_HEADERS})
target_include_directories(nn PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(nn PUBLIC
    OpenCL::OpenCL
    OpenMP::OpenMP_CXX
)
if(ZLIB_FOUND)
    target_link_libraries(nn PUBLIC ZLIB::ZLIB)
endif()
if(RKNNRT)
    target_link_libraries(nn PRIVATE ${RKNNRT})
endif()
if(CLBLAST)
    target_link_libraries(nn PRIVATE ${CLBLAST})
endif()

# Tests
option(NN_BUILD_TESTS "Build tests" ON)
if(NN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Examples
option(NN_BUILD_EXAMPLES "Build examples" ON)
if(NN_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Install
install(TARGETS nn DESTINATION lib)
install(DIRECTORY include/nn DESTINATION include)
