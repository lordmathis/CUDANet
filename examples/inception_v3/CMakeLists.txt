cmake_minimum_required(VERSION 3.20)

project(Inceptionv3
        LANGUAGES CXX
)

find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
    enable_language(CUDA)
endif()

add_library(inception_v3_lib 
    inception_modules.cpp
    inception_utils.cpp
)

find_library(ZetaNet_LIBRARY NAMES ZetaNet HINTS ${CMAKE_CURRENT_SOURCE_DIR}/../../build)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)

set (ZetaNet_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include/kernels
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include/layers
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include/model
)

target_include_directories(
    inception_v3_lib PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${ZetaNet_INCLUDE_DIRS})

target_link_libraries(inception_v3_lib PRIVATE ${ZetaNet_LIBRARY} ${OpenCV_LIBS})

if(CUDAToolkit_FOUND)
    target_link_libraries(inception_v3_lib PRIVATE CUDA::cudart)
endif()

set_property(TARGET inception_v3_lib PROPERTY CXX_STANDARD 20)

add_executable(inception_v3 
    inception_v3.cpp 
)

target_include_directories(inception_v3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${OpenCV_INCLUDE_DIRS} ${ZetaNet_INCLUDE_DIRS})

target_link_libraries(inception_v3 PRIVATE inception_v3_lib ${ZetaNet_LIBRARY})

if(CUDAToolkit_FOUND)
    set_target_properties(inception_v3 PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

set_property(TARGET inception_v3 PROPERTY CXX_STANDARD 20)

option(BUILD_TESTS "Build tests" OFF)
if(BUILD_TESTS)
    add_subdirectory(tests)
endif()