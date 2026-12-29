cmake_minimum_required(VERSION 3.17)

project(AlexNet
        LANGUAGES CXX
)

find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
    enable_language(CUDA)
endif()

add_executable(alexnet alexnet.cpp)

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
    alexnet PRIVATE ${OpenCV_INCLUDE_DIRS} ${ZetaNet_INCLUDE_DIRS})

target_link_libraries(alexnet PRIVATE ${ZetaNet_LIBRARY} ${OpenCV_LIBS})

if(CUDAToolkit_FOUND)
    target_link_libraries(alexnet PRIVATE CUDA::cudart)
    set_target_properties(alexnet PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

set_property(TARGET alexnet PROPERTY CXX_STANDARD 20)