find_package(GTest REQUIRED)
include_directories(${GTEST_INCLUDE_DIRS})

file(GLOB TEST_SOURCES
    *.cpp
)

add_executable(test_inception_v3
    ${TEST_SOURCES}
)

target_compile_definitions(test_inception_v3 PRIVATE
    INCEPTION_FIXTURE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)

target_include_directories(test_inception_v3 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${ZetaNet_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(test_inception_v3
    ${GTEST_BOTH_LIBRARIES}
    ${ZetaNet_LIBRARY}
    ${OpenCV_LIBS}
    inception_v3_lib
)

if(CUDAToolkit_FOUND)
    target_link_libraries(test_inception_v3 CUDA::cudart)
endif()

set_property(TARGET test_inception_v3 PROPERTY CXX_STANDARD 20)

add_test(NAME TestMain COMMAND test_inception_v3)
