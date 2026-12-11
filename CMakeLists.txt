cmake_minimum_required(VERSION 4.3)
project(sllm C)

set(CMAKE_C_STANDARD 23)

add_library(engine_core STATIC
        src/ops.c
        tools/log.c
        tools/array.c
        include/macro.h
        tools/string.c
        src/tensor.c
        src/arena.c
        include/arena.h
)

target_include_directories(engine_core PUBLIC include)
target_link_libraries(engine_core PUBLIC m)

add_executable(sllm main.c)
target_link_libraries(sllm PRIVATE engine_core)

enable_testing()

function(add_unit_test test_name test_src)
    add_executable(${test_name} ${test_src})
    target_link_libraries(${test_name} PRIVATE engine_core)
    target_include_directories(${test_name} PRIVATE tests)

    # Avoid Any Memory Leakage
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${test_name} PRIVATE -Wall -Wextra -g -fsanitize=address,undefined)
        target_link_options(${test_name} PRIVATE -fsanitize=address,undefined)
    endif ()

    add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

add_unit_test(test_matrix tests/test_matrix.c)
add_unit_test(test_ops tests/test_ops.c)
add_unit_test(test_array tests/test_array.c)