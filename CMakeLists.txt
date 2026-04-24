cmake_minimum_required(VERSION 3.16)
project(ppt_hybrid_system LANGUAGES CXX)

option(USE_FAISS "Enable FAISS-based index implementation" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(ppt_cli
    src/main.cpp
    src/dataset.cpp
    src/bptree.cpp
    src/metadata.cpp
    src/vector_index.cpp
    src/executor.cpp
    src/planner.cpp
    src/evaluator.cpp
)

target_include_directories(ppt_cli PRIVATE include)
target_include_directories(ppt_cli PRIVATE third_party/hnswlib-mirror)
target_compile_options(ppt_cli PRIVATE -mavx2 -mfma)

if (USE_FAISS)
    target_compile_definitions(ppt_cli PRIVATE USE_FAISS=1)
    find_package(faiss REQUIRED)
    target_link_libraries(ppt_cli PRIVATE faiss)
endif()
