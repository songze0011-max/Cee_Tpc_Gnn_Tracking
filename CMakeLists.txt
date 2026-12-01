cmake_minimum_required(VERSION 3.18)
project(CeeTpcGNN LANGUAGES CXX)

find_package(Torch REQUIRED)
separate_arguments(CEE_TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
option(CEE_TPC_CPU_TEST "Build with CPU execution for local testing only" OFF)

add_library(cee_tpc_gnn STATIC
    src/PreProcessing.cc
    src/MetricLearning.cc
    src/EdgeClassificationGNN.cc
    src/Training.cc
    src/PostProcessing.cc
    src/TrackFinder.cc
)
target_compile_features(cee_tpc_gnn PUBLIC cxx_std_20)
target_include_directories(cee_tpc_gnn PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(cee_tpc_gnn PUBLIC ${CEE_TORCH_FLAGS})
target_link_libraries(cee_tpc_gnn PUBLIC ${TORCH_LIBRARIES})
set_target_properties(cee_tpc_gnn PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(CEE_TPC_CPU_TEST)
    target_compile_definitions(cee_tpc_gnn PRIVATE CEE_TPC_CPU_TEST)
else()
    enable_language(CUDA)
    target_sources(cee_tpc_gnn PRIVATE src/CudaPostProcessing.cu)
    set_target_properties(cee_tpc_gnn PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    add_executable(train train.cc src/EventIO.cc)
    add_executable(evaluate_events evaluate_events.cc src/EventIO.cc)
    target_link_libraries(train PRIVATE cee_tpc_gnn)
    target_link_libraries(evaluate_events PRIVATE cee_tpc_gnn)
endif()
