set(MACA_PATH "$ENV{MACA_PATH}" CACHE PATH "MXMACA SDK installation")
if (NOT MACA_PATH)
    set(MACA_PATH /opt/maca)
endif()
set(GGML_METAX_ARCH "xcore1000" CACHE STRING "MXMACA offload architecture (C500: xcore1000)")
option(GGML_METAX_MCCL "Use MCCL for MetaX tensor parallelism" ON)
option(GGML_METAX_FLASH_ATTN "Use mcFlashAttn for supported attention layouts" ON)

find_program(METAX_MXCC mxcc HINTS "${MACA_PATH}/mxgpu_llvm/bin" "${MACA_PATH}/bin" REQUIRED)

set(metax_kernels kernels)
set(metax_libs mcruntime mcblas mcblasLt)
if (GGML_METAX_FLASH_ATTN)
    list(APPEND metax_kernels flash-attn)
    list(APPEND metax_libs mcFlashAttn)
endif()

# Only the device code needs the MACA compiler.
foreach(name IN LISTS metax_kernels)
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/${name}.o")
    add_custom_command(OUTPUT "${obj}"
        COMMAND "${METAX_MXCC}" -x maca -std=c++17 -O3 -fPIC
                "--maca-path=${MACA_PATH}" "-offload-arch=${GGML_METAX_ARCH}"
                "-I${CMAKE_CURRENT_SOURCE_DIR}/.." "-I${CMAKE_CURRENT_SOURCE_DIR}/../../include"
                "-I${MACA_PATH}/include" -c "${CMAKE_CURRENT_SOURCE_DIR}/${name}.cpp" -o "${obj}"
        DEPENDS ${name}.cpp ${name}.h kernels.h common.muh attention.muh q8-decode.muh ../ggml-impl.h ../ggml-common.h ../../include/ggml.h
        VERBATIM)
    list(APPEND metax_objects "${obj}")
endforeach()

ggml_add_backend_library(ggml-metax ggml-metax.cpp ${metax_objects})
find_package(Threads REQUIRED)
target_link_libraries(ggml-metax PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
target_include_directories(ggml-metax SYSTEM PRIVATE "${MACA_PATH}/include")
target_compile_definitions(ggml-metax PRIVATE
    $<$<BOOL:${GGML_METAX_FLASH_ATTN}>:GGML_METAX_FLASH_ATTN>
    $<$<BOOL:${GGML_METAX_MCCL}>:GGML_METAX_MCCL>)
foreach(lib IN LISTS metax_libs)
    find_library(METAX_${lib} ${lib} HINTS "${MACA_PATH}/lib" "${MACA_PATH}/lib64" REQUIRED)
    target_link_libraries(ggml-metax PRIVATE "${METAX_${lib}}")
endforeach()
