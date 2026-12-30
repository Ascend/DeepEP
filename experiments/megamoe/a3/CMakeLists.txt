# Copyright (c) 2026, Lu Lu
# Atlas A3 (Ascend910_93 / dav-c220 / CATLASS_ARCH=2201) MegaMoE build.

# Use the same toolkit and Torch installation as the runtime.
find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)

execute_process(COMMAND "${DEEPEP_BISHENG}" -v
    OUTPUT_VARIABLE _bisheng_out ERROR_VARIABLE _bisheng_err
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_STRIP_TRAILING_WHITESPACE)
set(_bisheng_ver "${_bisheng_out} ${_bisheng_err}")
set(_use_xasc FALSE)
if(_bisheng_ver MATCHES "([0-9][0-9][0-9][0-9])-([0-9][0-9])-([0-9][0-9])")
    string(REGEX MATCH "([0-9][0-9][0-9][0-9])-([0-9][0-9])-([0-9][0-9])" _date "${_bisheng_ver}")
    string(REPLACE "-" "" _ts "${_date}")
    if(_ts GREATER_EQUAL 20260327)
        set(_use_xasc TRUE)
    endif()
endif()

set(a3_include_dirs
    "${PROJECT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels"
    "${CATLASS_ROOT}/include"
    "${SHMEM_ROOT}/include"
    "${SHMEM_ROOT}/src"
    "${SHMEM_ROOT}/src/device"
    "${ASCEND_HOME_PATH}/include"
    "${ASCEND_HOME_PATH}/pkg_inc"
    "${ASCEND_HOME_PATH}/include/experiment/runtime"
    "${ASCEND_HOME_PATH}/pkg_inc/runtime"
    "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
    "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc"
    "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include"
    "${ASCEND_HOME_PATH}/compiler/tikcpp"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl"
)

set(a3_device_flags -O2 -std=c++17 -fPIC -DCATLASS_ARCH=2201 -DFFTS_CONFIG=1 -DDEEPEP_TARGET_A3=1)
if(_use_xasc)
    list(APPEND a3_device_flags -xasc --npu-arch=dav-2201
        --cce-auto-infer-kernel-type=false --cce-auto-set-ffts=false --cce-auto-sync=off)
else()
    list(APPEND a3_device_flags -xcce --cce-aicore-arch=dav-c220 --cce-auto-sync=off
        -mllvm -cce-aicore-stack-size=0x8000
        -mllvm -cce-aicore-function-stack-size=0x8000
        -mllvm -cce-aicore-record-overflow=true
        -mllvm -cce-aicore-addr-transform
        -mllvm -cce-aicore-dcci-insert-for-scalar=false)
endif()

foreach(path IN LISTS a3_include_dirs)
    if(IS_DIRECTORY "${path}")
        list(APPEND a3_device_flags "-I${path}")
    endif()
endforeach()

file(GLOB_RECURSE a3_headers CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/*.hpp")
set(entry_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe_a3.cpp")
set(entry_object "${CMAKE_CURRENT_BINARY_DIR}/mega_moe_a3.o")
add_custom_command(OUTPUT "${entry_object}"
    COMMAND "${DEEPEP_BISHENG}" ${a3_device_flags} -c "${entry_source}" -o "${entry_object}"
    DEPENDS "${entry_source}" ${a3_headers} VERBATIM)

set(kernel_library "${CMAKE_CURRENT_BINARY_DIR}/libmegamoe_kernel.so")
add_custom_command(OUTPUT "${kernel_library}"
    COMMAND "${DEEPEP_BISHENG}" -shared --cce-fatobj-link "${entry_object}"
        "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
        -Wl,--no-as-needed -lruntime -lascendcl -lshmem -ldl
        -Wl,--as-needed -lstdc++ -lm "-Wl,-rpath,$ORIGIN"
        -Wl,-soname,libmegamoe_kernel.so -o "${kernel_library}"
    DEPENDS "${entry_object}" VERBATIM)
add_custom_target(megamoe_a3_device DEPENDS "${kernel_library}")
add_library(megamoe_a3_kernel SHARED IMPORTED)
set_target_properties(megamoe_a3_kernel PROPERTIES IMPORTED_LOCATION "${kernel_library}")

pybind11_add_module(megamoe_ext
    csrc/bindings.cpp
    csrc/plan_a3.cpp)
set_target_properties(megamoe_ext PROPERTIES
    OUTPUT_NAME _C
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    INSTALL_RPATH "$ORIGIN"
    INSTALL_RPATH_USE_LINK_PATH FALSE)
target_include_directories(megamoe_ext PRIVATE
    ${a3_include_dirs}
    ${TORCH_INCLUDE_DIRS}
    "${TORCH_NPU_PATH}/include"
    "${TORCH_NPU_PATH}/..")
separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(megamoe_ext PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
target_compile_definitions(megamoe_ext PRIVATE CATLASS_ARCH=2201 DEEPEP_TARGET_A3=1)
target_link_directories(megamoe_ext PRIVATE "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(megamoe_ext PRIVATE
    ${TORCH_LIBRARIES}
    "${TORCH_PYTHON_LIBRARY}"
    "${DEEPEP_TORCH_NPU}"
    megamoe_a3_kernel
    shmem
    ascendcl
    ascend_runtime
    platform
    tiling_api
    ${CMAKE_DL_LIBS})
target_link_options(megamoe_ext PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
add_dependencies(megamoe_ext megamoe_a3_device)

install(TARGETS megamoe_ext LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
install(FILES "${kernel_library}" DESTINATION ../deep_ep_experimental/megamoe)
