# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

# MegaMoE is an optional Torch-bound extension. Its device code is compiled at
# runtime through DeepJIT from the kernel sources shipped in the wheel, so this
# target builds their Host module. Liquid adds its AOT device library below.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Headers.cmake")
ascend_deepep_find_mega_moe_headers()
execute_process(COMMAND "${Python_EXECUTABLE}" -c
    "import torch,torch_npu; from pathlib import Path; print(torch.utils.cmake_prefix_path); print(Path(torch_npu.__file__).parent)"
    OUTPUT_VARIABLE framework_paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" framework_paths "${framework_paths}")
list(GET framework_paths 0 torch_cmake)
list(GET framework_paths 1 torch_npu_root)
list(APPEND CMAKE_PREFIX_PATH "${torch_cmake}")
find_package(Torch REQUIRED)
find_library(TORCH_NPU_LIBRARY torch_npu PATHS "${torch_npu_root}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)

set(beta_include
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe"
    "${CATLASS_ROOT}/include" "${CATLASS_ROOT}/examples/common"
    "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src" "${SHMEM_ROOT}/src/device"
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/pkg_inc"
    "${ASCEND_HOME_PATH}/include/experiment/runtime"
    "${ASCEND_HOME_PATH}/pkg_inc/runtime"
    "${ASCEND_HOME_PATH}/include/op_common"
    "${ASCEND_HOME_PATH}/pkg_inc/op_common"
    "${ASCEND_HOME_PATH}/compiler/ascendc/act"
    "${ASCEND_HOME_PATH}/aarch64-linux/asc/atcos"
    "${ASCEND_DEEPEP_MEGA_MOE_COMMON_INCLUDE_DIR}"
    "${ASCEND_DEEPEP_MEGA_MOE_COMMON_INCLUDE_DIR}/tensor_api"
    "${ASCEND_DEEPEP_MEGA_MOE_COMMON_INCLUDE_DIR}/tensor_api/include")

# Content identity of everything the runtime compiler will read. It feeds the
# DeepJIT cache key so a wheel with different kernel sources never reuses a
# binary compiled from the previous tree. Paths are stripped to stay
# machine-independent; the flags themselves are hashed by DeepJIT separately.
set(_mega_jit_identity "")
file(GLOB_RECURSE _mega_jit_own CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/*" "${CMAKE_CURRENT_SOURCE_DIR}/csrc_ep32/*")
list(APPEND _mega_jit_own "${PROJECT_SOURCE_DIR}/csrc/common/megamoe_combine_config.hpp")
if(NOT DEFINED DEEPEP_HNS_1825_SGID_INDEX)
    set(DEEPEP_HNS_1825_SGID_INDEX 1)
endif()
file(GLOB_RECURSE _mega_jit_catlass CONFIGURE_DEPENDS
    "${CATLASS_ROOT}/include/*.h" "${CATLASS_ROOT}/include/*.hpp"
    "${CATLASS_ROOT}/examples/common/*.h" "${CATLASS_ROOT}/examples/common/*.hpp")
file(GLOB_RECURSE _mega_jit_shmem CONFIGURE_DEPENDS
    "${SHMEM_ROOT}/include/*.h" "${SHMEM_ROOT}/include/*.hpp"
    "${SHMEM_ROOT}/src/*.h" "${SHMEM_ROOT}/src/*.hpp")
foreach(_file IN LISTS _mega_jit_own _mega_jit_catlass _mega_jit_shmem)
    file(SHA256 "${_file}" _digest)
    string(APPEND _mega_jit_identity "${_digest}\n")
endforeach()
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/scripts/prepare_jit_headers.py" _mega_jit_headers)
string(APPEND _mega_jit_identity "headers=${_mega_jit_headers}\n")
string(APPEND _mega_jit_identity "pi=${DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP}\n")
if(DEEPEP_MEGAMOE_TIMER)
    string(APPEND _mega_jit_identity "timer=1\n")
endif()
string(SHA256 DEEPEP_MEGAMOE_JIT_SIGNATURE "${_mega_jit_identity}")
message(STATUS "MegaMoE runtime kernel source identity: ${DEEPEP_MEGAMOE_JIT_SIGNATURE}")

set(_mega_ep32 csrc_ep32/forward.cpp csrc_ep32/direct96.cpp)
pybind11_add_module(megamoe_ext csrc/bindings.cpp csrc/forward.cpp csrc/kernel_launch.cpp csrc/jit/mega_moe_jit.cpp ${_mega_ep32})
set_source_files_properties(${_mega_ep32} PROPERTIES COMPILE_DEFINITIONS
    "DEEPEP_MEGAMOE_ROCE=1;MegaMoeImpl=Ep32MegaMoeImpl;ACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1;ACLSHMEMI_HNS_1825_PI_ON_CHIP=${DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP}")
set_target_properties(megamoe_ext PROPERTIES OUTPUT_NAME _C CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
    INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
target_include_directories(megamoe_ext PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/csrc" ${beta_include} ${TORCH_INCLUDE_DIRS} "${torch_npu_root}/include")
separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(megamoe_ext PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
target_compile_definitions(megamoe_ext PRIVATE CATLASS_ARCH=3510 DEEPEP_EP32_SGID=${DEEPEP_HNS_1825_SGID_INDEX}
    "DEEPEP_MEGAMOE_PI_ON_CHIP=${DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP}"
    "DEEPEP_MEGAMOE_JIT_SIGNATURE=\"${DEEPEP_MEGAMOE_JIT_SIGNATURE}\"")
# CANN releases expose different 3510 C APIs. Check the exact, non-template
# helpers before enabling them in the JIT. Keep independent CATLASS fallbacks.
set(_mega_bisheng "${ASCEND_HOME_PATH}/bin/bisheng")
if(EXISTS "${_mega_bisheng}" AND NOT DEEPEP_MEGAMOE_TIMER)
    set(_probe "${CMAKE_CURRENT_BINARY_DIR}/ep32_api.asc")
    file(WRITE "${_probe}" "#include \"kernels/mega_moe_ep32/direct96/compact_3510.hpp\"\n")
    foreach(_api IN ITEMS CUBE3510 FIX3510 VEC3510 MX3510 STORE12)
        set(_extra_flags)
        if(_api STREQUAL "STORE12")
            # Test the unnamed mode separately, even if the probe has no vector kernel entry.
            set(_extra_flags -DDEEPEP_EP32_VEC3510=1 -DDEEPEP_EP32_PROBE_STORE12=1)
        endif()
        execute_process(COMMAND "${_mega_bisheng}" --npu-arch=dav-3510 --cce-aicore-only -O2
            -std=c++17 --cce-auto-infer-kernel-type=false --cce-auto-sync=off
            "-I${ASCEND_HOME_PATH}/include" "-I${ASCEND_HOME_PATH}/aarch64-linux/asc/include"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/csrc" "-I${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include"
            "-DDEEPEP_EP32_${_api}=1" ${_extra_flags} -c "${_probe}" -o "${_probe}.o"
            RESULT_VARIABLE _status ERROR_FILE "${_probe}.${_api}.log")
        if(_status STREQUAL "0")
            target_compile_definitions(megamoe_ext PRIVATE "DEEPEP_EP32_${_api}=1")
            message(STATUS "EP32 ${_api} available")
        else()
            message(STATUS "EP32 ${_api} fallback (see ${_probe}.${_api}.log)")
        endif()
    endforeach()
elseif(NOT DEEPEP_MEGAMOE_TIMER)
    message(STATUS "EP32 using CATLASS fallback (no ${_mega_bisheng})")
endif()
if(DEEPEP_MEGAMOE_TIMER)
    target_compile_definitions(megamoe_ext PRIVATE DEEPEP_MEGAMOE_TIMER=1)
endif()
deepep_apply_deepjit(megamoe_ext)
target_link_libraries(megamoe_ext PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
    "${TORCH_NPU_LIBRARY}" shmem ascendcl)
target_link_directories(megamoe_ext PRIVATE "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(megamoe_ext PRIVATE platform tiling_api hcomm c_sec ${CMAKE_DL_LIBS})
target_link_options(megamoe_ext PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)

# Liquid is compiled ahead of time: the three shape variants have distinct device symbols.
set(liquid_dir "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/liquid")
find_program(liquid_bisheng bisheng PATHS "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin" "${ASCEND_HOME_PATH}/bin" NO_DEFAULT_PATH REQUIRED)
set(liquid_flags -O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510
    --cce-auto-infer-kernel-type=false --cce-auto-sync=off -ffp-contract=off
    -DCATLASS_ARCH=3510 -DL2_CACHE_HINT -DENABLE_TENSOR_API -DNOT_DYNAMIC_COMPILE
    -DHIGH_PERFORMANCE=1 -DDETERMINISTIC_MODE=0)
foreach(path IN LISTS beta_include)
    list(APPEND liquid_flags "-I${path}")
endforeach()
list(APPEND liquid_flags "-I${ASCEND_HOME_PATH}/${DEEPEP_HOST_PROCESSOR}-linux/asc/include")
find_file(liquid_api_version ascendc_api_version.h PATHS "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib"
    "${ASCEND_HOME_PATH}/${DEEPEP_HOST_PROCESSOR}-linux/tikcpp/tikcfw/lib" NO_DEFAULT_PATH)
if(liquid_api_version)
    file(STRINGS "${liquid_api_version}" line REGEX "^#define ASCENDC_API_VERSION [0-9]+")
    string(REGEX REPLACE ".*ASCENDC_API_VERSION ([0-9]+).*" "\\1" version "${line}")
    list(APPEND liquid_flags "-DASCENDC_API_VERSION=${version}")
endif()
option(DEEPEP_LIQUID_FINE_TRACE "Enable Liquid per-core diagnostic events" OFF)
if(DEEPEP_LIQUID_FINE_TRACE)
    list(APPEND liquid_flags -DDEEPEP_LIQUID_FINE_TRACE=1)
    target_compile_definitions(megamoe_ext PRIVATE DEEPEP_LIQUID_FINE_TRACE=1)
endif()

file(GLOB liquid_headers CONFIGURE_DEPENDS "${liquid_dir}/*.hpp")
set(liquid_objects)
foreach(role IN ITEMS kept small large)
    set(role_flags "-Dmega_moe_liquid_kernel_do=mega_moe_liquid_${role}_do")
    if(role STREQUAL "small")
        list(APPEND role_flags -DDEEPEP_LIQUID_LOCAL_A2=1 -DMegaMoeLiquid=MegaMoeLiquidSmall)
    elseif(role STREQUAL "large")
        list(APPEND role_flags -DDEEPEP_LIQUID_PRIVATE_ROWS=1 -DMegaMoeLiquid=MegaMoeLiquidLarge)
    endif()
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/mega_moe_liquid_${role}.o")
    add_custom_command(OUTPUT "${obj}" COMMAND "${liquid_bisheng}" ${liquid_flags} ${role_flags}
        -c "${liquid_dir}/mega_moe_liquid.cpp" -o "${obj}"
        DEPENDS "${liquid_dir}/mega_moe_liquid.cpp" ${liquid_headers}
            "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe_common/catlass_gmm/resource.hpp" VERBATIM)
    list(APPEND liquid_objects "${obj}")
endforeach()
set(liquid_lib "${CMAKE_CURRENT_BINARY_DIR}/libmegamoe_kernel.so")
add_custom_command(OUTPUT "${liquid_lib}"
    COMMAND "${liquid_bisheng}" -shared --cce-fatobj-link ${liquid_objects}
        "-L${ASCEND_HOME_PATH}/lib64" -Wl,--no-as-needed -lruntime -lascendcl -Wl,--as-needed
        -Wl,-soname,libmegamoe_kernel.so -o "${liquid_lib}"
    DEPENDS ${liquid_objects} VERBATIM)
add_custom_target(megamoe_liquid_device DEPENDS "${liquid_lib}")
add_dependencies(megamoe_ext megamoe_liquid_device)
target_sources(megamoe_ext PRIVATE csrc/plan_liquid.cpp "${liquid_dir}/shape_dispatch.cpp")
target_link_libraries(megamoe_ext PRIVATE "${liquid_lib}")
install(FILES "${liquid_lib}" DESTINATION ../deep_ep_experimental/megamoe)
install(TARGETS megamoe_ext LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
