# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

# MegaMoE is an optional Torch-bound extension. The core _C keeps its original ABI.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Headers.cmake")
ascend_deepep_find_mega_moe_headers()
find_program(BISHENG bisheng PATHS "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin" NO_DEFAULT_PATH REQUIRED)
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

set(DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE "0" CACHE STRING "BF16 training forward: 0=interleaved, 1=staged")
if(NOT DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE MATCHES "^[01]$")
    message(FATAL_ERROR "DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE must be 0 or 1")
endif()

set(megamoe_definitions CATLASS_ARCH=3510)
if(DEEPEP_MEGAMOE_TIMER)
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_TIMER=1)
endif()
set(quantized_include_dirs
    "${PROJECT_SOURCE_DIR}"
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
set(bf16_include_dirs "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/common"
    "${CATLASS_ROOT}/include" "${CATLASS_ROOT}/examples/common"
    "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src" "${SHMEM_ROOT}/src/device"
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/pkg_inc"
    "${ASCEND_HOME_PATH}/include/experiment/runtime"
    "${ASCEND_HOME_PATH}/pkg_inc/runtime" "${ASCEND_HOME_PATH}/pkg_inc/runtime/runtime"
    "${ASCEND_HOME_PATH}/aarch64-linux/include" "${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc"
    "${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/runtime"
    "${ASCEND_HOME_PATH}/aarch64-linux/asc/include"
    "${ASCEND_HOME_PATH}/compiler/tikcpp" "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface" "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl"
    "${PROJECT_SOURCE_DIR}")
# BF16 Host and device share the schedule and workspace definitions.
set(bf16_definitions DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=${DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE})

# One compile configuration for every entry: the training kernels align to
# the quantized regime (auto-sync off, static compile, tensor API), keeping
# only the BF16 schedule macros the code consumes.
set(megamoe_device_flags -O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510
    --cce-auto-infer-kernel-type=false --cce-auto-sync=off -DL2_CACHE_HINT
    -DASCEND_DEEPEP_DIRECT_TENSOR_INPUT=1
    -DASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP=1 -DENABLE_TENSOR_API
    -DNOT_DYNAMIC_COMPILE -DHIGH_PERFORMANCE=1 -DDETERMINISTIC_MODE=0)
foreach(definition IN LISTS megamoe_definitions bf16_definitions)
    list(APPEND megamoe_device_flags "-D${definition}")
endforeach()
foreach(path IN LISTS quantized_include_dirs bf16_include_dirs)
    list(APPEND megamoe_device_flags "-I${path}")
endforeach()
find_file(api_header ascendc_api_version.h
    PATHS "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib"
    "${ASCEND_HOME_PATH}/aarch64-linux/tikcpp/tikcfw/lib" NO_DEFAULT_PATH)
if(api_header)
    file(STRINGS "${api_header}" api_version REGEX "^#define ASCENDC_API_VERSION [0-9]+")
    string(REGEX REPLACE ".*ASCENDC_API_VERSION ([0-9]+).*" "\\1" api_version "${api_version}")
    list(APPEND megamoe_device_flags "-DASCENDC_API_VERSION=${api_version}")
endif()

file(GLOB_RECURSE megamoe_headers CONFIGURE_DEPENDS
    "csrc/kernels/mega_moe/*.hpp" "csrc/*.hpp" "${PROJECT_SOURCE_DIR}/csrc/kernels/common/*.hpp")
list(FILTER megamoe_headers EXCLUDE REGEX "csrc/(plan|bindings)[.]hpp$|csrc/kernels/mega_moe_urma/|csrc/kernels/mega_moe_common/")
# MTE and URMA now use this same resource definition.
list(APPEND megamoe_headers "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe_common/catlass_gmm/resource.hpp")
# Keep device-only panel dependencies out of the ordinary Wave and training builds.
file(GLOB panel_headers CONFIGURE_DEPENDS
    "csrc/kernels/mega_moe/quantized/cube/*.hpp"
    "csrc/kernels/mega_moe/quantized/*panel*.hpp"
    "csrc/kernels/mega_moe/quantized/common/*panel*.hpp"
    "csrc/kernels/mega_moe/quantized/stage/*panel*.hpp")
list(REMOVE_ITEM megamoe_headers ${panel_headers})
list(APPEND megamoe_headers
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe_urma/common/mega_moe_transport.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe_urma/common/mega_moe_compute_contract.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe_urma/mega_moe_urma_tiling.hpp")
set(entry_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/mega_moe.cpp")
set(optimized_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/quantized/mega_moe.cpp")

include("${PROJECT_SOURCE_DIR}/cmake/DeepJIT.cmake")

set(_mega_jit_identity "")
file(GLOB_RECURSE _mega_jit_urma CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe_urma/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe_common/*.hpp")
file(GLOB_RECURSE _mega_jit_catlass CONFIGURE_DEPENDS
    "${CATLASS_ROOT}/include/*.h" "${CATLASS_ROOT}/include/*.hpp"
    "${CATLASS_ROOT}/examples/common/*.h" "${CATLASS_ROOT}/examples/common/*.hpp")
file(GLOB_RECURSE _mega_jit_shmem CONFIGURE_DEPENDS
    "${SHMEM_ROOT}/include/*.h" "${SHMEM_ROOT}/include/*.hpp"
    "${SHMEM_ROOT}/src/*.h" "${SHMEM_ROOT}/src/*.hpp")
foreach(_file IN LISTS _mega_jit_urma _mega_jit_catlass _mega_jit_shmem)
    file(SHA256 "${_file}" _digest)
    string(APPEND _mega_jit_identity "${_digest}\n")
endforeach()
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/scripts/prepare_jit_headers.py" _mega_jit_headers)
string(APPEND _mega_jit_identity "headers=${_mega_jit_headers}\n")
if(DEFINED ACLSHMEMI_HNS_1825_PI_ON_CHIP)
    set(_mega_pi_on_chip "${ACLSHMEMI_HNS_1825_PI_ON_CHIP}")
else()
    set(_mega_pi_on_chip 0)
endif()
string(APPEND _mega_jit_identity "pi=${_mega_pi_on_chip}\n")
if(DEEPEP_MEGAMOE_TIMER)
    string(APPEND _mega_jit_identity "timer=1\n")
endif()
string(SHA256 DEEPEP_MEGAMOE_JIT_SIGNATURE "${_mega_jit_identity}")
message(STATUS "MegaMoE URMA runtime kernel source identity: ${DEEPEP_MEGAMOE_JIT_SIGNATURE}")

# Plan signatures and pybind arguments must match the selected device ABI.
# Compile each operator's host objects with the same definitions in every TU.
function(add_moe_host component)
    add_library(${component}_host OBJECT csrc/bindings.cpp csrc/plan_quantized.cpp csrc/plan_optimized.cpp csrc/plan_urma.cpp
        csrc/jit/mega_moe_jit.cpp "${PROJECT_SOURCE_DIR}/experiments/${component}/csrc/forward.cpp")
    if(NOT component STREQUAL "latent_megamoe")
        target_sources(${component}_host PRIVATE csrc/clock.cpp csrc/wave_window.cpp csrc/plan_bf16.cpp csrc/backward.cpp)
    endif()
    set_target_properties(${component}_host PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_link_libraries(${component}_host PRIVATE pybind11::module shmem ascendcl ascend_runtime)
    target_include_directories(${component}_host PUBLIC ${quantized_include_dirs} ${bf16_include_dirs}
        "${torch_npu_root}/include" "${torch_npu_root}/..")
    # BindMegaMoE and both PYBIND11_MODULE entry points must compile against the same
    # pybind11 headers. Torch may bundle a different version in its include tree.
    target_include_directories(${component}_host SYSTEM BEFORE PUBLIC ${pybind11_INCLUDE_DIRS} ${TORCH_INCLUDE_DIRS})
    separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(${component}_host PUBLIC ${torch_flags} -O2 -fstack-protector-strong)
    target_compile_definitions(${component}_host PUBLIC ${megamoe_definitions} ${bf16_definitions}
        "DEEPEP_MEGAMOE_PI_ON_CHIP=${_mega_pi_on_chip}"
        "DEEPEP_MEGAMOE_JIT_SIGNATURE=\"${DEEPEP_MEGAMOE_JIT_SIGNATURE}\"")
    deepep_apply_deepjit(${component}_host)
    if(component STREQUAL "latent_megamoe")
        target_compile_definitions(${component}_host PRIVATE DEEPEP_LATENT_HOST=1)
        target_include_directories(${component}_host PRIVATE "${PROJECT_SOURCE_DIR}/experiments/latent_megamoe/csrc")
    endif()
endfunction()

option(DEEPEP_LATENT_ASYNC_GMM2 "Use per-tile FIX events for ordered LatentMegaMoE Combine" OFF)

function(add_moe_operator component)
    set(device_flags ${megamoe_device_flags})
    if(component STREQUAL "latent_megamoe")
        list(APPEND device_flags -DDEEPEP_LATENT_MEGAMOE=1 "-I${CMAKE_CURRENT_SOURCE_DIR}/csrc")
        if(DEEPEP_LATENT_ASYNC_GMM2)
            list(APPEND device_flags -DDEEPEP_LATENT_ASYNC_GMM2=1)
        endif()
        set(entry_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/latent_mega_moe.cpp")
        set(optimized_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/latent_mega_moe_optimized.cpp")
        file(GLOB_RECURSE latent_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/*.hpp")
        list(APPEND megamoe_headers ${latent_headers})
    endif()
    set(megamoe_objects)
    foreach(variant IN ITEMS entry optimized)
        set(object "${CMAKE_CURRENT_BINARY_DIR}/mega_moe_${variant}.o")
        set(flags ${device_flags})
        if(variant STREQUAL "optimized")
            list(APPEND flags -DDEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE=1)
        endif()
        add_custom_command(OUTPUT "${object}"
            COMMAND "${BISHENG}" ${flags} -c "${${variant}_source}" -o "${object}"
            DEPENDS "${${variant}_source}" ${megamoe_headers} VERBATIM)
        list(APPEND megamoe_objects "${object}")
    endforeach()
    if(component STREQUAL "megamoe")
        # Compile each input precision once. Shape and group size are launch arguments.
        set(panel_entry "${PROJECT_SOURCE_DIR}/experiments/common/csrc/kernels/mega_moe/quantized/mega_moe_panel.cpp")
        foreach(packed IN ITEMS 0 1)
            set(panel_object "${CMAKE_CURRENT_BINARY_DIR}/wave_panel_${packed}.o")
            add_custom_command(OUTPUT "${panel_object}"
                COMMAND "${BISHENG}" ${megamoe_device_flags} -DDEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE=1
                    --cce-disable-vf-stack-reserved-ubuf -mllvm -enable-hiipu-vf-loop-unroll
                    -mllvm -cce-aicore-dcpreload-args=false
                    -DDEEPEP_PANEL_FP4=${packed} -c "${panel_entry}" -o "${panel_object}"
                DEPENDS "${panel_entry}" ${panel_headers} ${megamoe_headers} VERBATIM)
            list(APPEND megamoe_objects "${panel_object}")
        endforeach()

        set(clock_entry "${PROJECT_SOURCE_DIR}/experiments/common/csrc/kernels/clock.cpp")
        set(clock_object "${CMAKE_CURRENT_BINARY_DIR}/clock.o")
        add_custom_command(OUTPUT "${clock_object}"
            COMMAND "${BISHENG}" ${megamoe_device_flags} -c "${clock_entry}" -o "${clock_object}"
            DEPENDS "${clock_entry}" VERBATIM)
        list(APPEND megamoe_objects "${clock_object}")

    endif()
    set(kernel_library "${CMAKE_CURRENT_BINARY_DIR}/lib${component}_kernel.so")
    add_custom_command(OUTPUT "${kernel_library}"
        COMMAND "${BISHENG}" -shared --cce-fatobj-link ${megamoe_objects} ${ARGN}
        "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
        -Wl,--no-as-needed -lruntime -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -ldl
        -Wl,--as-needed -lstdc++ -lm "-Wl,-rpath,$ORIGIN"
        -Wl,-soname,lib${component}_kernel.so -o "${kernel_library}"
        DEPENDS ${megamoe_objects} ${ARGN} VERBATIM)
    add_custom_target(${component}_device DEPENDS "${kernel_library}")
    add_library(${component}_kernel SHARED IMPORTED)
    set_target_properties(${component}_kernel PROPERTIES IMPORTED_LOCATION "${kernel_library}")

    pybind11_add_module(${component}_ext csrc/bindings.cpp)
    set_target_properties(${component}_ext PROPERTIES OUTPUT_NAME _C CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
        # A copied build tree must load its sibling kernel before any absolute build path.
        BUILD_RPATH "$ORIGIN" BUILD_RPATH_USE_ORIGIN TRUE
        INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
    target_link_libraries(${component}_ext PRIVATE ${component}_host)
    target_link_libraries(${component}_ext PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
        "${TORCH_NPU_LIBRARY}" ${component}_kernel shmem ascendcl ascend_runtime ${CMAKE_DL_LIBS})
    target_link_directories(${component}_ext PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(${component}_ext PRIVATE platform tiling_api hcomm c_sec)
    target_link_options(${component}_ext PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
    add_dependencies(${component}_ext ${component}_device)
    install(TARGETS ${component}_ext LIBRARY DESTINATION ../deep_ep_experimental/${component})
    install(FILES "${kernel_library}" DESTINATION ../deep_ep_experimental/${component})
endfunction()

foreach(component IN ITEMS megamoe latent_megamoe)
    string(TOUPPER "${component}" option_suffix)
    if(DEEPEP_BUILD_${option_suffix})
        add_moe_host(${component})
        add_subdirectory("${PROJECT_SOURCE_DIR}/experiments/${component}" "${CMAKE_CURRENT_BINARY_DIR}/${component}")
    endif()
endforeach()
