# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

# MegaMoE is an optional Torch-bound extension. The core _C keeps its original ABI.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Headers.cmake")
ascend_deepep_find_mega_moe_headers()
find_program(BISHENG bisheng PATHS "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin" NO_DEFAULT_PATH REQUIRED)
# Reuse the framework and ABI discovered by the top-level build.
find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)

set(DEEPEP_MEGAMOE_BUILD_MODE "full" CACHE STRING "MegaMoE entry points to build (full, w8a8_train, bf16_train)")
set_property(CACHE DEEPEP_MEGAMOE_BUILD_MODE PROPERTY STRINGS full w8a8_train bf16_train)
if(NOT DEEPEP_MEGAMOE_BUILD_MODE MATCHES "^(full|w8a8_train|bf16_train)$")
    message(FATAL_ERROR "DEEPEP_MEGAMOE_BUILD_MODE must be one of: full, w8a8_train, bf16_train")
endif()

set(megamoe_definitions CATLASS_ARCH=3510)
option(DEEPEP_MEGAMOE_UDMA "Use UDMA for remote MegaMoE training payloads" OFF)
if(DEEPEP_MEGAMOE_UDMA)
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_UDMA=1)
endif()
if(DEEPEP_MEGAMOE_TIMER)
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_TIMER=1)
endif()
option(DEEPEP_MEGAMOE_TIMER_DETAIL "Record every training wait and pipeline flag identity" OFF)
if(DEEPEP_MEGAMOE_TIMER_DETAIL)
    if(NOT DEEPEP_MEGAMOE_TIMER)
        message(FATAL_ERROR "TIMER_DETAIL requires TIMER=ON")
    endif()
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_TIMER_DETAIL=1)
endif()
option(DEEPEP_MEGAMOE_BF16_DEV "Compile only the primary BF16 forward (fp32/bf16/transW) variant for fast iteration" OFF)
if(DEEPEP_MEGAMOE_BF16_DEV)
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_BF16_DEV=1)
endif()

set(quantized_include_dirs
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/csrc"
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
    "${PROJECT_SOURCE_DIR}/csrc"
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

# One compile configuration for every entry: all kernels align to the same
# regime (auto-sync off, static compile, tensor API).
set(megamoe_device_flags -O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510
    --cce-auto-infer-kernel-type=false --cce-auto-sync=off -DL2_CACHE_HINT
    -DASCEND_DEEPEP_DIRECT_TENSOR_INPUT=1
    -DASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP=1 -DENABLE_TENSOR_API
    -DNOT_DYNAMIC_COMPILE -DHIGH_PERFORMANCE=1 -DDETERMINISTIC_MODE=0)
foreach(definition IN LISTS megamoe_definitions)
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

# Reconfigure only invalidates an entry if its actual options changed.
function(megamoe_device_object object source)
    set(launcher "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compile_device.py")
    file(GENERATE OUTPUT "${object}.flags" CONTENT "${BISHENG}\n${ARGN}\n")
    # The object cache fingerprints the compiler working directory as well as
    # the full inputs. Keep it stable across different wheel build directories.
    add_custom_command(OUTPUT "${object}"
        COMMAND "${Python_EXECUTABLE}" "${launcher}" "${object}" "${source}" "${BISHENG}" ${ARGN}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS "${source}" "${launcher}" "${BISHENG}" "${object}.flags"
        DEPFILE "${object}.d" VERBATIM)
endfunction()

set(build_inference 0)
set(build_w8a8_train 0)
set(build_bf16_train 0)
set(megamoe_entries moonep_rank)
set(megamoe_host_sources csrc/bindings.cpp csrc/balance.cpp)

if(DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "full")
    set(build_inference 1)
    set(build_w8a8_train 1)
    set(build_bf16_train 1)
elseif(DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "w8a8_train")
    set(build_w8a8_train 1)
elseif(DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "bf16_train")
    set(build_bf16_train 1)
endif()

if(build_w8a8_train)
    list(APPEND megamoe_entries mega_moe_w8a8_forward mega_moe_w8a8_backward)
    list(APPEND megamoe_host_sources csrc/plan_w8a8.cpp csrc/forward_w8a8.cpp csrc/backward_w8a8.cpp)
endif()
if(build_inference)
    list(APPEND megamoe_entries mega_moe mega_moe_w8a8_inference)
    list(APPEND megamoe_host_sources csrc/clock.cpp csrc/wave_window.cpp csrc/plan_quantized.cpp csrc/plan_optimized.cpp
        csrc/plan_urma.cpp csrc/jit/mega_moe_jit.cpp)
    if(NOT build_bf16_train)
        list(APPEND megamoe_host_sources csrc/forward.cpp)
    endif()
    if(NOT build_w8a8_train)
        list(APPEND megamoe_host_sources csrc/plan_w8a8.cpp csrc/forward_w8a8.cpp)
    endif()
endif()
if(build_bf16_train)
    list(APPEND megamoe_entries mega_moe_bf16_forward mega_moe_bf16_backward mega_moe_balance)
    if(NOT DEEPEP_MEGAMOE_BF16_DEV)
        list(APPEND megamoe_entries
            mega_moe_bf16_forward_fp32_none
            mega_moe_bf16_forward_fp32_mxfp8
            mega_moe_bf16_forward_bf16_bf16
            mega_moe_bf16_forward_bf16_none
            mega_moe_bf16_forward_bf16_mxfp8
            mega_moe_bf16_backward_bf16)
    endif()
    list(APPEND megamoe_host_sources csrc/plan_bf16.cpp csrc/forward.cpp csrc/backward.cpp)
endif()

set(megamoe_objects)
foreach(entry IN LISTS megamoe_entries)
    set(entry_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/${entry}.cpp")
    set(object "${CMAKE_CURRENT_BINARY_DIR}/${entry}.o")
    megamoe_device_object("${object}" "${entry_source}" ${megamoe_device_flags})
    list(APPEND megamoe_objects "${object}")
endforeach()

if(build_inference)
    file(GLOB_RECURSE megamoe_headers CONFIGURE_DEPENDS
        "csrc/kernels/mega_moe/*.hpp" "csrc/*.hpp" "${PROJECT_SOURCE_DIR}/csrc/kernels/common/*.hpp")
    list(FILTER megamoe_headers EXCLUDE REGEX "csrc/kernels/mega_moe_urma/|csrc/kernels/mega_moe_common/")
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

    set(optimized_entry "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/quantized/mega_moe.cpp")
    set(panel_entry "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/quantized/mega_moe_panel.cpp")
    # Each Wave entry links only its own panel launchers. Keep the original
    # template signatures and symbols for the default build.
    foreach(cores IN ITEMS 32 28)
        set(wave_flags)
        set(panel_flags)
        set(optimized_object "${CMAKE_CURRENT_BINARY_DIR}/mega_moe_quantized.o")
        if(cores EQUAL 28)
            set(optimized_object "${CMAKE_CURRENT_BINARY_DIR}/mega_moe_quantized_28.o")
            list(APPEND panel_flags -DDEEPEP_PANEL_CORES=28 -DMegaMoePanel=MegaMoePanel28
                -DLaunchPanelKernel=LaunchPanelKernel28 -Dmega_moe_panel_kernel=mega_moe_panel_kernel_28)
            list(APPEND wave_flags -DDEEPEP_MEGAMOE_WAVE_28=1
                -Dmega_moe_optimized_kernel=mega_moe_optimized_kernel_28
                -Dmega_moe_optimized_kernel_do=mega_moe_optimized_kernel_do_28
                -DMegaMoeOptimizedImpl=MegaMoeOptimizedImpl28)
        endif()
        add_custom_command(OUTPUT "${optimized_object}"
            COMMAND "${BISHENG}" ${megamoe_device_flags} ${wave_flags} ${panel_flags}
                -DDEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE=1 -c "${optimized_entry}" -o "${optimized_object}"
            DEPENDS "${optimized_entry}" ${megamoe_headers} VERBATIM)
        list(APPEND megamoe_objects "${optimized_object}")

        foreach(packed IN ITEMS 0 1)
            set(panel_object "${CMAKE_CURRENT_BINARY_DIR}/wave_panel_${cores}_${packed}.o")
            add_custom_command(OUTPUT "${panel_object}"
                COMMAND "${BISHENG}" ${megamoe_device_flags} -DDEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE=1
                    --cce-disable-vf-stack-reserved-ubuf -mllvm -enable-hiipu-vf-loop-unroll
                    -mllvm -cce-aicore-dcpreload-args=false
                    ${panel_flags} -DDEEPEP_PANEL_FP4=${packed} -c "${panel_entry}" -o "${panel_object}"
                DEPENDS "${panel_entry}" ${panel_headers} ${megamoe_headers} VERBATIM)
            list(APPEND megamoe_objects "${panel_object}")
        endforeach()
    endforeach()

    set(clock_entry "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/clock.cpp")
    set(clock_object "${CMAKE_CURRENT_BINARY_DIR}/clock.o")
    add_custom_command(OUTPUT "${clock_object}"
        COMMAND "${BISHENG}" ${megamoe_device_flags} -c "${clock_entry}" -o "${clock_object}"
        DEPENDS "${clock_entry}" VERBATIM)
    list(APPEND megamoe_objects "${clock_object}")
endif()

set(kernel_library "${CMAKE_CURRENT_BINARY_DIR}/libmegamoe_kernel.so")
# A narrower mode may remove prerequisites without producing a newer object.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/megamoe.entries" CONTENT "${megamoe_objects}\n")
add_custom_command(OUTPUT "${kernel_library}"
    COMMAND "${BISHENG}" -shared --cce-fatobj-link ${megamoe_objects}
    "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
    -Wl,--no-as-needed -lruntime -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -ldl
    -Wl,--as-needed -lstdc++ -lm "-Wl,-rpath,$ORIGIN"
    -Wl,-soname,libmegamoe_kernel.so -o "${kernel_library}"
    DEPENDS ${megamoe_objects} "${CMAKE_CURRENT_BINARY_DIR}/megamoe.entries" VERBATIM)
add_custom_target(megamoe_device DEPENDS "${kernel_library}")
add_library(megamoe_kernel SHARED IMPORTED)
set_target_properties(megamoe_kernel PROPERTIES IMPORTED_LOCATION "${kernel_library}")

if(build_inference)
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
endif()

pybind11_add_module(megamoe_ext ${megamoe_host_sources})
set_target_properties(megamoe_ext PROPERTIES OUTPUT_NAME _C CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
    INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
target_include_directories(megamoe_ext PRIVATE ${quantized_include_dirs} ${bf16_include_dirs}
    ${TORCH_INCLUDE_DIRS} "${TORCH_NPU_PATH}/include" "${TORCH_NPU_PATH}/..")
separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(megamoe_ext PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
target_compile_definitions(megamoe_ext PRIVATE ${megamoe_definitions}
    DEEPEP_MEGAMOE_BUILD_MODE="${DEEPEP_MEGAMOE_BUILD_MODE}"
    DEEPEP_MEGAMOE_BUILD_INFERENCE=${build_inference}
    DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN=${build_w8a8_train}
    DEEPEP_MEGAMOE_BUILD_BF16_TRAIN=${build_bf16_train})
if(build_inference)
    target_compile_definitions(megamoe_ext PRIVATE
        "DEEPEP_MEGAMOE_PI_ON_CHIP=${_mega_pi_on_chip}"
        "DEEPEP_MEGAMOE_JIT_SIGNATURE=\"${DEEPEP_MEGAMOE_JIT_SIGNATURE}\"")
    deepep_apply_deepjit(megamoe_ext)
endif()
target_link_libraries(megamoe_ext PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
    "${DEEPEP_TORCH_NPU}" megamoe_kernel shmem ascendcl ascend_runtime ${CMAKE_DL_LIBS})
target_link_directories(megamoe_ext PRIVATE "${ASCEND_HOME_PATH}/lib64")
if(build_inference)
    target_link_libraries(megamoe_ext PRIVATE platform tiling_api hcomm c_sec)
else()
    target_link_libraries(megamoe_ext PRIVATE platform tiling_api)
endif()
target_link_options(megamoe_ext PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
add_dependencies(megamoe_ext megamoe_device)

install(TARGETS megamoe_ext LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
install(FILES "${kernel_library}" DESTINATION ../deep_ep_experimental/megamoe)
