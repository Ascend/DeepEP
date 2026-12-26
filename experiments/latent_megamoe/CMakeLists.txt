set(shared_ffn "${CMAKE_CURRENT_BINARY_DIR}/shared_ffn.o")
set(shared_src "${CMAKE_CURRENT_SOURCE_DIR}/../common/csrc/kernels/mega_moe/shared_ffn.cpp")
add_custom_command(OUTPUT "${shared_ffn}"
    COMMAND "${BISHENG}" ${megamoe_device_flags} -c "${shared_src}" -o "${shared_ffn}"
    DEPENDS "${shared_src}" ${megamoe_headers} VERBATIM)
add_moe_operator(latent_megamoe "${shared_ffn}")
