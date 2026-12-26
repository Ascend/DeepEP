#pragma once

#include <pybind11/pybind11.h>

// Each extension registers its own plan types and owns its own JIT state.
void BindMegaMoE(pybind11::module_& module);
