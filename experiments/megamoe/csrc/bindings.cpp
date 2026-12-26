#include "bindings.hpp"

PYBIND11_MODULE(_C, module)
{
    BindMegaMoE(module);
}
