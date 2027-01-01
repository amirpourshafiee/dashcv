// Model file: "DASHMDL1", then little-endian uint32 supports, cells, cart_cells, out_dim, then float mag_power, support, pool, mean, projection.
#pragma once
#include <cstddef>
#include "dash.hpp"
bool read_model(const void* data, size_t size, dash::Model& out);
extern "C" const unsigned char dashsdk_builtin_model[];
extern "C" const size_t dashsdk_builtin_model_size;
