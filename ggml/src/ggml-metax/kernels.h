#pragma once

#include "ggml.h"
#include <mcr/mc_runtime.h>

bool metax_supports_op(const ggml_tensor * op);
void metax_launch(const ggml_tensor * op, mcStream_t stream, int wave_size);
void metax_pack_f16(const ggml_tensor * src, int first, int rows, uint16_t * dst, mcStream_t stream);
