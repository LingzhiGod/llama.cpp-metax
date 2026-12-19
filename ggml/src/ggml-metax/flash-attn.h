#pragma once

#include "kernels.h"

bool mx_flash_official(const ggml_tensor * op, mcStream_t stream, void * scratch, size_t bytes);
