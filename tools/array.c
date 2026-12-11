//
// Created by asahiqin on 2026/12/4.
//

#include "array.h"
#include <stdarg.h>

void foreach(float *begin, const float *end, void(* func)(float *, void *ctx), void *ctx)
{
    va_list env = nullptr;
    for (float *pointer = begin; pointer <= end; ++pointer)
    {
        func(pointer, ctx);
    }
};