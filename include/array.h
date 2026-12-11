//
// Created by asahiqin on 2026/12/4.
//

#ifndef SLLM_ARRAY_H
#define SLLM_ARRAY_H
#include <stdlib.h>
void foreach(float *begin, const float *end, void(* func)(float *, void* ctx), void *ctx);


typedef struct
{
    size_t length;
    float *begin;
    float *end;
} Array;

typedef struct 
{
    size_t length;
    size_t size;
    void *begin;
    void *end;
} ArrayVoid;
#endif //SLLM_ARRAY_H
