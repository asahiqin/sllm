//
// Created by asahiqin on 2026/12/4.
//

#ifndef SLLM_OPS_H
#define SLLM_OPS_H
#include <tensor.h>
typedef enum
{
    Greater = -1, Less = 1, Equal = 0
} CompareResult;
void softmax(Matrix *x);

// b is weight
void rmsnorm(MatrixOpParam);

typedef struct {
    float prob;
    size_t index;
} ProbIndex;

int prob_compare(const void *a, const void *b);
#endif //SLLM_OPS_H
