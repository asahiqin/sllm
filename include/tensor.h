//
// Created by asahiqin on 2026/12/4.
//

#ifndef SLLM_TENSOR_H
#define SLLM_TENSOR_H
#include <stddef.h>
#include <macro.h>
#include <stdlib.h>

#define inplace_param(x) (MatrixOpParam){.a = x, .b = nullptr, .out = nullptr}
typedef enum
{
    Add, Sub, Mul, Div
} Ops;
typedef struct
{
    size_t row;
    size_t col;
} MatrixConfig;

typedef struct
{
    size_t row;
    size_t col;
    float *p;
    float *begin;
    float *end;
} Matrix;

typedef struct
{
    Matrix *a;
    Matrix *b;
    Matrix *out;
} MatrixOpParam;
// Build a matrix from MatrixConfig
Matrix matrix(MatrixConfig config);

bool matrix_init(Matrix *);

// We consider row and col start from 0
float *matrix_get(const Matrix *m, size_t row, size_t col);

// To product two matrix a and b, put the result in out
// When out is nullptr, the result is the size of the multiplication will generate
[[nodiscard]] MatrixConfig matrix_mul(MatrixOpParam);

char* matrix_to_str(const Matrix *x);

void matrix_hadamard_product(MatrixOpParam);

// Do not need MatrixOpParam.b
// Calc aX + b
void matrix_scale_shift(MatrixOpParam param, float a, float b);


// Do not need MatrixOpParam.b
void matrix_foreach(MatrixOpParam param, float (* func)(float));

void matrix_foreach_ctx(MatrixOpParam param, float (* func)(float, void *), void *ctx);

void matrix_destroy(Matrix *x);
#endif //SLLM_TENSOR_H
