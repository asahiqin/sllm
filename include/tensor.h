//
// Created by asahiqin on 2026/12/4.
//

#ifndef SLLM_TENSOR_H
#define SLLM_TENSOR_H
#include <stddef.h>
#include <marco.h>
#include <stdlib.h>
#define null_matrix (Matrix){.row = 0, .col = 0, .p = nullptr}

typedef struct
{
    size_t row;
    size_t col;
} MatrixConfig;

typedef struct
{
    size_t row;
    size_t col;
    double *p;
    size_t capacity;
} Matrix;

// Build a matrix from MatrixConfig
Matrix matrix(MatrixConfig config);

// We consider row and col start from 0
double *matrix_get(const Matrix *m, size_t row, size_t col);

// To product two matrix a and b, put the result in out
// When out is nullptr, the result is the size of the multiplication will generate
[[nodiscard]] MatrixConfig mat_mul(const Matrix *a, const Matrix *b, Matrix *out);
char* matrix_to_str();

// Get the Error Sum Between two Matrix
// Be careful! The Matrx is double, so do not compare directly
double matrix_get_error(const Matrix *a, const Matrix *b);

// Exp
bool matrix_exp(Matrix *a);

// Sum
static double matrix_sum(const Matrix *a);
void matrx_destroy(Matrix *a);
#endif //SLLM_TENSOR_H
