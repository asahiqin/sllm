//
// Created by asahiqin on 2026/12/4.
//

#include "tensor.h"

#include <assert.h>
#include <math.h>

Matrix matrix(MatrixConfig config)
{
    double *p = calloc(config.row * config.col, sizeof(double));
    return (Matrix){
        .col = config.col,
        .row = config.row,
        .capacity = config.row * config.col,
        .p = p
    };
}

double *matrix_get(const Matrix *m, size_t row, size_t col)
{
    assert(row < m->row && col < m->col);
    return m->p + row * m->col + col;
}

MatrixConfig mat_mul(const Matrix *a, const Matrix *b, Matrix *out)
{
    assert(a->col == b->row);
    if (out == nullptr)
    {
        return (MatrixConfig){.row = a->row, .col = b->col};
    }
    // We consider the matrix's row and col start at 0
    for (size_t r = 0; r < out->row; ++r)
    {
        for (size_t c = 0; c < out->col; ++c)
        {
            // b's col * a's row
            double *point = matrix_get(out, r, c);
            for (size_t k = 0; k < a->col; ++k)
                *point += *matrix_get(a, r, k) * *matrix_get(b, k, c);
        }
    }
    return (MatrixConfig){.row = a->row, .col = b->col};
}

double matrix_get_error(const Matrix *a, const Matrix *b)
{
    double error = 0.0;
    assert(a->col == b->col && a->row == b->row);
    for (size_t c = 0; c < a->col; ++c)
        for (size_t r = 0; r < a->row; ++r)
            error += fabs(*matrix_get(a, c, r) - *matrix_get(b, c, r));
    return error;
}

bool matrix_exp(Matrix *a)
{
    for (size_t r = 0; r < a->row; ++r)
        for (size_t c = 0; c < a->col; ++c)
        {
            double *p = matrix_get(a, r, c);
            const double t = *p;
            *p = exp(t);
        }
    return true;
}

bool matrix_sqrt(Matrix *a)
{
    for (size_t r = 0; r < a->row; ++r)
        for (size_t c = 0; c < a->col; ++c)
        {
            double *p = matrix_get(a, r, c);
            const double t = *p;
            *p = sqrt(t);
        }
    return true;
}

static double matrix_sum(const Matrix *a)
{
    double s = 0;
    for (size_t i = 0; i < a->row * a->col; ++i)
    {
        s += a->p[i];
    }
    return s;
}

void MatrixDestroy(Matrix *a)
{
    a->capacity = 0;
    free(a->p);
}
