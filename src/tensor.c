//
// Created by asahiqin on 2026/12/4.
//

#include "tensor.h"

#include <assert.h>
#include <math.h>
#include <stdarg.h>

#include "array.h"

Matrix matrix(MatrixConfig config)
{
    float *p = calloc(config.row * config.col, sizeof(float));
    return (Matrix){
        .col = config.col,
        .row = config.row,
        .p = p
    };
}

bool matrix_init(Matrix *x)
{
    if (x->p == nullptr) return false;
    if (x->p + x->col*x->row == nullptr) return false;
    x->begin = x->p;
    x->end = x->p + x->col * x->row;
    return true;
}

float *matrix_get(const Matrix *m, size_t row, size_t col)
{
    assert(row < m->row && col < m->col);
    return m->p + row * m->col + col;
}

MatrixConfig matrix_mul(MatrixOpParam param)
{
    const Matrix *a = param.a;
    const Matrix *b = param.b;
    Matrix *out = param.out;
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
            float *point = matrix_get(out, r, c);
            assert(point != nullptr);
            for (size_t k = 0; k < a->col; ++k)
                *point += *matrix_get(a, r, k) * *matrix_get(b, k, c);
        }
    }
    return (MatrixConfig){.row = a->row, .col = b->col};
}


void matrix_hadamard_product(MatrixOpParam param)
{
    Matrix *out = param.out != nullptr ? param.out : param.a;
    assert(param.a->col == param.b->col && param.a->row == param.b->row);
    assert(param.a->col == out->col && param.a->row == out->row);
    for (size_t r = 0; r < out->row * out->col; ++r)
    {
        float *point = out->p + r;
        float *b = param.b->p + r;
        float *a = param.a->p + r;
        assert(point != nullptr && a != nullptr && b != nullptr);
        *point += *a * *b;
    }
}

void matrix_scale_shift(MatrixOpParam param, float a, float b)
{
    Matrix *out = param.out != nullptr ? param.out : param.a;
    assert(param.a->row == out->row && out->col == param.a->col);
    for (size_t r = 0; r < out->row * out->col; ++r)
        out->p[r] = a * param.a->p[r] + b;
}

void matrix_foreach(MatrixOpParam param, float (* func)(float))
{
    Matrix *out = param.out != nullptr ? param.out : param.a;
    assert(param.a->row == out->row && out->col == param.a->col);
    for (size_t r = 0; r < out->row * out->col; ++r)
        out->p[r] = func(param.a->p[r]);
}

void matrix_foreach_ctx(MatrixOpParam param, float (* func)(float, void *), void *ctx)
{
    Matrix *out = param.out != nullptr ? param.out : param.a;
    assert(param.a->row == out->row && out->col == param.a->col);
    for (size_t r = 0; r < out->row * out->col; ++r)
        out->p[r] = func(param.a->p[r], ctx);
}

void matrix_destroy(Matrix *x)
{
    free(x->p);
    x->row = 0;
    x->col = 0;
    x->begin = nullptr;
    x->end = nullptr;
}
