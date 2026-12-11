//
// Created by asahiqin on 2026/12/4.
//

#include "../include/ops.h"

#include <math.h>
#include <tensor.h>
#include <macro.h>

#include "array.h"

static float s_max(float x, void *m)
{
    *(float *)m = __max(x, *(float *)m);
    return x;
}

static float s_sum(float x, void *m)
{
    *(float *)m += x;
    return x;
}

void softmax(Matrix *a)
{
    float m;
    matrix_foreach_ctx(inplace_param(a), s_max, &m);
    matrix_scale_shift(inplace_param(a), 1.0f, -m);
    matrix_foreach(inplace_param(a), expf);
    float sum;
    matrix_foreach_ctx(inplace_param(a), s_sum, &sum);
    matrix_scale_shift(inplace_param(a), 1.0f / sum, 0);
}

static float s_sum_square(float x, void *m)
{
    *(float *)m += x*x;
    return x;
}

void rmsnorm(MatrixOpParam param)
{
    float ss = 0;
    matrix_foreach_ctx(inplace_param(param.a), s_sum_square, &ss);
    ss = 1.0 /( ss / (float)param.a->row * (float)param.a->col + 1e-5);
    // O(n^2) ? hyw
    matrix_scale_shift((MatrixOpParam){.a = param.a, .out = param.out, .b = nullptr}, ss, 0.0);
    matrix_hadamard_product((MatrixOpParam){.a = param.out, .b = param.b, .out = nullptr});
}

size_t sample_argmax(Array probabilities)
{
    // return the index that has the highest probability
    size_t max_i = 0;
    float max_p = *probabilities.begin;
    for (size_t i = 1; probabilities.begin + i <= probabilities.end; ++i) {
        if (probabilities.begin[i] > max_p) {
            max_i = i;
            max_p = probabilities.begin[i];
        }
    }
    return max_i;
}


size_t sample_mult(Array probabilities, float coin)
{
    float cdf = 0.0f;
    for (size_t i = 0; probabilities.begin + i <= probabilities.end; ++i) {
        cdf += probabilities.begin[i];
        if (coin < cdf) return i;
    }
    return probabilities.length - 1;
}

int prob_compare(const void *a, const void *b)
{
    ProbIndex *_a = a;
    ProbIndex *_b = b;
    if (_a->prob > _b->prob) return Greater;
    if (_a->prob < _b->prob) return Less;
    return Equal;
};

size_t sample_top_p(Array probabilities, float top_p, ProbIndex* prob_index, float coin)
{
    int n0 = 0;
    const float cutoff = (1.0f - top_p) / (float)(probabilities.length - 1);
    for (int i = 0; probabilities.begin + i <= probabilities.end; ++i) {
        if (probabilities.begin[i] >= cutoff) {
            prob_index[n0].index = i;
            prob_index[n0].prob = probabilities.begin[i];
            n0++;
        }
    }
    qsort(prob_index, n0, sizeof(ProbIndex), prob_compare);

    // truncate the list where cumulative probability exceeds topp
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        cumulative_prob += prob_index[i].prob;
        if (cumulative_prob > top_p) {
            last_idx = i;
            break;
        }
    }
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += prob_index[i].prob;
        if (r < cdf) {
            return prob_index[i].index;
        }
    }
    return prob_index[last_idx].index; // in case of rounding errors
}