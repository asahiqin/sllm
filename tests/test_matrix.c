//
// Created by asahiqin on 2026/12/4.
//

#include <assert.h>

#include "tensor.h"

int main()
{
    Matrix m_1 = {.row = 2, .col = 3, .p = (double[]){
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f
    }, .capacity = 6};
    Matrix m_2 = {.row = 3, .col = 2, .p = (double[]){
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f
    }, .capacity = 6};
    Matrix out = matrix(mat_mul(&m_1, &m_2, nullptr));
    (void)mat_mul(&m_1, &m_2, &out);
    Matrix out_test = {
        .row = 2, .col = 2, .capacity = 4,
        .p = (double[]){
            22.0, 28.0,
            49.0, 64.0
        }
    };
    assert(matrix_get_error(&out, &out_test) < 1e-5);
    return 0;
}