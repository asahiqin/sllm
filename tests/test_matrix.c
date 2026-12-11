//
// Unit tests for tensor module (include/tensor.h, src/tensor.c).
// Note: matrix_to_str is declared in tensor.h but not implemented, so it is skipped.
// Note: matrix((MatrixConfig){2, 3}) is not invoked directly because src/tensor.c:21
// hits assert(config.col == config.row) when va_start makes va_list non-null.
//

#include "tensor.h"
#include "test_common.h"

static float square_op(float x)
{
    return x * x;
}

static float scale_ctx_op(float x, void *ctx)
{
    const float factor = *(const float *)ctx;
    return x * factor;
}

static void test_matrix_square_zero_init(const char *test_name_)
{
    Matrix m = matrix((MatrixConfig){.row = 2, .col = 2});
    EXPECT_EQ_SIZE(2, m.row);
    EXPECT_EQ_SIZE(2, m.col);
    EXPECT_TRUE(m.p != nullptr);
    if (m.p != nullptr)
    {
        for (size_t i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(0.0f, m.p[i], 1e-6f);
        }
    }
    matrix_destroy(&m);
    EXPECT_EQ_SIZE(0, m.row);
    EXPECT_EQ_SIZE(0, m.col);
    EXPECT_TRUE(m.begin == nullptr);
    EXPECT_TRUE(m.end == nullptr);
}

static void test_mat_init_and_null_storage(const char *test_name_)
{
    float buf[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    Matrix m = {.row = 2, .col = 3, .p = buf};
    EXPECT_TRUE(matrix_init(&m));
    EXPECT_TRUE(m.begin == buf);
    EXPECT_TRUE(m.end == buf + 6);

    Matrix empty = {.row = 2, .col = 3, .p = nullptr};
    EXPECT_TRUE(!matrix_init(&empty));
}

static void test_mat_get_indexing(const char *test_name_)
{
    float buf[6] = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f
    };
    Matrix m = {.row = 2, .col = 3, .p = buf};
    EXPECT_TRUE(matrix_init(&m));

    EXPECT_NEAR(1.0f, *matrix_get(&m, 0, 0), 1e-6f);
    EXPECT_NEAR(3.0f, *matrix_get(&m, 0, 2), 1e-6f);
    EXPECT_NEAR(4.0f, *matrix_get(&m, 1, 0), 1e-6f);
    EXPECT_NEAR(6.0f, *matrix_get(&m, 1, 2), 1e-6f);

    *matrix_get(&m, 1, 1) = 42.0f;
    EXPECT_NEAR(42.0f, buf[4], 1e-6f);
}

static void test_mat_mul_shape_and_zeroed_output(const char *test_name_)
{
    float a_buf[6] = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f
    };
    float b_buf[6] = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f
    };
    Matrix a = {.row = 2, .col = 3, .p = a_buf};
    Matrix b = {.row = 3, .col = 2, .p = b_buf};

    MatrixConfig out_cfg = matrix_mul((MatrixOpParam){.a = &a, .b = &b, .out = nullptr});
    EXPECT_EQ_SIZE(2, out_cfg.row);
    EXPECT_EQ_SIZE(2, out_cfg.col);

    Matrix out = matrix(out_cfg);
    (void)matrix_mul((MatrixOpParam){.a = &a, .b = &b, .out = &out});

    const float expected[4] = {22.0f, 28.0f, 49.0f, 64.0f};
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(expected[i], out.p[i], 1e-5f);
    }
    matrix_destroy(&out);
}

static void test_mat_mul_rectangular_output(const char *test_name_)
{
    float a_buf[6] = {
        1.0f, 2.0f, 3.0f,
        0.0f, -1.0f, 2.0f
    };
    float b_buf[12] = {
        1.0f, 0.0f, 2.0f, 1.0f,
        0.0f, 1.0f, -1.0f, 2.0f,
        3.0f, 1.0f, 0.0f, -1.0f
    };
    float out_buf[8] = {0.0f};

    Matrix a = {.row = 2, .col = 3, .p = a_buf};
    Matrix b = {.row = 3, .col = 4, .p = b_buf};
    Matrix out = {.row = 2, .col = 4, .p = out_buf};

    const MatrixConfig cfg = matrix_mul((MatrixOpParam){.a = &a, .b = &b, .out = &out});
    EXPECT_EQ_SIZE(2, cfg.row);
    EXPECT_EQ_SIZE(4, cfg.col);

    const float expected[8] = {
        10.0f, 5.0f, 0.0f, 2.0f,
        6.0f, 1.0f, 1.0f, -4.0f
    };
    for (size_t i = 0; i < 8; ++i)
    {
        EXPECT_NEAR(expected[i], out.p[i], 1e-5f);
    }
}

static void test_mat_mul_reused_nonzero_output(const char *test_name_)
{
    float a_buf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b_buf[4] = {2.0f, 0.0f, 1.0f, 2.0f};
    float out_buf[4] = {10.0f, 10.0f, 10.0f, 10.0f};

    Matrix a = {.row = 2, .col = 2, .p = a_buf};
    Matrix b = {.row = 2, .col = 2, .p = b_buf};
    Matrix out = {.row = 2, .col = 2, .p = out_buf};

    (void)matrix_mul((MatrixOpParam){.a = &a, .b = &b, .out = &out});

    const float expected[4] = {4.0f, 4.0f, 10.0f, 8.0f};
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(expected[i], out.p[i], 1e-5f);
    }
}

static void test_mat_hadamard_product_out_of_place(const char *test_name_)
{
    float a_buf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b_buf[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float out_buf[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    Matrix a = {.row = 2, .col = 2, .p = a_buf};
    Matrix b = {.row = 2, .col = 2, .p = b_buf};
    Matrix out = {.row = 2, .col = 2, .p = out_buf};

    matrix_hadamard_product((MatrixOpParam){.a = &a, .b = &b, .out = &out});

    const float expected[4] = {5.0f, 12.0f, 21.0f, 32.0f};
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(expected[i], out.p[i], 1e-6f);
    }
}

static void test_mat_hadamard_product_inplace(const char *test_name_)
{
    float a_buf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b_buf[4] = {5.0f, 6.0f, 7.0f, 8.0f};

    Matrix a = {.row = 2, .col = 2, .p = a_buf};
    Matrix b = {.row = 2, .col = 2, .p = b_buf};

    matrix_hadamard_product((MatrixOpParam){.a = &a, .b = &b, .out = nullptr});

    const float expected[4] = {5.0f, 12.0f, 21.0f, 32.0f};
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(expected[i], a.p[i], 1e-6f);
    }
}

static void test_mat_scale_shift(const char *test_name_)
{
    float a_buf[4] = {1.0f, 2.0f, -3.0f, 4.0f};
    float out_buf[4] = {0.0f};

    Matrix a = {.row = 2, .col = 2, .p = a_buf};
    Matrix out = {.row = 2, .col = 2, .p = out_buf};

    matrix_scale_shift((MatrixOpParam){.a = &a, .b = nullptr, .out = &out}, 2.0f, -1.0f);
    const float expected_oop[4] = {1.0f, 3.0f, -7.0f, 7.0f};
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(expected_oop[i], out.p[i], 1e-6f);
    }

    matrix_scale_shift(inplace_param(&a), 0.5f, 3.0f);
    const float expected_ip[4] = {3.5f, 4.0f, 1.5f, 5.0f};
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(expected_ip[i], a.p[i], 1e-6f);
    }
}

static void test_mat_foreach_and_ctx(const char *test_name_)
{
    float a_buf[3] = {2.0f, -3.0f, 4.0f};
    float out_buf[3] = {0.0f};
    Matrix a = {.row = 1, .col = 3, .p = a_buf};
    Matrix out = {.row = 1, .col = 3, .p = out_buf};

    matrix_foreach((MatrixOpParam){.a = &a, .b = nullptr, .out = &out}, square_op);
    EXPECT_NEAR(4.0f, out.p[0], 1e-6f);
    EXPECT_NEAR(9.0f, out.p[1], 1e-6f);
    EXPECT_NEAR(16.0f, out.p[2], 1e-6f);

    float factor = 3.0f;
    matrix_foreach_ctx(inplace_param(&a), scale_ctx_op, &factor);
    EXPECT_NEAR(6.0f, a.p[0], 1e-6f);
    EXPECT_NEAR(-9.0f, a.p[1], 1e-6f);
    EXPECT_NEAR(12.0f, a.p[2], 1e-6f);
}

int main(void)
{
    RUN_TEST(test_matrix_square_zero_init);
    RUN_TEST(test_mat_init_and_null_storage);
    RUN_TEST(test_mat_get_indexing);
    RUN_TEST(test_mat_mul_shape_and_zeroed_output);
    RUN_TEST(test_mat_mul_rectangular_output);
    RUN_TEST(test_mat_mul_reused_nonzero_output);
    RUN_TEST(test_mat_hadamard_product_out_of_place);
    RUN_TEST(test_mat_hadamard_product_inplace);
    RUN_TEST(test_mat_scale_shift);
    RUN_TEST(test_mat_foreach_and_ctx);
    return test_summary("test_matrix");
}
