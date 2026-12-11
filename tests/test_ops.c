//
// Unit tests for ops module (include/ops.h, src/ops.c).
// Forward declarations are provided locally for sample_* because they are
// currently implemented in src/ops.c without declarations in include/ops.h.
//

#include <math.h>
#include "array.h"
#include "ops.h"
#include "tensor.h"
#include "test_common.h"

size_t sample_argmax(Array probabilities);
size_t sample_mult(Array probabilities, float coin);
size_t sample_top_p(Array probabilities, float top_p, ProbIndex *prob_index, float coin);

static Array make_closed_array(float *data, size_t len)
{
    return (Array){
        .length = len,
        .begin = data,
        .end = data + len - 1
    };
}

static void test_prob_compare(const char *test_name_)
{
    const ProbIndex high = {.prob = 0.8f, .index = 1};
    const ProbIndex low = {.prob = 0.2f, .index = 2};
    const ProbIndex tie = {.prob = 0.8f, .index = 5};

    EXPECT_EQ_INT(Greater, prob_compare(&high, &low));
    EXPECT_EQ_INT(Less, prob_compare(&low, &high));
    EXPECT_EQ_INT(Equal, prob_compare(&high, &tie));
}

static void test_sample_argmax(const char *test_name_)
{
    float p1[4] = {0.1f, 0.5f, 0.2f, 0.2f};
    EXPECT_EQ_SIZE(1, sample_argmax(make_closed_array(p1, 4)));

    float p2[4] = {0.7f, 0.1f, 0.1f, 0.1f};
    EXPECT_EQ_SIZE(0, sample_argmax(make_closed_array(p2, 4)));

    float p_tie[3] = {0.3f, 0.4f, 0.4f};
    EXPECT_EQ_SIZE(1, sample_argmax(make_closed_array(p_tie, 3)));

    float p_single[1] = {1.0f};
    EXPECT_EQ_SIZE(0, sample_argmax(make_closed_array(p_single, 1)));
}

static void test_sample_mult(const char *test_name_)
{
    float probs[3] = {0.2f, 0.5f, 0.3f};
    const Array arr = make_closed_array(probs, 3);

    EXPECT_EQ_SIZE(0, sample_mult(arr, 0.0f));
    EXPECT_EQ_SIZE(0, sample_mult(arr, 0.19f));
    EXPECT_EQ_SIZE(1, sample_mult(arr, 0.25f));
    EXPECT_EQ_SIZE(1, sample_mult(arr, 0.69f));
    EXPECT_EQ_SIZE(2, sample_mult(arr, 0.80f));
    EXPECT_EQ_SIZE(2, sample_mult(arr, 1.0f));
}

static void test_sample_top_p(const char *test_name_)
{
    // Sorted descending: idx 2 (0.50), idx 0 (0.30), idx 3 (0.15), idx 1 (0.05)
    // With top_p = 0.75: cumulative 0.50 -> +0.30 = 0.80 > 0.75 => nucleus = {idx 2, idx 0}
    // cutoff = (1 - 0.75) / 3 = 0.0833..., cumulative_prob = 0.80
    float probs[4] = {0.30f, 0.05f, 0.50f, 0.15f};
    ProbIndex workspace[4] = {0};
    const Array arr = make_closed_array(probs, 4);

    // coin = 0.4 => r = 0.32 < 0.50 => selects idx 2
    EXPECT_EQ_SIZE(2, sample_top_p(arr, 0.75f, workspace, 0.4f));

    // coin = 0.8 => r = 0.64 >= 0.50 (< 0.80) => selects idx 0
    EXPECT_EQ_SIZE(0, sample_top_p(arr, 0.75f, workspace, 0.8f));
}

static void test_softmax_values_and_stability(const char *test_name_)
{
    float data[3] = {1.0f, 2.0f, 3.0f};
    Matrix m = {.row = 1, .col = 3, .p = data};
    softmax(&m);

    const float e0 = expf(-2.0f);
    const float e1 = expf(-1.0f);
    const float e2 = expf(0.0f);
    const float denom = e0 + e1 + e2;

    EXPECT_NEAR(e0 / denom, m.p[0], 1e-5f);
    EXPECT_NEAR(e1 / denom, m.p[1], 1e-5f);
    EXPECT_NEAR(e2 / denom, m.p[2], 1e-5f);
    EXPECT_NEAR(1.0f, m.p[0] + m.p[1] + m.p[2], 1e-5f);
}

static void test_softmax_very_negative_logits(const char *test_name_)
{
    // Exposes uninitialized `float m` (if stack happens to be >= 0, expf(-1000) underflows to 0 -> NaN)
    float data[3] = {-1000.0f, -1001.0f, -1002.0f};
    Matrix m = {.row = 1, .col = 3, .p = data};
    softmax(&m);

    const float e0 = expf(0.0f);
    const float e1 = expf(-1.0f);
    const float e2 = expf(-2.0f);
    const float denom = e0 + e1 + e2;

    EXPECT_NEAR(e0 / denom, m.p[0], 1e-5f);
    EXPECT_NEAR(e1 / denom, m.p[1], 1e-5f);
    EXPECT_NEAR(e2 / denom, m.p[2], 1e-5f);
}

static void test_rmsnorm_vector(const char *test_name_)
{
    float x_buf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float w_buf[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    float out_buf[4] = {0.0f};

    Matrix x = {.row = 1, .col = 4, .p = x_buf};
    Matrix w = {.row = 1, .col = 4, .p = w_buf};
    Matrix out = {.row = 1, .col = 4, .p = out_buf};

    rmsnorm((MatrixOpParam){.a = &x, .b = &w, .out = &out});

    const float mean_sq = (1.0f + 4.0f + 9.0f + 16.0f) / 4.0f;
    const float inv_rms = 1.0f / sqrtf(mean_sq + 1e-5f);
    for (size_t i = 0; i < 4; ++i)
    {
        const float expected = x_buf[i] * inv_rms * w_buf[i];
        EXPECT_NEAR(expected, out.p[i], 1e-5f);
    }
}

static void test_rmsnorm_2d_matrix(const char *test_name_)
{
    float x_buf[6] = {1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f};
    float w_buf[6] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float out_buf[6] = {0.0f};

    Matrix x = {.row = 2, .col = 3, .p = x_buf};
    Matrix w = {.row = 2, .col = 3, .p = w_buf};
    Matrix out = {.row = 2, .col = 3, .p = out_buf};

    rmsnorm((MatrixOpParam){.a = &x, .b = &w, .out = &out});

    const float mean_sq = (1.0f + 4.0f + 9.0f) / 3.0f;
    const float inv_rms = 1.0f / sqrtf(mean_sq + 1e-5f);
    for (size_t i = 0; i < 6; ++i)
    {
        EXPECT_NEAR(x_buf[i] * inv_rms * w_buf[i], out.p[i], 1e-5f);
    }
}

int main(void)
{
    RUN_TEST(test_prob_compare);
    RUN_TEST(test_sample_argmax);
    RUN_TEST(test_sample_mult);
    RUN_TEST(test_sample_top_p);
    RUN_TEST(test_softmax_values_and_stability);
    RUN_TEST(test_softmax_very_negative_logits);
    RUN_TEST(test_rmsnorm_vector);
    RUN_TEST(test_rmsnorm_2d_matrix);
    return test_summary("test_ops");
}
