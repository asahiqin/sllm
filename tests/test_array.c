//
// Unit tests for array module (include/array.h, tools/array.c).
// Note: foreach uses closed-interval [begin, end] (pointer <= end),
// which differs from mat_init's half-open [begin, end) convention.
//

#include "array.h"
#include "test_common.h"

static void add_bias_op(float *elem, void *ctx)
{
    const float bias = *(const float *)ctx;
    *elem += bias;
}

static void sum_ctx_op(float *elem, void *ctx)
{
    float *acc = ctx;
    *acc += *elem;
}

static void double_op(float *elem, void *ctx)
{
    (void)ctx;
    *elem *= 2.0f;
}

static void test_foreach_inclusive_range(const char *test_name_)
{
    float arr[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float bias = 10.0f;

    foreach(arr, arr + 3, add_bias_op, &bias);

    EXPECT_NEAR(11.0f, arr[0], 1e-6f);
    EXPECT_NEAR(12.0f, arr[1], 1e-6f);
    EXPECT_NEAR(13.0f, arr[2], 1e-6f);
    EXPECT_NEAR(14.0f, arr[3], 1e-6f);
}

static void test_foreach_single_element(const char *test_name_)
{
    float val = 7.5f;
    foreach(&val, &val, double_op, nullptr);
    EXPECT_NEAR(15.0f, val, 1e-6f);
}

static void test_foreach_ctx_accumulate(const char *test_name_)
{
    float arr[3] = {1.5f, 2.5f, 6.0f};
    float sum = 0.0f;
    foreach(arr, arr + 2, sum_ctx_op, &sum);
    EXPECT_NEAR(10.0f, sum, 1e-6f);
}

int main(void)
{
    RUN_TEST(test_foreach_inclusive_range);
    RUN_TEST(test_foreach_single_element);
    RUN_TEST(test_foreach_ctx_accumulate);
    return test_summary("test_array");
}
