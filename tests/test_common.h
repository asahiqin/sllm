#ifndef SLLM_TEST_COMMON_H
#define SLLM_TEST_COMMON_H

#include <math.h>
#include <stddef.h>
#include <stdio.h>

typedef struct
{
    size_t total_cases;
    size_t failed_cases;
    bool current_case_failed;
} TestRunner;

static TestRunner g_test_runner = {0};

static inline void test_fail_msg(const char *file, int line, const char *case_name, const char *expr)
{
    if (!g_test_runner.current_case_failed)
    {
        g_test_runner.failed_cases++;
        g_test_runner.current_case_failed = true;
    }
    fprintf(stderr, "  [FAIL] %s (%s:%d): %s\n", case_name, file, line, expr);
}

static inline void test_fail_near_msg(const char *file, int line, const char *case_name,
                                      float expected, float actual, float tol)
{
    if (!g_test_runner.current_case_failed)
    {
        g_test_runner.failed_cases++;
        g_test_runner.current_case_failed = true;
    }
    fprintf(stderr,
            "  [FAIL] %s (%s:%d): expected %.6f, got %.6f (tol=%.6g)\n",
            case_name, file, line, (double)expected, (double)actual, (double)tol);
}

static inline void test_fail_size_msg(const char *file, int line, const char *case_name,
                                      size_t expected, size_t actual)
{
    if (!g_test_runner.current_case_failed)
    {
        g_test_runner.failed_cases++;
        g_test_runner.current_case_failed = true;
    }
    fprintf(stderr,
            "  [FAIL] %s (%s:%d): expected %zu, got %zu\n",
            case_name, file, line, expected, actual);
}

static inline void test_fail_int_msg(const char *file, int line, const char *case_name,
                                     int expected, int actual)
{
    if (!g_test_runner.current_case_failed)
    {
        g_test_runner.failed_cases++;
        g_test_runner.current_case_failed = true;
    }
    fprintf(stderr,
            "  [FAIL] %s (%s:%d): expected %d, got %d\n",
            case_name, file, line, expected, actual);
}

#define EXPECT_TRUE(cond) \
    do \
    { \
        if (!(cond)) \
        { \
            test_fail_msg(__FILE__, __LINE__, test_name_, #cond); \
        } \
    } while (0)

#define EXPECT_EQ_SIZE(expected, actual) \
    do \
    { \
        size_t exp_val_ = (expected); \
        size_t act_val_ = (actual); \
        if (exp_val_ != act_val_) \
        { \
            test_fail_size_msg(__FILE__, __LINE__, test_name_, exp_val_, act_val_); \
        } \
    } while (0)

#define EXPECT_EQ_INT(expected, actual) \
    do \
    { \
        int exp_val_ = (expected); \
        int act_val_ = (actual); \
        if (exp_val_ != act_val_) \
        { \
            test_fail_int_msg(__FILE__, __LINE__, test_name_, exp_val_, act_val_); \
        } \
    } while (0)

#define EXPECT_NEAR(expected, actual, tol) \
    do \
    { \
        float exp_val_ = (expected); \
        float act_val_ = (actual); \
        float tol_val_ = (tol); \
        if (isnan(act_val_) || fabsf(exp_val_ - act_val_) > tol_val_) \
        { \
            test_fail_near_msg(__FILE__, __LINE__, test_name_, exp_val_, act_val_, tol_val_); \
        } \
    } while (0)

#define RUN_TEST(fn) \
    do \
    { \
        g_test_runner.total_cases++; \
        g_test_runner.current_case_failed = false; \
        (fn)(#fn); \
        if (!g_test_runner.current_case_failed) \
        { \
            printf("  [PASS] %s\n", #fn); \
        } \
    } while (0)

static inline int test_summary(const char *suite_name)
{
    size_t passed = g_test_runner.total_cases - g_test_runner.failed_cases;
    printf("[%s] %zu/%zu cases passed\n", suite_name, passed, g_test_runner.total_cases);
    return g_test_runner.failed_cases == 0 ? 0 : 1;
}

#endif // SLLM_TEST_COMMON_H
