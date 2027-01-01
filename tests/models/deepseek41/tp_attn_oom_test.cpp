// Unit tests for TpAttnOomPolicy per-memory-epoch negative caching of graph capture OOMs.

#include "models/deepseek41/tp_attn_oom_policy.hpp"

#include <cstdio>

using basalt::models::deepseek41::TpAttnOomPolicy;

static int g_fail = 0;
#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

int main() {
    TpAttnOomPolicy pol;
    pol.reset(/*n_layers=*/40, /*max_rows=*/16);
    CHECK(pol.epoch() == 1);
    CHECK(!pol.window_blocked(6));
    CHECK(!pol.single_blocked(0, 6));

    pol.mark_window_oom(6);
    CHECK(pol.window_blocked(6));
    CHECK(!pol.window_blocked(4));
    CHECK(!pol.single_blocked(0, 6));

    pol.mark_single_oom(7, 6);
    CHECK(pol.single_blocked(7, 6));
    CHECK(!pol.single_blocked(8, 6));
    CHECK(!pol.single_blocked(7, 4));

    pol.bump_epoch();
    CHECK(pol.epoch() == 2);
    CHECK(!pol.window_blocked(6));
    CHECK(!pol.single_blocked(7, 6));

    pol.mark_window_oom(6);
    CHECK(pol.window_blocked(6));
    pol.clear_window_oom(6);
    CHECK(!pol.window_blocked(6));

    pol.mark_single_oom(3, 2);
    CHECK(pol.single_blocked(3, 2));
    pol.clear_single_oom(3, 2);
    CHECK(!pol.single_blocked(3, 2));

    pol.mark_window_oom(0);
    pol.mark_window_oom(17);
    pol.mark_single_oom(-1, 1);
    pol.mark_single_oom(40, 1);
    CHECK(!pol.window_blocked(0));
    CHECK(!pol.window_blocked(17));
    CHECK(!pol.single_blocked(-1, 1));
    CHECK(!pol.single_blocked(40, 1));

    if (g_fail == 0) std::printf("tp_attn_oom_test: ok\n");
    return g_fail ? 1 : 0;
}
