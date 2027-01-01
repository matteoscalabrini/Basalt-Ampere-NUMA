// Unit tests for fractional per-layer peer slot placement, GPU 0 ext_ headroom, and peer-shadow RAM policy.

#include "basalt/core/peer_slot_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using namespace basalt::core::policy;

static int g_fail = 0;
#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

static void verify_bijection(const PeerSplit& base, const PeerExtraSlots& extra) {
    const size_t n_cards = extra.base_per.size();
    std::vector<std::set<int32_t>> seen(n_cards);
    int64_t total_slots = 0;
    for (int l = 0; l < extra.n_layers; ++l) {
        const int nh = extra.layer_n(l);
        CHECK(nh >= extra.base_total);
        CHECK(nh <= extra.max_layer_total);
        for (int r = 0; r < nh; ++r) {
            const int c = extra.card_of(base, l, r);
            CHECK(c >= 0 && (size_t) c < n_cards);
            const int32_t loc = extra.local_of(base, l, r);
            CHECK(loc >= 0 && loc < extra.card_slots((size_t) c));
            CHECK(seen[(size_t) c].insert(loc).second);
            ++total_slots;
        }
    }
    int64_t sum_card = 0;
    for (size_t c = 0; c < n_cards; ++c) {
        const int64_t cs = extra.card_slots(c);
        CHECK((int64_t) seen[c].size() == cs);
        if (cs > 0) {
            CHECK(*seen[c].begin() == 0);
            CHECK(*seen[c].rbegin() == cs - 1);
        }
        sum_card += cs;
    }
    CHECK(sum_card == total_slots);
    CHECK(total_slots == (int64_t) extra.base_total * extra.n_layers + extra.total_extra);
}

static void test_5x3090_fractional_reclaim() {
    // 40 MoE layers, 18,800,640 B/expert (256 B aligned), 4 peer cards with asymmetric post-reserve leftovers.
    constexpr int L = 40;
    constexpr uint64_t kBlob = 18800640ull;
    const std::vector<uint64_t> units(L, kBlob);
    std::vector<float> weights(L, 1.0f);
    weights[0] = 2.0f;
    weights[1] = 1.8f;
    const std::vector<int> base_per = {28, 28, 28, 30};
    const std::vector<uint64_t> rem = {
        33ull * kBlob + (5ull << 20),
        19ull * kBlob + (2ull << 20),
        33ull * kBlob + (5ull << 20),
        37ull * kBlob + (8ull << 20),
    };
    const PeerSplit split = split_homes(base_per);
    const PeerExtraSlots ex = plan_fractional_peer_slots(L, units, weights, base_per, rem, 384);
    CHECK(ex.active());
    CHECK(ex.total_extra == 33 + 19 + 33 + 37);
    CHECK(ex.card_slots(0) == 28 * L + 33);
    CHECK(ex.card_slots(1) == 28 * L + 19);
    CHECK(ex.card_slots(2) == 28 * L + 33);
    CHECK(ex.card_slots(3) == 30 * L + 37);
    CHECK(ex.layer_n(0) == 114 + 4);
    CHECK(ex.layer_n(1) == 114 + 4);
    CHECK(ex.max_layer_total == 118);
    CHECK(ex.card_layer_n(0, 0) == 29);
    CHECK(ex.card_layer_n(3, 0) == 31);
    verify_bijection(split, ex);
}

static void test_fractional_caps_and_noop() {
    constexpr uint64_t kBlob = 10ull << 20;
    const std::vector<uint64_t> units(4, kBlob);
    const std::vector<int> base_per = {10, 10};
    const PeerSplit split = split_homes(base_per);

    const PeerExtraSlots none = plan_fractional_peer_slots(4, units, {}, base_per, {kBlob - 1, 0}, 32);
    CHECK(!none.active());

    const PeerExtraSlots capped =
        plan_fractional_peer_slots(4, units, {}, base_per, {3 * kBlob, 3 * kBlob}, 21);
    CHECK(capped.active());
    CHECK(capped.total_extra == 4);
    for (int l = 0; l < 4; ++l) CHECK(capped.layer_n(l) == 21);
    verify_bijection(split, capped);
}

static void test_peer_ext_keep_bytes() {
    constexpr uint64_t MiB = 1ull << 20;
    // Large module footprint with zero floor: 1024 MiB pre-start, 512 MiB post-start.
    CHECK(peer_ext_keep_bytes(896 * MiB, 0, false) == 1024 * MiB);
    CHECK(peer_ext_keep_bytes(896 * MiB, 0, true) == 512 * MiB);
    // 512 MiB default floor with 256 MiB modules: 512 MiB (no 256+512 double-count).
    CHECK(peer_ext_keep_bytes(256 * MiB, 512 * MiB, false) == 512 * MiB);
    CHECK(peer_ext_keep_bytes(256 * MiB, 512 * MiB, true) == 512 * MiB);
    // Explicit larger user floor (--vram-reserve-mib 2048) wins over keep_room.
    CHECK(peer_ext_keep_bytes(896 * MiB, 2048 * MiB, false) == 2048 * MiB);
    CHECK(peer_ext_keep_bytes(896 * MiB, 2048 * MiB, true) == 2048 * MiB);
    // Explicit env override (>= 128 MiB) applies unless floor is larger.
    CHECK(peer_ext_keep_bytes(896 * MiB, 0, false, 384) == 384 * MiB);
    CHECK(peer_ext_keep_bytes(896 * MiB, 512 * MiB, false, 384) == 512 * MiB);
}

static void test_want_peer_shadow_ram() {
    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t one_each = 752025600ull;
    const PeerShadowDecision auto_on =
        want_peer_shadow_ram(true, 114, 0, 270, false, false, false, false, true, 980 * GiB, 6 * GiB, one_each, nullptr);
    CHECK(auto_on.enable && !auto_on.forced);

    const PeerShadowDecision off =
        want_peer_shadow_ram(true, 114, 0, 270, false, false, false, false, true, 980 * GiB, 6 * GiB, one_each, "0");
    CHECK(!off.enable && !off.forced);

    const PeerShadowDecision low =
        want_peer_shadow_ram(true, 114, 0, 270, false, false, false, false, true, 256 * GiB, 6 * GiB, one_each, nullptr);
    CHECK(!low.enable);
    const PeerShadowDecision forced =
        want_peer_shadow_ram(true, 114, 0, 270, false, false, false, false, true, 256 * GiB, 6 * GiB, one_each, "1");
    CHECK(forced.enable && forced.forced);

    CHECK(!want_peer_shadow_ram(true, 114, 10, 260, false, false, false, false, true, 980 * GiB, 6 * GiB, one_each, "1").enable);
    CHECK(!want_peer_shadow_ram(true, 114, 0, 270, true, false, false, false, true, 980 * GiB, 6 * GiB, one_each, "1").enable);
    CHECK(!want_peer_shadow_ram(true, 114, 0, 270, false, false, true, false, true, 980 * GiB, 6 * GiB, one_each, "1").enable);
    CHECK(!want_peer_shadow_ram(true, 114, 0, 270, false, false, false, true, true, 980 * GiB, 6 * GiB, one_each, nullptr).enable);
}

int main() {
    test_5x3090_fractional_reclaim();
    test_fractional_caps_and_noop();
    test_peer_ext_keep_bytes();
    test_want_peer_shadow_ram();
    if (g_fail == 0) std::printf("peer_slot_plan_test: ok\n");
    return g_fail ? 1 : 0;
}
