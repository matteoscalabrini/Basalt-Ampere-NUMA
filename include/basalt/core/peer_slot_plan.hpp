// include/basalt/core/peer_slot_plan.hpp - pure host-side planners for fractional per-layer peer slots,
// peer-shadow RAM activation, and peer-partial GPU 0 extension headroom (CUDA-free, unit-testable).
#pragma once

#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core::policy {

/// Per-layer fractional extra peer slots layered on top of a uniform `PeerSplit`: each peer card `c` may contribute
/// at most one extra slot in a given layer `l`, placed into the hottest layers by `layer_weights` using highest-averages
/// allocation. Card `c`'s local slot index in layer `l` is `card_layer_lo[c][l] + (rank < base_total ? base_at : base_per[c])`.
struct PeerExtraSlots {
    int n_layers = 0;                                  ///< peer-covered layers (`peer_n`)
    int base_total = 0;                                ///< uniform base peer slots per layer (`split.total()`)
    std::vector<int> base_per;                         ///< [card] uniform base slots per layer on each card
    std::vector<int> extra_lo;                         ///< [peer_n + 1] prefix sum into `extra_card`
    std::vector<uint8_t> extra_card;                   ///< extra slot owner card for each layer's extra slots
    std::vector<std::vector<int32_t>> card_layer_lo;   ///< [card][peer_n + 1] prefix sum of card c's local slots
    std::vector<int> layer_total;                      ///< [peer_n] base_total + extra_in_layer(l)
    int max_layer_total = 0;
    int total_extra = 0;

    bool active() const { return total_extra > 0; }

    int layer_n(int l) const {
        if (l < 0 || l >= n_layers) return 0;
        return layer_total[(size_t) l];
    }

    int card_of(const PeerSplit& base, int l, int rank) const {
        if (rank < base_total) return (int) base.card[(size_t) rank];
        return (int) extra_card[(size_t) (extra_lo[(size_t) l] + (rank - base_total))];
    }

    int32_t local_of(const PeerSplit& base, int l, int rank) const {
        const int c = card_of(base, l, rank);
        const int in_layer = rank < base_total ? base.at[(size_t) rank] : base_per[(size_t) c];
        return card_layer_lo[(size_t) c][(size_t) l] + in_layer;
    }

    int card_layer_n(size_t c, int l) const {
        if (c >= card_layer_lo.size() || l < 0 || (size_t) (l + 1) >= card_layer_lo[c].size()) return 0;
        return card_layer_lo[c][(size_t) l + 1] - card_layer_lo[c][(size_t) l];
    }

    int64_t card_slots(size_t c) const {
        return c < card_layer_lo.size() && !card_layer_lo[c].empty() ? card_layer_lo[c].back() : 0;
    }
};

/// Distributes leftover post-reserve peer VRAM (`card_rem[c]`, bytes remaining after `base_per[c]` full layers) into
/// per-layer fractional extra slots across `0 .. peer_n - 1`, giving each card at most one extra slot per layer and
/// never exceeding `max_per_layer` total peer slots in any layer.
inline PeerExtraSlots plan_fractional_peer_slots(int peer_n, const std::vector<uint64_t>& layer_unit,
                                                 const std::vector<float>& layer_weights,
                                                 const std::vector<int>& base_per,
                                                 const std::vector<uint64_t>& card_rem, int max_per_layer) {
    PeerExtraSlots out;
    const size_t n_cards = base_per.size();
    if (peer_n <= 0 || n_cards == 0 || layer_unit.size() < (size_t) peer_n || card_rem.size() < n_cards) return out;

    int base_tot = 0;
    for (int p : base_per) base_tot += p;
    if (base_tot <= 0 || base_tot >= max_per_layer) return out;

    out.n_layers = peer_n;
    out.base_total = base_tot;
    out.base_per = base_per;
    out.layer_total.assign((size_t) peer_n, base_tot);

    const bool has_w = layer_weights.size() >= (size_t) peer_n;
    std::vector<uint64_t> rem(card_rem.begin(), card_rem.begin() + (std::ptrdiff_t) n_cards);
    std::vector<std::vector<uint8_t>> card_has(n_cards, std::vector<uint8_t>((size_t) peer_n, 0));
    std::vector<std::vector<uint8_t>> layer_cards((size_t) peer_n);

    // Greedily assign one extra slot at a time to the highest-priority layer (w[l] / (layer_total[l] + 1)),
    // picking the eligible card with the largest remaining byte headroom so tight and roomy cards balance cleanly.
    for (;;) {
        int best_l = -1;
        size_t best_c = n_cards;
        double best_score = -1.0;
        uint64_t best_rem = 0;
        for (int l = 0; l < peer_n; ++l) {
            if (out.layer_total[(size_t) l] >= max_per_layer) continue;
            const uint64_t u = layer_unit[(size_t) l];
            if (u == 0) continue;
            size_t pick_c = n_cards;
            uint64_t pick_rem = 0;
            for (size_t c = 0; c < n_cards; ++c) {
                if (card_has[c][(size_t) l] || rem[c] < u) continue;
                if (pick_c == n_cards || rem[c] > pick_rem) {
                    pick_c = c;
                    pick_rem = rem[c];
                }
            }
            if (pick_c == n_cards) continue;
            const double w = has_w && layer_weights[(size_t) l] > 0.0f ? (double) layer_weights[(size_t) l] : 1.0;
            const double score = w / (double) (out.layer_total[(size_t) l] + 1);
            if (best_l < 0 || score > best_score + 1e-12 ||
                (std::abs(score - best_score) <= 1e-12 && (pick_rem > best_rem || (pick_rem == best_rem && l < best_l)))) {
                best_l = l;
                best_c = pick_c;
                best_score = score;
                best_rem = pick_rem;
            }
        }
        if (best_l < 0) break;
        card_has[best_c][(size_t) best_l] = 1;
        rem[best_c] -= layer_unit[(size_t) best_l];
        out.layer_total[(size_t) best_l] += 1;
        layer_cards[(size_t) best_l].push_back((uint8_t) best_c);
        out.total_extra += 1;
    }

    if (out.total_extra == 0) {
        out = {};
        return out;
    }

    out.extra_lo.assign((size_t) peer_n + 1, 0);
    out.max_layer_total = base_tot;
    for (int l = 0; l < peer_n; ++l) {
        out.extra_lo[(size_t) l + 1] = out.extra_lo[(size_t) l] + (int) layer_cards[(size_t) l].size();
        for (uint8_t c : layer_cards[(size_t) l]) out.extra_card.push_back(c);
        out.max_layer_total = std::max(out.max_layer_total, out.layer_total[(size_t) l]);
    }
    out.card_layer_lo.assign(n_cards, std::vector<int32_t>((size_t) peer_n + 1, 0));
    for (size_t c = 0; c < n_cards; ++c) {
        for (int l = 0; l < peer_n; ++l) {
            out.card_layer_lo[c][(size_t) l + 1] =
                out.card_layer_lo[c][(size_t) l] + base_per[c] + (int32_t) card_has[c][(size_t) l];
        }
    }
    return out;
}

/// Unified post-base headroom kept free on GPU 0 when growing fractional `ext_` slots in copies-only multi-GPU peer mode.
/// Avoids double-counting `free_floor` (when a model sets a non-zero default VRAM reserve floor that already covers
/// modules and graphs) on top of `keep_room`, while preserving full module headroom and any larger user floor.
inline uint64_t peer_ext_keep_bytes(uint64_t modules, uint64_t free_floor, bool post_start, int64_t env_keep_mib = -1) {
    uint64_t keep_room = 0;
    if (env_keep_mib >= 128) {
        keep_room = (uint64_t) env_keep_mib << 20;
    } else {
        const uint64_t want = post_start ? (512ull << 20)
                                         : (modules >= (768ull << 20) ? (1024ull << 20) : (768ull << 20));
        keep_room = modules >= (768ull << 20) ? want : std::min<uint64_t>(modules, want);
    }
    return std::max(keep_room, free_floor);
}

struct PeerShadowDecision {
    bool enable = false;
    bool forced = false;
};

/// Single unified decision for peer-shadow RAM (permanent pinned + optional NUMA RAM mirror of peer-resident experts).
inline PeerShadowDecision want_peer_shadow_ram(bool has_peers, int peer_homes, int file_homes, int ram_homes,
                                               bool any_per_expert, bool peer_compact, bool unified, bool ram_given,
                                               bool numa_on, uint64_t avail, uint64_t tier_reserve,
                                               uint64_t one_each_ram, const char* env_val) {
    if (!has_peers || peer_homes <= 0 || file_homes != 0 || ram_homes <= 0 || any_per_expert || peer_compact || unified)
        return {};
    const bool force_off = env_val && env_val[0] == '0';
    const bool force_on = env_val && env_val[0] == '1';
    if (force_off) return {};
    if (force_on) return {true, true};
    if (ram_given) return {};
    const uint64_t extra_pin = (uint64_t) peer_homes * one_each_ram;
    const uint64_t base_ram = (uint64_t) (ram_homes + 1) * one_each_ram;
    const uint64_t base_numa = numa_on ? (uint64_t) ram_homes * one_each_ram : 0ull;
    const uint64_t extra_total = extra_pin * (numa_on ? 2ull : 1ull);
    constexpr uint64_t kShadowHeadroom = 64ull << 30;
    const uint64_t need_auto = tier_reserve + base_ram + base_numa + extra_total + kShadowHeadroom;
    return {avail > need_auto, false};
}

}  // namespace basalt::core::policy
