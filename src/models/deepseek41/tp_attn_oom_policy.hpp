// src/models/deepseek41/tp_attn_oom_policy.hpp - per-memory-epoch negative cache for TpAttn CUDA graph capture OOMs.
// Hermetic (no CUDA headers) so the epoch invalidation rules are unit-testable on CPU hosts.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::deepseek41 {

/// Remembers graph capture/instantiation OOMs for a memory epoch so persistent misses skip
/// host-side peer sync, eviction, and failed re-capture until VRAM is actually freed.
class TpAttnOomPolicy {
public:
    void reset(int n_layers, int max_rows) {
        n_layers_ = n_layers > 0 ? n_layers : 0;
        max_rows_ = max_rows > 0 ? max_rows : 0;
        epoch_ = 1;
        win_oom_epoch_.assign((size_t) (max_rows_ + 1), 0);
        single_oom_epoch_.assign((size_t) n_layers_ * (size_t) (max_rows_ + 1), 0);
    }

    uint64_t epoch() const { return epoch_; }

    /// Advances the memory epoch after VRAM is genuinely freed (LRU graph eviction or prefill teardown),
    /// allowing previously OOM-blocked shapes to attempt capture once more.
    void bump_epoch() { ++epoch_; }

    bool window_blocked(int R) const {
        return R >= 1 && R <= max_rows_ && win_oom_epoch_[(size_t) R] == epoch_;
    }

    void mark_window_oom(int R) {
        if (R >= 1 && R <= max_rows_) win_oom_epoch_[(size_t) R] = epoch_;
    }

    void clear_window_oom(int R) {
        if (R >= 1 && R <= max_rows_) win_oom_epoch_[(size_t) R] = 0;
    }

    bool single_blocked(int il, int R) const {
        if (il < 0 || il >= n_layers_ || R < 1 || R > max_rows_) return false;
        return single_oom_epoch_[single_idx(il, R)] == epoch_;
    }

    void mark_single_oom(int il, int R) {
        if (il >= 0 && il < n_layers_ && R >= 1 && R <= max_rows_) single_oom_epoch_[single_idx(il, R)] = epoch_;
    }

    void clear_single_oom(int il, int R) {
        if (il >= 0 && il < n_layers_ && R >= 1 && R <= max_rows_) single_oom_epoch_[single_idx(il, R)] = 0;
    }

private:
    size_t single_idx(int il, int R) const { return (size_t) il * (size_t) (max_rows_ + 1) + (size_t) R; }

    int n_layers_ = 0;
    int max_rows_ = 0;
    uint64_t epoch_ = 1;
    std::vector<uint64_t> win_oom_epoch_;
    std::vector<uint64_t> single_oom_epoch_;
};

}  // namespace basalt::models::deepseek41
