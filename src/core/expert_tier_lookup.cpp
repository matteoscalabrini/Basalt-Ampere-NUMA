// src/core/expert_tier_lookup.cpp - the routed-expert tiers' work of a token: the landing of the copies in flight, the
// lookup of a layer's picks, the CPU rows, and the claims, fetches and promotions of copies.
#include "basalt/core/expert_tier.hpp"
#include "basalt/platform/numa.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

const uint8_t* ExpertTier::blob_of(int layer, int e) const {
    const int32_t r = ram_idx_[(size_t) layer * n_expert_ + e];
    if (r >= 0) return ram_ptr(layer, e);
    return file_.data() + blob_off_at(layer, e);
}

const uint8_t* ExpertTier::slot_ptr(int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot < nb) return cache_.device_slot(phys_.empty() ? slot : phys_[(size_t) slot]);
    return ext_.device_slot((int32_t) (slot - nb));
}

void ExpertTier::apply(const Pending& p) {
    const size_t in = (size_t) p.layer * n_expert_ + p.expert;
    res_[in] = p.slot;
    busy_[(size_t) p.slot] = 0;
    free_events_.push_back(p.event);
    if (p.out >= 0) {   // the home that left has its RAM place, and the one that came gives its own up
        ram_idx_[(size_t) p.layer * n_expert_ + p.out] = p.place;
        spare_[(size_t) p.layer] = ram_idx_[in];
        ram_idx_[in] = -1;
        mark_numa_dirty(p.layer, p.place);
    }
}

void ExpertTier::apply(const PeerMove& m) {
    const size_t base = (size_t) m.layer * n_expert_;
    core::PeerExperts* p = peers_[(size_t) m.card].get();   // m.slot is that card's local slot
    p->admit(m.layer, m.out, -1);
    p->admit(m.layer, m.in, m.slot);
    if (!peer_shadow_ram_) {
        ram_idx_[base + m.out] = m.place;
        spare_[(size_t) m.layer] = ram_idx_[base + m.in];
        ram_idx_[base + m.in] = -1;
        mark_numa_dirty(m.layer, m.place);
    }
    // A rebalanced expert moving from a main-card copy into the peer clears its main copy once resident on the peer.
    const int32_t ms = res_[base + m.in];
    if (ms >= 0) {
        res_[base + m.in] = -1;
        if (!busy_[(size_t) ms] && owner_[(size_t) ms] == m.in) owner_[(size_t) ms] = -1;
    }
}

// A layer's copies were claimed after its last lookup and before anything else reads its places: they land together,
// in the order they were claimed, before its next lookup.
void ExpertTier::land(int layer) {
    finish_bulk();
    if (tier_failed_) return;
    issue(layer, 0);
    if (tier_failed_) return;
    // Wait for every affected copy before publishing any ownership: after a failed wait, land_all() drains without applying.
    for (const Pending& p : pending_) {
        if (p.layer != layer) continue;
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier land layer %d sync: %s", layer, cudaGetErrorString(ce));
            (void) cudaGetLastError();
            tier_failed_ = true;
            return;
        }
    }
    for (const PeerMove& m : peer_moves_) {
        std::string err;
        if (m.layer != layer || peers_[(size_t) m.card]->read_until(m.in_mark, err)) continue;
        basalt::log::error(s_.area.c_str(), "tier land layer %d second card %d: %s", layer, m.card, err.c_str());
        tier_failed_ = true;
        return;
    }
    size_t keep = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        const Pending p = pending_[i];
        if (p.layer != layer) {
            pending_[keep++] = p;
            continue;
        }
        apply(p);
    }
    pending_.resize(keep);
    if (peer_moves_.empty()) return;
    keep = 0;
    for (size_t i = 0; i < peer_moves_.size(); ++i) {
        const PeerMove m = peer_moves_[i];
        if (m.layer != layer) {
            peer_moves_[keep++] = m;
            continue;
        }
        apply(m);
    }
    peer_moves_.resize(keep);
}

void ExpertTier::land_all() {
    finish_bulk();
    if (!tier_failed_) issue(-1, kAllPieces);
    bool ok = !tier_failed_;
    for (const Pending& p : pending_) {
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier land_all layer %d sync: %s", p.layer, cudaGetErrorString(ce));
            (void) cudaGetLastError();
            ok = false;
            tier_failed_ = true;
        }
    }
    if (!peer_moves_.empty()) {
        std::string err;
        for (const auto& p : peers_) {
            if (!p->read_wait(err)) {
                basalt::log::error(s_.area.c_str(), "tier land_all second card: %s", err.c_str());
                ok = false;
                tier_failed_ = true;
            }
        }
    }
    if (ok) {
        for (const Pending& p : pending_) apply(p);
        for (const PeerMove& m : peer_moves_) apply(m);
    } else {
        // Release claimed resources without publishing any unverified or failed transfer.
        for (const Pending& p : pending_) {
            if (p.slot >= 0 && (size_t) p.slot < busy_.size()) busy_[(size_t) p.slot] = 0;
            if (p.out >= 0 && p.place >= 0 && p.layer >= 0 && (size_t) p.layer < spare_.size() &&
                spare_[(size_t) p.layer] < 0)
                spare_[(size_t) p.layer] = p.place;
            free_events_.push_back(p.event);
        }
        for (const Queued& q : queue_) {
            if (q.p.slot >= 0 && (size_t) q.p.slot < busy_.size()) busy_[(size_t) q.p.slot] = 0;
            if (q.p.out >= 0 && q.p.place >= 0 && q.p.layer >= 0 && (size_t) q.p.layer < spare_.size() &&
                spare_[(size_t) q.p.layer] < 0)
                spare_[(size_t) q.p.layer] = q.p.place;
            free_events_.push_back(q.p.event);
        }
        queue_.clear();
    }
    pending_.clear();
    peer_moves_.clear();
    claims_ = 0;
}

void ExpertTier::settle() {
    // Only a peer signaling completion on the primary card can defer its finish.
    // A host worker owns the other shares and must collect their rows itself.
    for (const auto& p : peers_) {
        if (p && p->p2p_signal()) {
            std::string pe;
            (void) p->finish(nullptr, pe);
        }
    }
    std::string err;
    if (!await_reads(err)) basalt::log::error(s_.area.c_str(), "%s", err.c_str());
    land_all();
    for (const auto& [name, st] : std::array<std::pair<const char*, cudaStream_t>, 3>{
             {{"copy", copy_stream_}, {"out", out_stream_}, {"fetch", fetch_stream_}}}) {
        if (const cudaError_t ce = cudaStreamSynchronize(st); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier settle %s sync: %s", name, cudaGetErrorString(ce));
    }
}

void ExpertTier::begin_token(int n_tokens) {
    if (!uses_.empty() && core::policy::use_half_life(token_, (uint64_t) n_tokens))
        for (uint16_t& u : uses_) u >>= 1;
    if (!looks_.empty() && core::policy::crosses(token_, (uint64_t) n_tokens, (uint64_t) s_.victim_half_life))
        for (uint16_t& u : looks_) u >>= 1;
    token_ += (uint64_t) n_tokens;
    claims_ = 0;
    claim_cap_ = s_.claims_per_row > 0 ? s_.claims_per_row * std::max(n_tokens, 1) : (int) kMaxPending;
    window_tokens_.store(std::max(n_tokens, 1), std::memory_order_relaxed);
}

void ExpertTier::forget_use() {
    std::fill(looks_.begin(), looks_.end(), (uint16_t) 0);
    std::fill(ema_main_.begin(), ema_main_.end(), 0.0f);
    std::fill(ema_peer_.begin(), ema_peer_.end(), 0.0f);
    std::fill(ema_obs_.begin(), ema_obs_.end(), 0u);
}

bool ExpertTier::lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err) {
    land(layer);
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    const uint64_t now = ++tick_;
    lk.k = k;
    if (reads_.is_open() && !read_misses(layer, ids, k, lk.reading, err)) return false;
    int n_main_hits = 0, n_peer_hits = 0;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        lk.experts[i] = e;
        lk.again[i] = false;
        lk.fetched[i] = false;
        lk.dropped[i] = e == -1 && route_tail_skip_ > 0;
        if (lk.dropped[i]) {
            lk.dev[i] = lk.peer[i] = lk.host[i] = nullptr;
            continue;
        }
        if (e < 0 || e >= n_expert_) {
            err = s_.name + ": router returned a bad expert id";
            return false;
        }
        const size_t idx = (size_t) layer * n_expert_ + e;
        stamp_[idx] = now;
        map_.note(layer, e);
        if (!profile_looks_.empty()) ++profile_looks_[idx];
        if (!looks_.empty()) core::policy::count_look(looks_[idx]);
        const int32_t s = res_[idx];
        lk.peer[i] = nullptr;
        if (s >= 0) {
            lk.dev[i] = slot_ptr(s);
            lk.host[i] = nullptr;
            ++hits_;
            ++n_main_hits;
        } else if (!peers_.empty() && (lk.peer[i] = peer_blob(layer, e))) {
            lk.dev[i] = nullptr;
            lk.host[i] = nullptr;
            ++peer_hits_;
            ++n_peer_hits;
        } else {
            lk.dev[i] = nullptr;
            lk.host[i] = blob_of(layer, e);
            lk.again[i] = s_.admit_uses > 0 ? core::policy::count_use(uses_[idx], s_.admit_uses)
                                            : core::policy::repeat_miss(last_miss_[idx], token_, core::policy::kPromoteWindow);
            ++(core::policy::file_lookup(pinned(layer, e), lk.reading[i]) ? file_hits_ : ram_hits_);
            last_miss_[idx] = token_ + 1;
            ++cpu_;
        }
    }
    if (!ema_main_.empty()) {
        const uint32_t obs = ++ema_obs_[(size_t) layer];
        const float alpha = 1.0f / (float) std::min<uint32_t>(obs, 16u);
        ema_main_[(size_t) layer] += alpha * ((float) n_main_hits - ema_main_[(size_t) layer]);
        ema_peer_[(size_t) layer] += alpha * ((float) n_peer_hits - ema_peer_[(size_t) layer]);
        rebalance_peer(layer, ids, k);
    }
    return true;
}

void ExpertTier::stamps_of(int layer, const int32_t* experts, int n, uint64_t* out) const {
    for (int i = 0; i < n; ++i) out[i] = stamp_[(size_t) layer * n_expert_ + (size_t) experts[i]];
}

void ExpertTier::stamp_rows(int layer, const int32_t* ids, int rows, int k, const uint8_t* keep, const int32_t* seen, int n_seen,
                            const uint64_t* before) {
    const size_t base = (size_t) layer * n_expert_;
    for (int i = 0; i < n_seen; ++i) stamp_[base + (size_t) seen[i]] = before[i];
    uint64_t at = tick_;
    for (int r = 0; r < rows; ++r) {
        if (!keep[r]) continue;
        ++at;
        for (int j = 0; j < k; ++j)
            if (const int e = ids[r * k + j]; e >= 0 && e < n_expert_) stamp_[base + (size_t) e] = at;
    }
    tick_ = at;   // a stamp is never ahead of the tick
}

std::vector<ExpertTier::CardSlots> ExpertTier::slots_by_card() const {
    int dev = device_;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<CardSlots> out{{dev, slots(), (uint64_t) (cache_.mapped_bytes() + ext_.mapped_bytes())}};
    for (const auto& p : peers_)
        if (p) out.push_back({p->device(), p->cache().slots(), (uint64_t) p->cache().mapped_bytes()});
    return out;
}

uint64_t ExpertTier::ram_bytes() const {
    if (ram_.empty() || cover_ <= 0) return 0;
    uint64_t n = 0;
    for (int l = 0; l < n_layers_; ++l)
        n += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                 ? ram_compact_span_[(size_t) l]
                 : (uint64_t) (cover_ + (peer_shadow_ram_ && homes_.main == 0 ? 0 : 1)) * s_.layers[(size_t) l].blob_bytes;
    return n;
}

int64_t ExpertTier::gpu_slots() const {
    int64_t n = slots();
    for (const auto& p : peers_)
        if (p) n += p->cache().slots();
    return n;
}

void ExpertTier::expert_pairs(std::vector<uint8_t>& pair_home, std::vector<uint32_t>& lookups) {
    if (!map_.is_open()) map_.open(n_layers_, n_expert_);
    pair_home.clear();
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) {
            const Source s = locate(l, e);
            pair_home.push_back((uint8_t) (s.dev ? ExpertHome::Vram : s.peer ? ExpertHome::Peer : s.pinned ? ExpertHome::Ram : ExpertHome::File));
        }
    map_.take(lookups);
}

ExpertTier::Source ExpertTier::locate(int layer, int e) const {
    Source r;
    if (tier_failed_) {
        if (pinned(layer, e)) r.pinned = blob_of(layer, e);
        return r;
    }
    const int32_t s = res_[(size_t) layer * n_expert_ + e];
    if (s >= 0) {
        r.dev = slot_ptr(s);
        return r;
    }
    if (!peers_.empty()) r.peer = peer_blob(layer, e);
    if (!r.peer && pinned(layer, e)) r.pinned = blob_of(layer, e);
    return r;
}

int ExpertTier::home_card(int layer, int e) const {
    if (peers_.empty() || layer < 0 || layer >= (int) layer_card_.size() || layer_card_[(size_t) layer] < 0) return -1;
    if (!split_.on()) {
        const int c = layer_card_[(size_t) layer];
        return peers_[(size_t) c]->has(layer, e) ? c : -1;
    }
    for (size_t c = 0; c < peers_.size(); ++c)
        if (peers_[c]->has(layer, e)) return (int) c;
    return -1;
}

const uint8_t* ExpertTier::peer_blob(int layer, int e) const {
    const int c = home_card(layer, e);
    return c < 0 ? nullptr : peers_[(size_t) c]->slot_ptr(layer, e);
}

const uint8_t* ExpertTier::host_blob(int layer, int e) const {
    if (pinned(layer, e) || homes_.file > 0) return blob_of(layer, e);
    return nullptr;
}

const uint8_t* ExpertTier::pinned_blob(int layer, int e) const {
    return pinned(layer, e) ? blob_of(layer, e) : nullptr;
}

bool ExpertTier::all_on_main() const {
    if (tier_failed_ || n_layers_ <= 0 || n_expert_ <= 0 || !pending_.empty() || !queue_.empty() || !bulk_pending_.empty() ||
        ext_zero_pending_)
        return false;
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    if (slots() < (int64_t) total || res_.size() < total) return false;
    for (size_t i = 0; i < total; ++i)
        if (res_[i] < 0) return false;
    return true;
}

void ExpertTier::start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading, bool act_q8_1) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, nullptr, nullptr, nullptr, rows, reading);
        return;
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
        cpu_jobs_[n].blob = lk.host[i];
        if (numa_G_ > 0) {
            const int32_t slot = ram_idx_[(size_t) layer * (size_t) n_expert_ + (size_t) lk.experts[i]];
            if (slot >= 0 && slot < numa_slots_) {
                const size_t off = ((size_t) layer * (size_t) numa_slots_ + (size_t) slot) * numa_shard_stride_;
                for (int g = 0; g < numa_G_; ++g) cpu_jobs_[n].numa_blobs[g] = numa_arenas_[g] + off;
                cpu_jobs_[n].numa_dirty = numa_dirty_ptr(layer, slot);
            }
        }
        cpu_jobs_[n].nt = 1;
        cpu_jobs_[n].act_q8_1 = act_q8_1;
        cpu_jobs_[n].nact[0] = act_q8_1 ? static_cast<const void*>(x) : static_cast<const void*>(act_);
        cpu_jobs_[n].out[0] = rows + (size_t) i * (size_t) s_.n_embd;
        ++n;
    }
    if (!n) {
        cpu_batch_active_ = false;
        return;
    }
    if (!act_q8_1) kernels::cpu::native_quant_act(f, x, act_);
    cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
}

void ExpertTier::start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading) {
    int start[kMaxK + 1], tok[kMaxK * kMaxWindow], row[kMaxK * kMaxWindow];
    int e = 0;
    for (int i = 0; i < lk.k; ++i) {
        start[i] = e;
        for (int j = 0; j < use[i].nt; ++j, ++e) {
            tok[e] = use[i].tok[j];
            row[e] = use[i].row[j];
        }
    }
    start[lk.k] = e;
    start_cpu_rows(layer, x, lk, start, tok, row, rows, reading);
}

void ExpertTier::start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                float* rows, bool reading, bool act_q8_1) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, start, tok, row, rows, reading);
        return;
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    const size_t n_embd = (size_t) s_.n_embd;
    const size_t q81_row_bytes = (n_embd / 32u) * 36u;
    const auto* x_q81 = reinterpret_cast<const uint8_t*>(x);
    const int job_max_t = (numa_G_ > 0 && pool_) ? pool_->numa_job_max_t(f, numa_sparse_down_) : kernels::cpu::MAXT;
    bool quantized[kMaxRows] = {};
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        for (int j = start[i]; j < start[i + 1]; ++j) {
            if ((j - start[i]) % job_max_t == 0) {   // pack up to kJobMaxT rows in NUMA mode to avoid 2-4x DRAM re-reads
                if (n == kMaxJobs) break;
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                cpu_jobs_[n].act_q8_1 = act_q8_1;
                if (numa_G_ > 0) {
                    const int32_t slot = ram_idx_[(size_t) layer * (size_t) n_expert_ + (size_t) lk.experts[i]];
                    if (slot >= 0 && slot < numa_slots_) fill_numa_job_slot(layer, slot, cpu_jobs_[n], j == start[i]);
                }
                ++n;
            }
            kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
            const int t = tok[j];
            if (act_q8_1) {
                jb.nact[jb.nt] = x_q81 + (size_t) t * q81_row_bytes;
            } else {
                if (!quantized[t]) {
                    kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                    quantized[t] = true;
                }
                jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
            }
            jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
            ++jb.nt;
        }
    }
    cpu_batch_active_ = n > 0 && pool_->start_split_multi_native(f, cpu_jobs_, n);
}

// v8: a layer whose experts have types of their own.  Experts that share the same activation format and kernel family
// (e.g. all PAIR1 bitrates on an STQ layer) run together in ONE asynchronous pool batch via per-job `ExpertJobMulti::fmt`,
// eliminating synchronous host waits between bitrates so CPU work fully overlaps GPU execution.
void ExpertTier::cpu_start_grouped(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                   float* rows, bool reading) {
    const size_t n_embd = (size_t) s_.n_embd;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    bool done[kMaxK] = {};
    cpu_batch_active_ = false;
    auto is_exl3_fam = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
    for (int i0 = 0; i0 < lk.k; ++i0) {
        if (done[i0] || lk.dev[i0] || lk.peer[i0] || lk.dropped[i0] || lk.reading[i0] != reading) continue;
        // Only if a layer genuinely mixes incompatible activation formats (e.g. GGUF + STQ) do we finish the previous batch.
        if (cpu_batch_active_) {
            cpu_batch_active_ = false;
            pool_->finish_split_multi_native();
        }
        const kernels::cpu::NativeFmt& f = fmt_at_[base + (size_t) lk.experts[i0]];
        const bool fam0 = is_exl3_fam(f.gu_type);
        bool quantized[kMaxRows] = {};
        int n = 0;
        for (int i = i0; i < lk.k; ++i) {
            if (done[i] || lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
            const kernels::cpu::NativeFmt& fi = fmt_at_[base + (size_t) lk.experts[i]];
            if (fi.gu_act != f.gu_act || is_exl3_fam(fi.gu_type) != fam0) continue;
            done[i] = true;
            if (start == nullptr) {
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                cpu_jobs_[n].fmt = &fi;
                cpu_jobs_[n].nt = 1;
                cpu_jobs_[n].nact[0] = act_;
                cpu_jobs_[n].out[0] = rows + (size_t) i * n_embd;
                ++n;
                continue;
            }
            for (int j = start[i]; j < start[i + 1]; ++j) {
                if ((j - start[i]) % kernels::cpu::MAXT == 0) {
                    if (n == kMaxJobs) break;
                    cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                    cpu_jobs_[n].blob = lk.host[i];
                    cpu_jobs_[n].fmt = &fi;
                    ++n;
                }
                kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
                const int t = tok[j];
                if (!quantized[t]) {
                    kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                    quantized[t] = true;
                }
                jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
                jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
                ++jb.nt;
            }
        }
        if (start == nullptr && n > 0) kernels::cpu::native_quant_act(f, x, act_);
        if (n > 0) cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
    }
}

void ExpertTier::finish_cpu() {
    const bool had_cpu = cpu_batch_active_;
    if (cpu_batch_active_) {
        cpu_batch_active_ = false;
        pool_->finish_split_multi_native();
    }
    if (!fetch_active_.exchange(false, std::memory_order_acquire) || !had_cpu) return;
    const cudaError_t q = fetch_main_ ? cudaEventQuery(fetch_ev_) : cudaSuccess;   // never a sync: the bus may still be copying
    const bool peer_busy = fetch_peer_ && fetch_peer_->fetch_busy();
    if (q == cudaSuccess || q == cudaErrorNotReady) {
        // the CPU share just joined: either PCIe link still busy says the bus share was too big, both idle says it was small.
        // Only a layer that ran a CPU batch beside the bus measures anything: with every miss on the bus the query says
        // busy no matter how the split performs.
        const bool bus_busy = (q == cudaErrorNotReady) || peer_busy;
        const int reg = core::policy::bus_regime(window_tokens_.load(std::memory_order_relaxed));
        const float cur = bus_share_[reg].load(std::memory_order_relaxed);
        const uint32_t obs = bus_obs_[reg].fetch_add(1, std::memory_order_relaxed);
        bus_share_[reg].store(core::policy::update_bus_share(cur, bus_busy, obs), std::memory_order_relaxed);
    }
}

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes) const {
    int32_t slot = -1;
    best = ~0ull;
    uint16_t best_looks = 0;
    uint64_t best_cap = ~0ull;
    bool best_empty = false;
    const size_t base = (size_t) layer * n_expert_;
    auto scan = [&](int64_t lo, int64_t n) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const uint64_t cap = slot_cap(layer, (int32_t) s);
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = owner_[(size_t) s];
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp_[base + o];
            if (!looks_.empty()) {   // by use: an empty slot first (tightest fit), and an expert this very lookup uses stays
                if (!empty && st == tick_) continue;
                const uint16_t lk = empty ? 0 : looks_[base + o];
                bool take = false;
                if (slot < 0) take = true;
                else if (empty != best_empty) take = empty;
                else if (empty) take = cap < best_cap;
                else if (lk != best_looks) take = lk < best_looks;
                else if (lk == 0 && cap != best_cap) take = cap < best_cap;
                else if (st != best) take = st < best;
                else take = cap < best_cap;
                if (take) {
                    best = st;
                    best_looks = lk;
                    best_cap = cap;
                    best_empty = empty;
                    slot = (int32_t) s;
                }
                continue;
            }
            bool take = false;
            if (slot < 0) take = true;
            else if (empty != best_empty) take = empty;
            else if (empty) take = cap < best_cap;
            else if (st != best) take = st < best;
            else take = cap < best_cap;
            if (take) {
                best = st;
                best_cap = cap;
                best_empty = empty;
                slot = (int32_t) s;
            }
        }
    };
    if (homes_.main == 0 || (homes_too && spare_[(size_t) layer] >= 0))
        scan(base_lo_[(size_t) layer], live_n(layer));
    if (ext_n(layer) > 0) scan(base_slots() + ext_off(layer), ext_n(layer));
    if (slot < 0 && !looks_.empty()) best = tick_;
    return slot;
}

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole, bool later) {
    if (tier_failed_) return -1;
    if (claims_ >= claim_cap_ || free_events_.empty()) {
        ++dropped_;
        return -1;
    }
    uint64_t best = ~0ull;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const int32_t slot = oldest_slot(layer, homes_too, best, bytes);
    if (slot < 0 || best == tick_) return -1;   // every fitting slot is in use by this very lookup
    const bool home = homes_.main > 0 && slot < base_slots();
    if (home && spare_[(size_t) layer] < 0) return -1;   // compact RAM has no swap spare; homes stay pinned
    const int32_t o = owner_[(size_t) slot];
    if (o >= 0) res_[(size_t) layer * n_expert_ + o] = -1;
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = tick_;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    const uint64_t home_bytes = o >= 0 ? blob_bytes_at(layer, o) : slot_stride;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    int32_t place = -1;
    cudaError_t ce = cudaSuccess;
    const auto pieces = [&](uint8_t* to, const uint8_t* from, uint64_t len, cudaMemcpyKind kind) {
        const uint64_t piece = whole ? len : core::policy::kPieceBytes;
        for (uint64_t off = 0; off < len && ce == cudaSuccess; off += piece)
            ce = cudaMemcpyAsync(to + off, from + off, std::min(piece, len - off), kind, stream);
    };
    if (home) {   // the home's bytes first: the stream keeps the order
        place = spare_[(size_t) layer];
        spare_[(size_t) layer] = -1;
    }
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++promoted_;
    ++claims_;
    if (later) {
        Queued q{{layer, e, slot, ev, home ? o : -1, place}, dst, src,
                 home ? ram_[(size_t) layer] + (size_t) place * slot_stride : nullptr, bytes, home_bytes};
        queue_.push_back(q);
        return slot;
    }
    if (home) pieces(ram_[(size_t) layer] + (size_t) place * slot_stride, dst, home_bytes, cudaMemcpyDeviceToHost);
    pieces(dst, src, bytes, cudaMemcpyHostToDevice);
    if (ce == cudaSuccess) ce = cudaEventRecord(events_[(size_t) ev], stream);
    pending_.push_back({layer, e, slot, ev, home ? o : -1, place});
    if (ce == cudaSuccess) return slot;
    // Refused: keep the expert on CPU; land_all() frees the claim without publishing it.
    basalt::log::error(s_.area.c_str(), "tier claim layer %d expert %d: %s", layer, e, cudaGetErrorString(ce));
    (void) cudaGetLastError();
    tier_failed_ = true;
    return -1;
}

void ExpertTier::mark_gap(cudaStream_t main) {
    bool left = !queue_.empty();
    for (const PeerMove& m : peer_moves_) left = left || m.in_off < m.in_bytes;
    gap_marked_ = false;
    if (!left || tier_failed_) return;
    // Without the mark the copies could overwrite slots the window still reads: fail the tier instead.
    if (const cudaError_t ce = cudaEventRecord(gap_ev_, main); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier gap mark: %s", cudaGetErrorString(ce));
        (void) cudaGetLastError();
        tier_failed_ = true;
        return;
    }
    gap_marked_ = true;
}

void ExpertTier::issue_peer(int layer, int pieces) {
    if (tier_failed_) return;
    const uint64_t P = core::policy::kPieceBytes;
    const auto fail = [&](const PeerMove& m, const char* op, cudaError_t ce) {
        if (ce == cudaSuccess) return false;
        basalt::log::error(s_.area.c_str(), "tier issue second card %d %s: %s", m.card, op, cudaGetErrorString(ce));
        tier_failed_ = true;
        return true;
    };
    // Coalesce contiguous D2H (slot_out) and H2D (slot_in) pieces into one cudaMemcpyAsync per phase per budget,
    // matching GPU 0's drain() and cutting per-move CUDA calls by up to 18x.
    const auto drain_peer = [&](PeerMove& m, int budget) {
        int used = 0;
        core::PeerExperts& p = *peers_[(size_t) m.card];
        if (!tier_failed_ && m.out_off < m.out_bytes && budget > 0) {
            const uint64_t left = m.out_bytes - m.out_off;
            const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
            const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
            if (fail(m, "slot out", p.slot_out(m.slot, m.to, m.out_off, len))) return used;
            m.out_off += len;
            used += n;
            budget -= n;
        }
        if (!tier_failed_ && m.out_off >= m.out_bytes && m.in_off < m.in_bytes && budget > 0) {
            const uint64_t left = m.in_bytes - m.in_off;
            const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
            const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
            if (fail(m, "slot in", p.slot_in(m.slot, m.from, m.in_off, len))) return used;
            m.in_off += len;
            if (m.in_off >= m.in_bytes) (void) fail(m, "mark", p.mark_in(m.in_mark));   // that card's own mark
            used += n;
        }
        return used;
    };
    for (PeerMove& m : peer_moves_) {
        if (tier_failed_) return;
        if (m.layer == layer && m.in_off < m.in_bytes)
            (void) drain_peer(m, std::numeric_limits<int>::max());
    }
    if (pieces <= 0 || tier_failed_) return;
    if (pieces == kAllPieces) {
        for (PeerMove& m : peer_moves_) {
            if (tier_failed_) return;
            if (m.in_off < m.in_bytes) (void) drain_peer(m, std::numeric_limits<int>::max());
        }
        return;
    }
    // Per-peer piece budget: each peer GPU owns an independent PCIe link, so all peers advance concurrently.
    std::array<int, 16> card_budget{};
    const size_t nc = std::min<size_t>(peers_.size(), card_budget.size());
    for (size_t c = 0; c < nc; ++c) card_budget[c] = pieces;
    for (PeerMove& m : peer_moves_) {
        if (tier_failed_) return;
        if (m.in_off >= m.in_bytes) continue;
        const size_t c = (size_t) m.card;
        if (c < nc && card_budget[c] > 0) card_budget[c] -= drain_peer(m, card_budget[c]);
    }
}

void ExpertTier::issue(int layer, int pieces) {
    if (tier_failed_) {
        gap_marked_ = false;
        return;
    }
    const auto fail_cuda = [&](const char* op, cudaError_t ce) {
        if (ce == cudaSuccess) return false;
        basalt::log::error(s_.area.c_str(), "tier issue %s: %s", op, cudaGetErrorString(ce));
        (void) cudaGetLastError();
        tier_failed_ = true;
        return true;
    };
    if (gap_marked_) {
        if (!queue_.empty()) {
            if (fail_cuda("gap wait copy", cudaStreamWaitEvent(copy_stream_, gap_ev_, 0)) ||
                fail_cuda("gap wait out", cudaStreamWaitEvent(out_stream_, gap_ev_, 0))) {
                gap_marked_ = false;
                return;
            }
        }
        for (size_t c = 0; c < peers_.size(); ++c)   // only cards with unissued peer copy bytes wait for the gap
            for (const PeerMove& m : peer_moves_)
                if (m.card == (int) c && m.in_off < m.in_bytes) {
                    if (fail_cuda("gap wait second card", peers_[c]->copies_after(gap_ev_))) {
                        gap_marked_ = false;
                        return;
                    }
                    break;
                }
    }
    gap_marked_ = false;
    // each second card's own bus: what one head leaves it (the rest at the window's end)
    if (!peer_moves_.empty()) {
        static const int peer_gap_env = [] {
            const char* e = std::getenv("BASALT_PEER_GAP_PIECES");
            return (e && e[0]) ? std::atoi(e) : -1;
        }();
        const int peer_cap = peer_gap_env > 0
                                 ? peer_gap_env
                                 : (peer_shadow_ram_ ? std::max(core::policy::kPeerGapPieces, 6) : core::policy::kPeerGapPieces);
        issue_peer(layer, pieces == kAllPieces ? pieces : std::min(pieces, peer_cap));
        if (tier_failed_) return;
    }
    if (queue_.empty()) return;
    const uint64_t P = core::policy::kPieceBytes;
    // A copy engine takes copies in the order they were queued, whatever their stream: a copy queued later (a layer's
    // bus fetch, a window's rows, the drafter's result) would wait for every piece queued before it. A small operation
    // between two pieces lets it go first, after one piece at most. The home's bytes go out on a stream of their own, so
    // the pieces in do not wait for them, nor they for the copies in.
    const auto out = [&](Queued& q) -> bool {   // the home q replaces, out to RAM, and the event behind it
        if (!q.home_to || q.home_off >= q.home_bytes) return true;
        if (fail_cuda("home out copy", cudaMemcpyAsync(q.home_to + q.home_off, q.dst + q.home_off,
                                                       q.home_bytes - q.home_off, cudaMemcpyDeviceToHost, out_stream_)) ||
            fail_cuda("home out mark", cudaMemsetAsync(q.dst + q.home_off, 0, 4, out_stream_)) ||
            fail_cuda("home out event", cudaEventRecord(out_events_[(size_t) q.p.event], out_stream_))) {
            return false;
        }
        q.home_off = q.home_bytes;
        return true;
    };
    // One copy per run of a promotion's pieces, so the bytes reach the slot in the same order and the same total, in one
    // transfer: a whole 12.58 MB expert goes over the bus faster than thirteen 1 MB pieces, and each piece was a call
    // and a 4-byte memset of its own. `budget` is the pieces this call may issue (the window's gap or all of them).
    const auto drain = [&](Queued& q, int budget) {
        if (tier_failed_ || q.off >= q.bytes || budget <= 0) return 0;
        if (q.home_to && q.off == 0) {
            if (!out(q) || fail_cuda("home out wait", cudaStreamWaitEvent(copy_stream_, out_events_[(size_t) q.p.event], 0)))
                return 0;
        }
        const uint64_t left = q.bytes - q.off;
        const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
        const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
        if (q.off == 0 && fail_cuda("copy mark", cudaMemsetAsync(q.dst, 0, 4, copy_stream_))) return 0;
        if (fail_cuda("copy in", cudaMemcpyAsync(q.dst + q.off, q.src + q.off, len, cudaMemcpyHostToDevice, copy_stream_)))
            return 0;
        q.off += len;
        if (q.off >= q.bytes) {
            if (fail_cuda("copy event", cudaEventRecord(events_[(size_t) q.p.event], copy_stream_))) return n;
            pending_.push_back(q.p);
        }
        return n;
    };
    // the layer's own copies whole: its lookup is next
    for (Queued& q : queue_) {
        if (tier_failed_) break;
        if (q.p.layer == layer) (void) drain(q, std::numeric_limits<int>::max());
    }
    for (size_t i = 0; i < queue_.size() && pieces > 0 && !tier_failed_; ++i) {
        if (queue_[i].off < queue_[i].bytes)   // the next home goes out while this promotion comes in
            for (size_t j = i + 1; j < queue_.size(); ++j)
                if (queue_[j].home_to && queue_[j].off == 0) {
                    (void) out(queue_[j]);
                    break;
                }
        pieces -= drain(queue_[i], pieces);
    }
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const Queued& q) { return q.off >= q.bytes; }), queue_.end());
    (void) cudaStreamQuery(out_stream_);   // submit the promotions' copies now, not at the next query
    (void) cudaStreamQuery(copy_stream_);
}

void ExpertTier::issue_after(int layer, cudaEvent_t ev) {
    if (tier_failed_) {
        gap_marked_ = false;
        return;
    }
    bool main = false, far = false;
    for (const Queued& q : queue_) main = main || q.p.layer == layer;
    for (const PeerMove& m : peer_moves_) far = far || (m.layer == layer && m.in_off < m.in_bytes);
    if (!main && !far) return;
    if (far) {
        // A peer refill waiting for this merge can block the doorbell's input copy on the same copy engine.
        // Wait on the host so the peer can finish the visits the merge needs before issuing H2D refills.
        if (const cudaError_t ce = cudaEventSynchronize(ev); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier peer merge layer %d sync: %s", layer, cudaGetErrorString(ce));
            (void) cudaGetLastError();
            tier_failed_ = true;
            return;
        }
    } else {
        if (const cudaError_t ce = cudaStreamWaitEvent(copy_stream_, ev, 0); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier merge wait copy layer %d: %s", layer, cudaGetErrorString(ce));
            (void) cudaGetLastError();
            tier_failed_ = true;
            return;
        }
        if (const cudaError_t ce = cudaStreamWaitEvent(out_stream_, ev, 0); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier merge wait out layer %d: %s", layer, cudaGetErrorString(ce));
            (void) cudaGetLastError();
            tier_failed_ = true;
            return;
        }
    }
    gap_marked_ = false;
    if (far) issue_peer(layer, 0);
    if (!main || tier_failed_) return;
    issue(layer, 0);
}

void ExpertTier::pump(int layer, int pieces) {
    issue(layer, pieces);
    if (layer >= 0) land(layer);
}

}  // namespace basalt::core
