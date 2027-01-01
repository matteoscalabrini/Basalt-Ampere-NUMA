// src/models/deepseek41/session_batch.cpp - Session batch windows: reserve, stage, take and draw, and the batch layer passes.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

// a decode window with tensor dumps runs in turn
bool Session::batch_ready() const {
    std::string e;
    if (!dump_dir_.empty()) return false;
    for (int c = 0; c < nc_; ++c) {
        const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (!t || !op_[(size_t) c]->graph_capable()) return false;
    }
    return true;
}

// What step() does before the layers, on this session's stream: the draw, the drafter's rows of the last window, the
// history, the positions staged (the last window's compressor commit), the rows' embeddings and their Engram reads.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    reclaim_lent_prompt();
    in_prompt_ = false;
    const int T = r.n_tokens;
    const int seg_max = prefillp::batch_seg_max_rows(kMaxWindow, m_.max_spec_window(), m_.batch_rows());
    if (T < 1 || T > seg_max) {
        err = "a batch window of " + std::to_string(T) + " rows exceeds segment limit " + std::to_string(seg_max);
        return false;
    }
    if (!prepare_draw(r, err)) return false;
    err_.clear();
    if (!flush_features(r.pos, err_) || !batch_prologue(r.tokens, T, r.pos, /*card0_only=*/false)) {
        err = err_.empty() ? "deepseek41: the batch window failed" : err_;
        return false;
    }
    return true;
}

bool Session::batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) {
    reclaim_lent_prompt();
    in_prompt_ = false;
    const int T = r.n_tokens;
    const int seg_max = prefillp::batch_seg_max_rows(kMaxWindow, m_.max_spec_window(), m_.batch_rows());
    if (T < 1 || T > seg_max) {
        err = "a batch window of " + std::to_string(T) + " rows exceeds segment limit " + std::to_string(seg_max);
        return false;
    }
    core::OnDevice on0(cs_[0].dev);
    err_.clear();
    if (!flush_features(r.pos, err_) || !batch_prologue(r.tokens, T, r.pos, /*card0_only=*/true)) {
        err = err_.empty() ? "deepseek41: the batch window failed" : err_;
        return false;
    }
    return true;
}

bool Session::batch_reserve_stage1(const model::DecodeRequest& r, std::string& err) {
    core::OnDevice on1(cs_[(size_t) head_].dev);
    if (r.pos == 0) op_[(size_t) head_]->reset();
    if (!prepare_draw(r, err)) return false;
    std::string se;
    if (!op_[(size_t) head_]->stage_token(r.pos, r.n_tokens, stream_on(head_), se)) {
        err = se.empty() ? "deepseek41: stage 1 token staging failed" : se;
        return false;
    }
    if (cudaStreamSynchronize(stream_on(head_)) != cudaSuccess) {
        err = "the stage-1 staged rows did not land";
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) {
    const size_t n = (size_t) g_.n_embd;
    ToCard c0(*this, 0);   // the rows feed layer 0, which the first card runs: with a split they ride its stream
    const cudaStream_t st = split_ ? stream_ : (cudaStream_t) v.stream;
    for (int i = 0; i < v.n; ++i) {
        const Session* s = static_cast<const Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (cudaMemcpyAsync(cur_ + (size_t) sg.row0 * n, s->h_emb_, (size_t) sg.rows * n * sizeof(float), cudaMemcpyHostToDevice,
                            st) != cudaSuccess) {
            err = "the embeddings' copy failed";
            return false;
        }
    }
    if (need_x0()) broadcast_streams(cur_, x_, v.w.rows, (int) n, st);
    return true;
}

void Session::drain_batch_streams() {
    if (stream_) (void) cudaStreamSynchronize(stream_);
    if (mix_st_) (void) cudaStreamSynchronize(mix_st_);
    if (eng_st_) (void) cudaStreamSynchronize(eng_st_);
    if (row_st_) (void) cudaStreamSynchronize(row_st_);
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    err_.clear();
    LossyWindow lossy(*this);
    if (batch_layers(v)) return true;
    if (op_[0]) op_[0]->abort_tp_attn();
    for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); drain_batch_streams(); }
    err = err_.empty() ? "deepseek41: the batch window failed" : err_;
    return false;
}

bool Session::batch_forward_stage0(const model::BatchView& v, std::string& err) {
    err_.clear();
    LossyWindow lossy(*this, 0, 1);
    if (batch_layers_stage0(v)) return true;
    if (op_[0]) op_[0]->abort_tp_attn();
    drain_batch_streams();
    err = err_.empty() ? "deepseek41: stage 0 failed" : err_;
    return false;
}

bool Session::batch_forward_stage1(const model::BatchView& v, std::string& err) {
    err_.clear();
    LossyWindow lossy(*this, head_, head_ + 1);
    if (batch_layers_stage1(v)) return true;
    drain_batch_streams();
    err = err_.empty() ? "deepseek41: stage 1 failed" : err_;
    return false;
}

// segment i's head rows into its logits, as its solo window leaves them (every row of a verify window), and its
// drafter rows' bookkeeping
void Session::batch_take(const model::BatchView& v, int i) {
    ToCard hc(*this, head_);   // the head rows stand with the head card
    const model::DecodeRequest& r = v.reqs[i];
    const Session* lead = static_cast<const Session*>(v.ss[0]);
    const int h = v.head[i];
    const size_t V = (size_t) g_.n_vocab;
    if (drafter_) {
        feat_pos0_ = r.pos;
        feat_n_ = r.n_tokens;
    }
    if (h == 0) return;
    int h_off = 0;
    for (int j = 0; j < i; ++j) h_off += v.head[j];
    const float* src = lead->blogits_ + (size_t) h_off * V;
    cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    head_vstate_.record(lead->batch_head_approx_, h);
    if (head_vstate_.approx && head_q8_ && lead->rows_[(size_t) head_] && lead->rows_[(size_t) head_]->q8) {
        const size_t qrow = kernels::native_q8_1_bytes((int) g_.n_embd, 1);
        const auto* qsrc = (const uint8_t*) lead->rows_[(size_t) head_]->q8 + (size_t) h_off * qrow;
        cudaMemcpyAsync(head_q8_, qsrc, (size_t) h * qrow, cudaMemcpyDeviceToDevice, v.stream);
    }
    if (r.logits) cudaMemcpyAsync(r.logits, logits_, (size_t) h * V * 4, cudaMemcpyDeviceToHost, v.stream);
}

// its draws, as step() draws a window's (every row) or one token's
const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    ToCard hc(*this, head_);   // the sampler reads the head card's logits
    const int h = v.head[i];
    void* st = v.stream;
    if (h > 1) {
        if (draw_kernel_) {
            if (sampling_.n_drawn > 0 &&
                cudaMemcpyAsync(d_drawn_, h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, (cudaStream_t) st) !=
                    cudaSuccess) {
                err = "the drawn drafts upload failed";
                return nullptr;
            }
            kernels::sample_tokens(logits_, h, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
        } else {
            argmax_rows(logits_, h, g_.n_vocab, am_dev_, am_ws_, st);
        }
    } else if (draw_kernel_) {
        kernels::SamplerParams sp = sampling_;
        sp.n_drawn = 0;
        sp.drafts = nullptr;
        sp.q_ids = nullptr;
        sp.q_p = nullptr;
        sp.q_n = 0;
        kernels::sample_tokens(logits_, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, am_dev_, st);
    } else {
        argmax_index(logits_, g_.n_vocab, am_dev_, am_ws_, st);
    }
    if (cudaMemcpyAsync(h_next_, am_dev_, (size_t) h * sizeof(int32_t), cudaMemcpyDeviceToHost, (cudaStream_t) st) != cudaSuccess) {
        err = "the picks' copy failed";
        return nullptr;
    }
    return h_next_;
}

// The batch leaves its leader on the head card, where its last layers ran: end every batch back on the first,
// where the engine is served.
bool Session::batch_end(std::optional<cudaError_t> synced) {
    const bool ok = synced == cudaSuccess;
    set_card(0);
    return ok;
}

// A window's start before its layers, as step_impl's: the history, the positions staged, the rows' embeddings in the four
// streams (h_emb4_; row 0's may have been made while the drafter ran) and their Engram reads.
bool Session::batch_prologue(const int32_t* tokens, int T, int64_t pos, bool card0_only) {
    const size_t n = (size_t) g_.n_embd;
    if (!prefillp::may_decode(pos, whole_from_)) return fail(kSkippedRows);
    if (pos > 0 && (int64_t) hist_.size() < pos)
        return fail("positions must be consecutive from 0 (the session keeps one sequence)");
    const int c_end = card0_only ? 1 : nc_;
    if (pos == 0) {
        whole_from_ = 0;
        for (int c = 0; c < c_end; ++c) op_[(size_t) c]->reset();
        if (drafter_) drafter_->reset(dwin_);
    }
    {
        // the driver waits for the batch stream only, the head card's: with a split the first card's staged rows
        // and the last window's queued compressions must be read on that card's stream here instead
        std::string se;
        for (int c = 0; c < c_end; ++c) {
            if (!op_[(size_t) c]->stage_token(pos, T, stream_on(c), se)) return fail(se);
            if (split_ && core::window_sync::host_sync(stream_on(c)) != cudaSuccess) return fail("the staged rows did not land");
        }
    }
    fused_ = true;
    staged_ = false;
    const int from = take_row0(tokens[0], pos) ? 1 : 0;
    for (int t = from; t < T; ++t) {
        float* row = h_emb_ + (size_t) t * n;
        std::string e;
        if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
    }
    hist_.resize((size_t) pos);
    hist_.insert(hist_.end(), tokens, tokens + T);
    kv_valid_ = (int64_t) hist_.size();
    if (!m_.pack().engram.layers.empty() && from < T) {
        engram_issue(tokens + from, T - from, pos + from, from, 1, true);
        engram_issue(tokens + from, T - from, pos + from, from, 1, false);
    }
    return true;
}

// BASALT_DECODE_GRAPH=1 (opt-in, default off): replay each batch layer's head from a per-composition cudaGraphExec.
bool Session::decode_graph_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_DECODE_GRAPH");
        return e && e[0] == '1';
    }();
    return on;
}

WindowRows::BatchGraphEntry& Session::batch_graph_entry(WindowRows& rows, const ctxp::BatchGraphKey& key) {
    const uint64_t tick = ++rows.batch_g_tick;
    for (auto& e : rows.batch_g) {
        if (e.key == key) {
            e.last_used = tick;
            return e;
        }
    }
    if (rows.batch_g.size() >= WindowRows::kMaxBatchGraphKeys) {
        size_t victim = 0;
        for (size_t i = 1; i < rows.batch_g.size(); ++i)
            if (rows.batch_g[i].last_used < rows.batch_g[victim].last_used) victim = i;
        (void) cudaStreamSynchronize(stream_);
        WindowRows::clear_batch_entry(rows.batch_g[victim]);
        auto& e = rows.batch_g[victim];
        e.key = key;
        e.execs.assign((size_t) g_.n_layers, nullptr);
        e.last_used = tick;
        e.disabled = false;
        return e;
    }
    rows.batch_g.push_back({key, std::vector<cudaGraphExec_t>((size_t) g_.n_layers, nullptr), tick, false});
    return rows.batch_g.back();
}

// Runs layers [il_lo, il_hi) of a batch window on the card that owns them. When `allow_cross_stage` is true
// (serial batch_layers), handles the mid-cut hand-off and cross-card drafter staging inline; when false
// (2-stage split pipeline), stage 0 and stage 1 run on separate threads without touching the other card.
bool Session::batch_layers_range(const model::BatchView& v, int il_lo, int il_hi, bool allow_cross_stage) {
    static_assert(kMaxRows <= ctxp::BatchGraphKey::kMaxSegs, "BatchGraphKey must hold kMaxRows segments");
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    void* st = stream_;
    const auto seg = [&](int i) { return static_cast<Session*>(v.ss[i]); };
    const auto row0 = [&](int i) { return (size_t) v.w.segs[(size_t) i].row0; };
    const auto rows = [&](int i) { return v.w.segs[(size_t) i].rows; };
    const EngramInfo& en = m_.pack().engram;
    HcArgs hca;
    hca.n_embd = (int) n;
    hca.rms_eps = 1e-20f;
    hca.hc_eps = g_.hc_eps;
    hca.sinkhorn_iters = g_.sinkhorn_iters;
    RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = (int) n;
    ra.k = g_.n_used;
    ra.weight_scale = g_.weight_scale;
    std::string err;
    if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router on this card's stream
    const int32_t* wpos[2] = {nullptr, nullptr};
    uint64_t eng_launched = 0;   // bit k: Engram layer k was already projected on eng_st_ (zero heap alloc)

    const bool want_graphs = decode_graph_on() && v.n >= 1 && v.n <= ctxp::BatchGraphKey::kMaxSegs && il_lo < il_hi;
    const auto make_graph_key = [&](int range_lo) {
        ctxp::BatchGraphKey key{};
        key.n = (uint32_t) v.n;
        key.R = (uint32_t) R;
        key.flags = (lossy_ ? 1u : 0u) | (need_x0() ? 2u : 0u);
        if (lossy_) {
            key.tail_skip = (uint32_t) std::max(0, lossy_->route_tail_skip());
            const float pr = lossy_->route_prior();
            std::memcpy(&key.prior_bits, &pr, sizeof(uint32_t));
        }
        key.range_lo = (uint32_t) range_lo;
        for (int i = 0; i < v.n; ++i) {
            key.seg_uid[(size_t) i] = seg(i)->session_uid_;
            key.seg_rows[(size_t) i] = (uint8_t) rows(i);
        }
        return key;
    };
    int cur_lo = il_lo;
    int cur_hi = (allow_cross_stage && split_ && il_lo < xcut_ && il_hi > xcut_) ? xcut_ : il_hi;
    WindowRows::BatchGraphEntry* g_entry =
        (want_graphs && op_[(size_t) m_.card_of(il_lo)]->graph_capable())
            ? &batch_graph_entry(*rows_[(size_t) m_.card_of(il_lo)], make_graph_key(cur_lo))
            : nullptr;

    for (int il = il_lo; il < il_hi; ++il) {
        const bool expand = il > 0 && !(split_ && il == xcut_);   // the previous layer's expansion into x_, on its own card
        if (allow_cross_stage && split_ && il == xcut_) {   // card 0's part ends here: its last expansion lands on card 0, then the rows cross
            hc_post(ffn_sum_, x2_, coef_f_[(xcut_ - 1) & 1], kHcCoef, R, (int) n, x_, st);
            if (!hand_off_rows(R)) return false;
            if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));   // the last staging has read the head's rows
            set_card(head_);
            st = stream_;
            if (lossy_) lossy_->publish_held(stream_);
            if (drafter_ && drafter_card_ == head_)
                for (int i = 0; i < v.n; ++i)
                    if (!carry_feature_slots(*seg(i), rows(i), 0, head_)) return false;
            cur_lo = xcut_;
            cur_hi = il_hi;
            g_entry = (want_graphs && op_[(size_t) head_]->graph_capable())
                          ? &batch_graph_entry(*rows_[(size_t) head_], make_graph_key(cur_lo))
                          : nullptr;
        }
        const size_t card = m_.card_of(il);   // the follower sessions' rows on the card that runs this layer
        if (expand) hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if (en.layers[k] != il) continue;
            const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
            if (!gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
            EngramArgs ea;
            ea.n_embd = (int) n;
            if (k < 64 && (eng_launched & (1ull << k))) {
                DS_CUDA(cudaStreamWaitEvent(stream_, eng_ev_[k], 0));
            } else {
                for (int i = 0; i < v.n; ++i) {
                    Session* s = seg(i);
                    if (!s->engram_rows_of(k, rows(i), err)) return fail(err);
                    if (!s->engram_project_of(il, rows(i), st, s->erow_d_on(k, (int) card), s->eq8_on(k, (int) card),
                                              s->ekv_on(k, (int) card) + row0(i) * 5 * n))
                        return fail("layer " + std::to_string(il) + " has no Engram tensors");
                }
            }
            for (int i = 0; i < v.n; ++i) {
                Session* s = seg(i);
                engram_apply(s->ekv_on(k, (int) card) + row0(i) * 5 * n, (const float*) gw->ptr, nullptr, rows(i), ea,
                             x_ + row0(i) * kHcMult * n, st);
            }
        }
        if (drafter_) {
            // the batch's first taps on this card's rows wait for the last staging to have read them, and for the
            // last window's taps to have crossed the cut
            if (il == feat_first_on_[(size_t) card]) {
                if (card == (size_t) drafter_card_) drafter_->after_staging(stream_);
                else if (split_ && allow_cross_stage) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
            }
            if (const int slot = drafter_->feature_slot(il); slot >= 0)
                for (int i = 0; i < v.n; ++i)
                    dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n, seg(i)->dfeat_on((int) card) + (size_t) slot * n, drafter_->feature_floats(), st);
        }
        const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
        float* coef_f = coef_f_[il & 1];
        // Stage live row positions into the fixed device buffer once per card before any captured head replays.
        if (!wpos[card]) {
            int32_t p[kMaxRows];
            for (int i = 0; i < v.n; ++i)
                for (int t = 0; t < rows(i); ++t) p[row0(i) + (size_t) t] = (int32_t) (v.reqs[i].pos + t);
            wpos[card] = op_[card]->window_positions(p, R, st);
        }
        LayerOps* segs[kMaxRows];
        int r0[kMaxRows], nr[kMaxRows];
        for (int i = 0; i < v.n; ++i) {
            segs[i] = seg(i)->op_[card].get();
            r0[i] = (int) row0(i);
            nr[i] = rows(i);
        }
        const auto head_body = [&]() -> bool {
            DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
            if (pre_prev) {
                hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps,
                                nullptr, normed_, st);
            } else {
                if (engram_at(0))
                    for (int t = 0; t < R; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
                rms_norm(cur_, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, normed_, st);
            }
            DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
            if (!pre_prev && !need_x0()) broadcast_streams(cur_, x_, R, (int) n, mix_st_);
            hc_mixes(x_, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), R, hca, hc_ws_,
                     coef_a_, mix_st_);
            DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
            if (!op_[card]->attention_rows(il, v.n, segs, r0, nr, R, wpos[card], normed_, attn_out_, st, err_)) return false;
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
            hc_post(attn_out_, x_, coef_a_, kHcCoef, R, (int) n, x2_, st);
            DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
            DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
            hc_mixes(x2_, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"), R, hca, hc_ws_, coef_f,
                     mix_st_);
            DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
            hc_pre_rms_norm(x2_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), R, (int) n, g_.rms_eps,
                            nullptr, normed_, st);
            DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
            DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
            ops_->stage_rows(R, normed_, row_st_);
            DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
            if (lossy_) {   // the lossy routing flags: the experts the GPUs hold, as a solo window routes
                ra.held = lossy_->held_tabs(il);
                ra.prior = lossy_->route_prior();
            }
            const DevTensor* gw = m_.tensor(il, "ffn_gate_inp.weight");
            if (gw && gw->type == 30)
                kernels::router_bf16(normed_, (const uint16_t*) gw->ptr, wf(il, "exp_probs_b.bias"), R, ra, rlogits_, ids_, rw_, st);
            else
                router(normed_, wf(il, "ffn_gate_inp.weight"), wf(il, "exp_probs_b.bias"), R, ra, rlogits_, ids_, rw_, st);
            if (lossy_ && lossy_->route_tail_skip() > 0)
                kernels::route_tail_skip(ids_, rw_, ra.held, R * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                         lossy_->route_counts(), st);
            DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
            ops_->stage_ids(R, ids_, st);
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
            if (!ops_->shared_expert_window(il, R, normed_, sh_out_, st, err_)) return false;
            return true;
        };
        if (g_entry) {
            if (!run_batch_graph(*g_entry, il, cur_lo, cur_hi, R, head_body)) return false;
        } else if (!head_body()) {
            return false;
        }
        if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(v.reqs[0].pos, R);
        if (drafter_ && il == feat_last_) {
            // every target row is in the sessions' feature rows: the drafter stages one session's beside the window (it
            // holds one staging); the others' go in when they next draft (inject), as a window that could not stage
            bool is_dec[kMaxRows];
            const int n_seg = std::min(v.n, kMaxRows);
            for (int i = 0; i < n_seg; ++i) is_dec[i] = v.reqs[i].row_tokens != nullptr;
            const int stage_i = prefillp::batch_stage_drafter_seg(is_dec, n_seg);
            Session* s = seg(stage_i);
            // a drafter on the first card reads no cross there: card 1's taps cross here instead, behind the last
            // staging that still reads the drafter's rows. In split-pipeline mode card 1 never touches card 0's
            // drafter; flush_features() injects every session's taps cleanly on card 0 during draft_batch().
            const bool crossed = allow_cross_stage && split_ && drafter_card_ == 0 && card == 1;
            if (crossed) {
                drafter_->after_staging(stream_on(drafter_card_));
                if (!carry_feature_slots(*s, rows(stage_i), 1, 0)) return false;
            }
            if (card == (size_t) drafter_card_ || crossed) {
                ToCard dc(*this, drafter_card_);   // stage() runs with the drafter's card current
                std::string se;
                DS_CUDA(cudaEventRecord(s->feat_ev_on(drafter_card_), stream_));
                s->staged_ = drafter_->stage(s->dwin_, v.reqs[stage_i].pos, rows(stage_i), s->dfeat_on(drafter_card_), s->feat_ev_on(drafter_card_), se);
                if (!se.empty()) return fail(se);
            }
        }
        // Defer next-layer Engram collection + projection into the routed-expert overlap callback (matching solo
        // session_step.cpp) so GPU/peer/CPU experts launch immediately without blocking on SSD reads or CPU dequant.
        size_t deferred_eng = en.layers.size();
        if (il + 1 < il_hi && (size_t) m_.card_of(il + 1) == card && engram_ahead(il + 1)) {
            for (size_t k = 0; k < en.layers.size() && k < 64; ++k) {
                if (en.layers[k] != il + 1) continue;
                DS_CUDA(cudaEventRecord(eng_go_, stream_));
                DS_CUDA(cudaStreamWaitEvent(eng_st_, eng_go_, 0));
                deferred_eng = k;
                break;
            }
        }
        struct DeferredBatchEngram {
            Session* self;
            const model::BatchView* v;
            size_t k;
            int il_next;
            int card;
            uint64_t* launched;
            std::string* err;
            bool ran;
            bool failed;
        } def_eng{this, &v, deferred_eng, il + 1, (int) card, &eng_launched, &err, false, false};
        const auto run_deferred = [](void* ctx) -> bool {
            auto* d = static_cast<DeferredBatchEngram*>(ctx);
            d->ran = true;
            Session& lead = *d->self;
            for (int i = 0; i < d->v->n; ++i) {
                Session* s = static_cast<Session*>(d->v->ss[i]);
                if (!s->engram_rows_of(d->k, d->v->w.segs[(size_t) i].rows, *d->err)) {
                    d->failed = true;
                    return false;
                }
            }
            const size_t n_e = (size_t) lead.g_.n_embd;
            for (int i = 0; i < d->v->n; ++i) {
                Session* s = static_cast<Session*>(d->v->ss[i]);
                const size_t r0 = (size_t) d->v->w.segs[(size_t) i].row0;
                if (!s->engram_project_of(d->il_next, d->v->w.segs[(size_t) i].rows, lead.eng_st_,
                                          s->erow_d_on(d->k, d->card), s->eq8_on(d->k, d->card),
                                          s->ekv_on(d->k, d->card) + r0 * 5 * n_e)) {
                    *d->err = "layer " + std::to_string(d->il_next) + " has no Engram tensors";
                    d->failed = true;
                    return false;
                }
            }
            if (cudaEventRecord(lead.eng_ev_[d->k], lead.eng_st_) != cudaSuccess) {
                *d->err = "cudaEventRecord(eng_ev_): failed";
                d->failed = true;
                return false;
            }
            *d->launched |= (1ull << d->k);
            return true;
        };
        if (deferred_eng < en.layers.size()) ops_->set_routed_overlap(run_deferred, &def_eng);
        const bool routed_ok = ops_->routed_shared_window(il, R, rw_, ffn_sum_, sh_out_, st, err_);
        ops_->set_routed_overlap(nullptr, nullptr);
        if (!routed_ok) return def_eng.failed ? fail(err) : false;
        if (deferred_eng < en.layers.size() && !def_eng.ran && !run_deferred(&def_eng)) return fail(err);
    }
    return true;
}

bool Session::run_batch_head(const model::BatchView& v, int R, void* st) {
    const DevTensor* head = m_.tensor("output.weight");
    if (!head || !head->ptr) return fail("deepseek41: missing output.weight");
    const int n = (int) g_.n_embd;
    VheadBatchSlot slots[kMaxRows];
    const int ns = std::min(v.n, kMaxRows);
    for (int i = 0; i < ns; ++i) {
        const Session* s = static_cast<const Session*>(v.ss[i]);
        slots[i] = {v.head[i], v.head[i] > 0 && s->can_use_vhead(v.head[i], v.reqs[i].logits != nullptr)};
    }
    const bool use_vhead =
        v.n <= kMaxRows &&
        vhead_batch_eligible(m_.vhead_proxy() != nullptr, m_.vhead_ws() != nullptr, q8_ != nullptr,
                             kernels::q6k_vhead_supported(n, g_.n_vocab, R), slots, ns);
    if (use_vhead) {
        kernels::native_quantize_q8_1(normed_, q8_, n, R, st);
        if (head->type == 30) {
            kernels::bf16_vhead(m_.vhead_proxy(), head->ptr, q8_, blogits_, n, g_.n_vocab, R, m_.vhead_ws(), st);
        } else {
            kernels::q6k_vhead(m_.vhead_proxy(), head->ptr, q8_, blogits_, n, g_.n_vocab, R, m_.vhead_ws(), st);
        }
        batch_head_approx_ = true;
    } else {
        dense_f32(*head, normed_, q8_, blogits_, n, g_.n_vocab, R, st);
        batch_head_approx_ = false;
    }
    return true;
}

// A batch window's layers and head on this session's scratch: every row through the mixes, norms, router, experts and
// head; each segment's attention through its own session's layer ops (its caches, ring and compressor state, the same
// calls as its solo window of that many rows), its Engram rows and drafter rows into its own buffers.
bool Session::run_batch_head_packed(const model::BatchView& v, int R, void* st) {
    const size_t n = (size_t) g_.n_embd;
    int seg_r0[kMaxRows], seg_nr[kMaxRows];
    const int ns = std::min(v.n, kMaxRows);
    for (int i = 0; i < ns; ++i) {
        seg_r0[i] = v.w.segs[(size_t) i].row0;
        seg_nr[i] = v.w.segs[(size_t) i].rows;
    }
    const prefillp::BatchHeadPlan plan = prefillp::plan_batch_heads(seg_r0, seg_nr, v.head, ns);
    if (plan.total_head <= 0) {
        batch_head_approx_ = false;
        return true;
    }
    const float* last_coef = coef_f_[(g_.n_layers - 1) & 1];
    if (plan.full_contiguous) {
        hc_pre(x_, last_coef, kHcCoef, R, (int) n, cur_, st);
        rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, normed_, st);
        return run_batch_head(v, R, st);
    }
    for (int i = 0; i < ns; ++i) {
        const int h = v.head[i];
        if (h <= 0) continue;
        const size_t src0 = (size_t) plan.src_row0[i];
        const size_t dst0 = (size_t) plan.head_off[i];
        hc_pre(x_ + src0 * kHcMult * n, last_coef + src0 * kHcCoef, kHcCoef, h, (int) n, cur_ + dst0 * n, st);
    }
    rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, plan.total_head, (int) n, g_.rms_eps, normed_, st);
    return run_batch_head(v, plan.total_head, st);
}

bool Session::batch_layers(const model::BatchView& v) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    set_card(0);
    if (!batch_layers_range(v, 0, g_.n_layers, /*allow_cross_stage=*/true)) return false;
    void* st = stream_;
    hc_post(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, x_, st);
    if (!run_batch_head_packed(v, R, st)) return false;
    for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
    return true;   // the leader stays on the head card, where its take and draw are served from
}

// Split-pipeline stage 0 (card 0 only): layers [0, xcut_), last expansion, hand-off out, and card 0 tier pump.
bool Session::batch_layers_stage0(const model::BatchView& v) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    set_card(0);
    if (!batch_layers_range(v, 0, xcut_, /*allow_cross_stage=*/false)) return false;
    hc_post(ffn_sum_, x2_, coef_f_[(xcut_ - 1) & 1], kHcCoef, R, (int) n, x_, stream_);
    if (!hand_off_out(R)) return false;
    op_[0]->end_window();
    return true;
}

// Split-pipeline stage 1 (card 1 only): hand-off in, layers [xcut_, L), head, and card 1 tier pump.
bool Session::batch_layers_stage1(const model::BatchView& v) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows;
    set_card(head_);
    if (!hand_off_in(R)) return false;
    if (!batch_layers_range(v, xcut_, g_.n_layers, /*allow_cross_stage=*/false)) return false;
    void* st = stream_;
    hc_post(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, x_, st);
    if (!run_batch_head_packed(v, R, st)) return false;
    op_[(size_t) head_]->end_window();
    return true;   // the leader stays on the head card, where its take and draw are served from
}

}  // namespace basalt::models::deepseek41
