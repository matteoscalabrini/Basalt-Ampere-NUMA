// src/models/deepseek41/batch_fold_parity.cpp - GPU parity test for DeepSeek-V4.1 mixed reading+decoding
// batches (w.reading + prompt_fold_window + compact head packing + multi-slot Engram KV slicing) and
// cross-slot shared Prefill/AttnBatch workspace reuse + admissions_follow reclaim.
// Needs a DeepSeek-V4.1 pack (argument or BASALT_DEEPSEEK41_PACK) and a GPU; exits 77 without either.
#include "models/deepseek41/adapter.hpp"

#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& r, const char* what) {
    if (!r.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, r.message.c_str());
        std::exit(1);
    }
}

struct LogitDiff {
    float max_abs = 0.0f;
    double cosine = 0.0;
    int32_t arg_a = -1;
    int32_t arg_b = -1;
};

LogitDiff compare_logits(const float* a, const float* b, int vocab) {
    LogitDiff d;
    double dot = 0.0, na = 0.0, nb = 0.0;
    float best_a = -1e30f, best_b = -1e30f;
    for (int i = 0; i < vocab; ++i) {
        const float va = a[i], vb = b[i];
        d.max_abs = std::max(d.max_abs, std::fabs(va - vb));
        dot += (double) va * (double) vb;
        na += (double) va * (double) va;
        nb += (double) vb * (double) vb;
        if (va > best_a) { best_a = va; d.arg_a = i; }
        if (vb > best_b) { best_b = vb; d.arg_b = i; }
    }
    d.cosine = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_DEEPSEEK41_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no DeepSeek-V4.1 pack (argument or BASALT_DEEPSEEK41_PACK) or no GPU\n");
        return 77;
    }

    const std::unique_ptr<model::ModelAdapter> adapter = models::deepseek41::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 4096;
    req.sessions = 4;   // 0,1 = batched pair; 2,3 = solo twins
    req.spec = 6;
    req.reproducible = true;
    req.diag_tier_frozen = true;   // pin expert placement so batch and solo twins run every expert on the same device

    model::Started started;
    need(adapter->start(req, started), "start");
    check((int) started.sessions.size() == 4, "four sessions started");
    const int vocab = (int) started.model->desc().n_vocab;

    std::vector<model::ModelSession*> s;
    for (auto& ptr : started.sessions) {
        need(ptr->prepare(), "prepare");
        need(ptr->kv_back(2048), "kv_back");
        s.push_back(ptr.get());
    }

    const int fw = s[0]->prompt_fold_window();
    const int64_t flim = s[0]->prompt_fold_turn_limit();
    check(fw >= 6, "prompt_fold_window() >= 6 with spec=6 (" + std::to_string(fw) + ")");
    check(flim >= 256, "prompt_fold_turn_limit() >= 256 (" + std::to_string(flim) + ")");

    // ---- Test 1: Mixed reading (!row_tokens, T=6) + decoding (row_tokens, T=4) batch vs solo twins ----
    // Distinct token streams exercise different Engram hashes across slots (catching any shared-ekv aliasing).
    const std::vector<int32_t> seed_a = {1, 100, 200, 300, 400, 500};
    const std::vector<int32_t> seed_b = {1, 777, 888, 999, 1111};
    int32_t tok_a_b = -1, tok_a_s = -1, tok_b_b = -1, tok_b_s = -1;
    {
        model::DecodeRequest ra{};
        ra.tokens = seed_a.data(); ra.n_tokens = (int) seed_a.size(); ra.pos = 0; ra.next_token = &tok_a_b;
        need(s[0]->decode_window(ra), "seed batch slot 0");
        ra.next_token = &tok_a_s;
        need(s[2]->decode_window(ra), "seed solo twin 2");
        check(tok_a_b == tok_a_s, "seed slot 0 vs twin greedy pick exact");

        model::DecodeRequest rb{};
        rb.tokens = seed_b.data(); rb.n_tokens = (int) seed_b.size(); rb.pos = 0; rb.next_token = &tok_b_b;
        need(s[1]->decode_window(rb), "seed batch slot 1");
        rb.next_token = &tok_b_s;
        need(s[3]->decode_window(rb), "seed solo twin 3");
        check(tok_b_b == tok_b_s, "seed slot 1 vs twin greedy pick exact");
    }

    // Round 1: slot 0 reads 6 tokens (head=1, next_token + logits), slot 1 decodes 4 rows (head=4, row_tokens + logits).
    const std::vector<int32_t> read_w1 = {tok_a_b, 601, 602, 603, 604, 605};
    const std::vector<int32_t> dec_w1 = {tok_b_b, 1201, 1202, 1203};
    int32_t r1_b = -1, r1_s = -1;
    int32_t d1_b[4] = {}, d1_s[4] = {};
    std::vector<float> r1_log_b((size_t) vocab), r1_log_s((size_t) vocab);
    std::vector<float> d1_log_b((size_t) 4 * vocab), d1_log_s((size_t) 4 * vocab);
    {
        model::DecodeRequest batch_r[2] = {};
        batch_r[0].tokens = read_w1.data();
        batch_r[0].n_tokens = (int) read_w1.size();
        batch_r[0].pos = (int64_t) seed_a.size();
        batch_r[0].next_token = &r1_b;
        batch_r[0].logits = r1_log_b.data();

        batch_r[1].tokens = dec_w1.data();
        batch_r[1].n_tokens = (int) dec_w1.size();
        batch_r[1].pos = (int64_t) seed_b.size();
        batch_r[1].row_tokens = d1_b;
        batch_r[1].logits = d1_log_b.data();

        model::ModelSession* peers[2] = {s[0], s[1]};
        need(s[0]->decode_batch(peers, batch_r, 2), "mixed decode_batch round 1");

        model::DecodeRequest solo0 = batch_r[0];
        solo0.next_token = &r1_s;
        solo0.logits = r1_log_s.data();
        need(s[2]->decode_window(solo0), "solo reading window round 1");

        model::DecodeRequest solo1 = batch_r[1];
        solo1.row_tokens = d1_s;
        solo1.logits = d1_log_s.data();
        need(s[3]->decode_window(solo1), "solo decoding window round 1");

        check(r1_b == r1_s, "round 1 reading next_token matches solo twin (" +
                                std::to_string(r1_b) + " vs " + std::to_string(r1_s) + ")");
        const LogitDiff rd = compare_logits(r1_log_b.data(), r1_log_s.data(), vocab);
        check(rd.arg_a == rd.arg_b && rd.max_abs <= 1e-2f && rd.cosine >= 0.99999,
              "round 1 reading logits parity (max_abs=" + std::to_string(rd.max_abs) +
                  ", cos=" + std::to_string(rd.cosine) + ", arg=" + std::to_string(rd.arg_a) +
                  "/" + std::to_string(rd.arg_b) + ")");

        bool dec_exact = true;
        float dec_max_abs = 0.0f;
        double dec_min_cos = 1.0;
        for (int t = 0; t < 4; ++t) {
            dec_exact = dec_exact && (d1_b[t] == d1_s[t]);
            const LogitDiff dd = compare_logits(d1_log_b.data() + (size_t) t * vocab,
                                                d1_log_s.data() + (size_t) t * vocab, vocab);
            dec_exact = dec_exact && (dd.arg_a == dd.arg_b);
            dec_max_abs = std::max(dec_max_abs, dd.max_abs);
            dec_min_cos = std::min(dec_min_cos, dd.cosine);
        }
        check(dec_exact && dec_max_abs <= 1e-2f && dec_min_cos >= 0.99999,
              "round 1 decoding 4-row picks & logits parity (max_abs=" + std::to_string(dec_max_abs) +
                  ", min_cos=" + std::to_string(dec_min_cos) + ")");
    }

    // Round 2: head==0 reading segment (next_token == nullptr && logits == nullptr) beside a 3-row decoding segment.
    const std::vector<int32_t> read_w2 = {r1_b, 701, 702, 703, 704, 705};
    const std::vector<int32_t> dec_w2 = {d1_b[0], 1301, 1302};
    int32_t d2_b[3] = {}, d2_s[3] = {};
    {
        model::DecodeRequest batch_r[2] = {};
        batch_r[0].tokens = read_w2.data();
        batch_r[0].n_tokens = (int) read_w2.size();
        batch_r[0].pos = (int64_t) (seed_a.size() + read_w1.size());
        // next_token == nullptr, logits == nullptr => head[0] == 0

        batch_r[1].tokens = dec_w2.data();
        batch_r[1].n_tokens = (int) dec_w2.size();
        batch_r[1].pos = (int64_t) (seed_b.size() + 1);   // keep 1 row from round 1, rewind rest
        batch_r[1].row_tokens = d2_b;

        model::ModelSession* peers[2] = {s[0], s[1]};
        need(s[0]->decode_batch(peers, batch_r, 2), "mixed decode_batch round 2 (head==0)");

        need(s[2]->decode_window(batch_r[0]), "solo reading round 2 (head==0)");
        model::DecodeRequest solo1 = batch_r[1];
        solo1.row_tokens = d2_s;
        need(s[3]->decode_window(solo1), "solo decoding round 2");

        check(d2_b[0] == d2_s[0] && d2_b[1] == d2_s[1] && d2_b[2] == d2_s[2],
              "round 2 decoding picks match solo twin beside head==0 reading");
    }

    // Round 3: slot 0 transitions from folded reading to decoding (verify KV/Engram state matches twin exactly).
    {
        const int32_t probe_tok = 808;
        int32_t p3_b = -1, p3_s = -1;
        model::DecodeRequest r3{};
        r3.tokens = &probe_tok;
        r3.n_tokens = 1;
        r3.pos = (int64_t) (seed_a.size() + read_w1.size() + read_w2.size());
        r3.next_token = &p3_b;
        need(s[0]->decode_window(r3), "slot 0 post-fold decode");
        r3.next_token = &p3_s;
        need(s[2]->decode_window(r3), "twin 2 post-fold decode");
        check(p3_b == p3_s, "post-fold transition to decoding matches solo twin exactly");
    }

    // ---- Test 2: Sampled tail-only (!row_tokens, T=4) vs full row_tokens (T=4) RNG counter parity ----
    {
        const std::vector<int32_t> tail_toks = {901, 902, 903, 904};
        kernels::SamplerParams sp{};
        sp.greedy = false;
        sp.temperature = 0.7f;
        sp.top_k = 40;
        sp.top_p = 0.95f;
        sp.seed = 42;
        sp.counter = 100 - 3;   // window_counter(100, forced=3)

        const int64_t pos_t = (int64_t) (seed_a.size() + read_w1.size() + read_w2.size() + 1);
        int32_t tail_pick = -1;
        model::DecodeRequest rt{};
        rt.tokens = tail_toks.data();
        rt.n_tokens = 4;
        rt.pos = pos_t;
        rt.next_token = &tail_pick;
        rt.sampling = &sp;
        need(s[0]->decode_window(rt), "sampled tail_only decode_window");

        int32_t full_picks[4] = {};
        model::DecodeRequest rf = rt;
        rf.next_token = nullptr;
        rf.row_tokens = full_picks;
        need(s[2]->decode_window(rf), "sampled full row_tokens decode_window");
        check(tail_pick == full_picks[3], "sampled tail-only pick matches row_tokens[T-1] bit-for-bit (" +
                                              std::to_string(tail_pick) + " vs " + std::to_string(full_picks[3]) + ")");
    }

    // ---- Test 3: Shared Prefill/AttnBatch cross-slot rebind + admissions_follow reclaim parity ----
    {
        std::vector<int32_t> p0(320), p1(320);
        for (int i = 0; i < 320; ++i) {
            p0[(size_t) i] = 10 + (i * 17) % 1000;
            p1[(size_t) i] = 20 + (i * 31) % 1000;
        }
        // Back-to-back queued admissions on slots 0 and 1 sharing the Prefill workspace.
        s[0]->admissions_follow(true);
        model::PrefillRequest pr0{};
        pr0.tokens = p0.data(); pr0.n_tokens = (int) p0.size(); pr0.pos = 0; pr0.total_tokens = (int) p0.size();
        need(s[0]->prefill_chunk(pr0), "queued prefill slot 0");
        s[0]->end_prompt();

        s[1]->admissions_follow(false);
        model::PrefillRequest pr1{};
        pr1.tokens = p1.data(); pr1.n_tokens = (int) p1.size(); pr1.pos = 0; pr1.total_tokens = (int) p1.size();
        need(s[1]->prefill_chunk(pr1), "queued prefill slot 1 (rebound shared workspace)");
        s[1]->end_prompt();
        need(s[0]->round_begin(2), "round_begin reclaim");

        // Independent solo prefills on twins 2 and 3.
        need(s[2]->prefill_chunk(pr0), "solo prefill twin 2");
        s[2]->end_prompt();
        need(s[3]->prefill_chunk(pr1), "solo prefill twin 3");
        s[3]->end_prompt();

        // Next token on each slot must match its twin with zero cross-slot Prefill state leakage.
        const int32_t tail0 = 42, tail1 = 99;
        int32_t n0_b = -1, n0_s = -1, n1_b = -1, n1_s = -1;
        model::DecodeRequest d0{}; d0.tokens = &tail0; d0.n_tokens = 1; d0.pos = 320; d0.next_token = &n0_b;
        need(s[0]->decode_window(d0), "decode after shared prefill slot 0");
        d0.next_token = &n0_s;
        need(s[2]->decode_window(d0), "decode after solo prefill twin 2");
        check(n0_b == n0_s, "shared Prefill slot 0 next token matches solo twin");

        model::DecodeRequest d1{}; d1.tokens = &tail1; d1.n_tokens = 1; d1.pos = 320; d1.next_token = &n1_b;
        need(s[1]->decode_window(d1), "decode after shared prefill slot 1");
        d1.next_token = &n1_s;
        need(s[3]->decode_window(d1), "decode after solo prefill twin 3");
        check(n1_b == n1_s, "shared Prefill rebound slot 1 next token matches solo twin");
    }

    if (g_failures > 0) {
        std::printf("ds41_batch_fold_parity: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ds41_batch_fold_parity: ok\n");
    return 0;
}
