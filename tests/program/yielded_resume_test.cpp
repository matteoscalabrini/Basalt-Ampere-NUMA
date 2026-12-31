// tests/program/yielded_resume_test.cpp - serving-side can_resume guards for a yielded prompt prefix (CPU only):
// a read that gave way after leaving late-layer rows short serves only a prompt ending at or past its own stop,
// drops intermediate checkpoint stops before that stop, falls back to earlier valid checkpoints for shorter prompts,
// and preserves the stop limit across images and non-zero KV trims.
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr int32_t kEos = 2;
constexpr int32_t kTurnTok = 3;
constexpr int32_t kReplyRole = 4;
constexpr int32_t kGenTok = 5;
constexpr int32_t kImagePad = 10;
constexpr int kEmbd = 4;
constexpr int64_t kWindow = 16;

struct YieldSession final : basalt::model::ModelSession {
    int grid = 128;
    bool leaves_rows = true;
    int64_t whole_from = 0;
    int64_t pos_held = 0;
    int full_reads = 0;
    int img_calls = 0;
    int decode_calls = 0;
    std::vector<std::pair<int64_t, int>> chunks;
    std::function<void(int64_t, int)> on_chunk;
    std::function<void()> on_image;

    int prefill_window_rows() const override { return grid; }
    int prefill_alone_rows() const override { return grid; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    int batch_rows() const override { return 16; }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }

    bool can_resume(int64_t pos, int64_t stop) const override {
        return pos == 0 || pos >= whole_from || (pos >= pos_held && stop - kWindow >= whole_from);
    }

    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        const int64_t stop = r.pos + r.n_tokens + std::max<int64_t>(r.rows_after, 0);
        if (!can_resume(r.pos, stop))
            return {basalt::model::Status::Error, "the read needs rows left short"};
        if (r.pos == 0) {
            ++full_reads;
            whole_from = 0;
        }
        if (leaves_rows && r.rows_after > 0)
            whole_from = std::max<int64_t>(stop - kWindow, 0);
        pos_held = r.pos + r.n_tokens;
        chunks.emplace_back(r.pos, r.n_tokens);
        if (on_chunk) on_chunk(r.pos, r.n_tokens);
        return {};
    }

    basalt::model::Result prefill_embeddings(const float*, int n_rows, int64_t pos, basalt::model::ImageGrid,
                                             const basalt::model::PrefillCallbacks&) override {
        if (!can_resume(pos, std::numeric_limits<int>::max()))
            return {basalt::model::Status::Error, "the picture needs rows left short"};
        ++img_calls;
        pos_held = pos + n_rows;
        if (on_image) on_image();
        return {};
    }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (r.pos > 0 && r.pos < whole_from)
            return {basalt::model::Status::Error, "the window needs rows left short"};
        ++decode_calls;
        if (r.pos == 0) whole_from = 0;
        pos_held = r.pos + r.n_tokens;
        if (r.next_token) *r.next_token = kGenTok;
        if (r.row_tokens)
            for (int i = 0; i < r.n_tokens; ++i) r.row_tokens[i] = kGenTok;
        return {};
    }

    // Return 0 so save skips CUDA device sync on CPU-only runs, while running_state/running_restored allow
    // mounting explicit ConvCheckpoints in restore() tests without GPU regions.
    size_t running_bytes() const override { return 0; }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& out) override {
        if (save && (pos != pos_held || pos < whole_from))
            return {basalt::model::Status::Error, "wrong checkpoint boundary"};
        out = {};
        return {};
    }
    basalt::model::Result running_restored(int64_t pos, const uint8_t*) override {
        pos_held = pos;
        whole_from = 0;
        return {};
    }

    void kv_trim(int64_t positions) override {
        const int64_t keep = std::max<int64_t>(0, positions);
        if (pos_held > keep) {
            pos_held = keep;
            if (keep == 0) whole_from = 0;
        }
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() {
        d.n_vocab = 64;
        d.n_embd = kEmbd;
    }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err;
    basalt::model::Started started{};
    std::unique_ptr<SessionRuntime> rt;
    std::vector<YieldSession*> sessions;

    explicit Harness(int n_slots = 2) {
        opts.max_context = 4096;
        opts.prompt_cache = 256;
        opts.batch = n_slots;
        opts.turn_token = kTurnTok;
        opts.reply_role_token = kReplyRole;
        opts.vision = true;
        opts.image_pad_id = kImagePad;
        opts.eos_ids = {kEos};
        started.model = std::make_unique<FakeModel>();
        for (int i = 0; i < n_slots; ++i) {
            auto s = std::make_unique<YieldSession>();
            sessions.push_back(s.get());
            started.sessions.push_back(std::move(s));
        }
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        CHECK(rt->init_before_input() == 0);
    }

    static std::string join_ids(const std::vector<int32_t>& ids) {
        std::string s;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) s.push_back(',');
            s += std::to_string(ids[i]);
        }
        return s;
    }

    Flow admit_text(int slot, const std::vector<int32_t>& ids) {
        rt->solo_slot = -1;
        rt->admit_slot = slot;
        rt->admit_max_new = 4;
        rt->line = "GEN 1 " + join_ids(ids);
        SessionRequest req(*rt);
        return req.execute();
    }

    Flow admit_geni(int slot, const std::filesystem::path& manifest, const std::vector<int32_t>& ids) {
        rt->solo_slot = -1;
        rt->admit_slot = slot;
        rt->admit_max_new = 4;
        rt->line = "GENI 1 " + manifest.string() + " " + join_ids(ids);
        SessionRequest req(*rt);
        return req.execute();
    }
};

void write_manifest(const std::filesystem::path& path, const std::string& handle) {
    std::ofstream out(path, std::ios::binary);
    out << "SVM1\n" << handle << "\n";
}

std::string put_block(SessionRuntime& rt, int n_rows, uint64_t hash) {
    Block b;
    b.n_rows = n_rows;
    b.hash = hash;
    b.rows = std::make_shared<std::vector<float>>((size_t) n_rows * (size_t) kEmbd, 1.0f);
    return rt.media_cache.put(std::move(b));
}

}  // namespace

int main() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "basalt_yielded_resume_test";
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    } cleanup{dir};

    // 1. Both slots: yielded long read rejects shorter follow-ups (1-token decode-only & multi-token prefill),
    // falls back to an earlier valid checkpoint when present, and resumes for own/later stops even with a new
    // intermediate turn boundary before the original stop.
    for (const int slot : {0, 1}) {
        struct Case {
            int64_t extra;
            bool checkpoint;
            bool add_turn_before_stop;
            int64_t expect_first_chunk_pos;
        };
        // Long prompt is 512 tokens (stop = 511, whole_from = 495). Yield happens after first 128-token chunk.
        const std::vector<Case> cases = {
            {1, false, false, 0},     // 129 tokens: decode-only at 128 would read skipped rows -> restart from 0
            {20, false, false, 0},    // 148 tokens: sooner stop -> restart from 0
            {383, false, false, 0},   // 511 tokens: stop=510 < 511 -> restart from 0
            {384, false, false, 128}, // 512 tokens: stop=511 == original stop -> resume from 128
            {440, false, false, 128}, // 568 tokens: later stop -> resume from 128
            {440, false, true, 128},  // 568 tokens with intermediate turn boundary at 260 -> dropped, resume from 128
            {1, true, false, 64},     // earlier checkpoint at 64 -> falls back to checkpoint instead of 128 or 0
            {20, true, false, 64},    // earlier checkpoint at 64 -> falls back to checkpoint
        };
        for (const Case& c : cases) {
            Harness h(2);
            YieldSession* s = h.sessions[(size_t) slot];

            std::vector<int32_t> long_prompt(512, 9);
            const auto do_yield = [&] {
                std::lock_guard<std::mutex> lk(h.rt->in_mu);
                h.rt->in_lines.push_back("BYIELD " + std::to_string(slot));
            };
            s->on_chunk = [&](int64_t, int) { do_yield(); };
            CHECK(h.admit_text(slot, long_prompt) == Flow::next);
            s->on_chunk = {};
            CHECK(h.rt->bs[(size_t) slot].partial && h.rt->bs[(size_t) slot].ids.size() == 128);
            CHECK(s->whole_from == 511 - kWindow);

            if (c.checkpoint) {
                ConvCheckpoint ck;
                ck.ids.assign(64, 9);
                ck.source = ConvCheckpoint::kTurnEnd;
                ck.used = 1;
                h.rt->bs[(size_t) slot].checks.push_back(std::move(ck));
            }

            std::vector<int32_t> next(h.rt->bs[(size_t) slot].ids);
            next.insert(next.end(), (size_t) c.extra, 7);
            if (c.add_turn_before_stop && next.size() > 262) {
                next[260] = kTurnTok;
                next[261] = kReplyRole;
            }
            s->chunks.clear();
            CHECK(h.admit_text(slot, next) == Flow::next);
            CHECK(h.rt->bs[(size_t) slot].active);
            CHECK(!s->chunks.empty() && s->chunks.front().first == c.expect_first_chunk_pos);
        }
    }

    // 2. Picture between two yields keeps whole_from in force: after text yield at 128 (stop 511) and image yield
    // at 144, a shorter prompt restarts from 0 (re-reading the picture), while a prompt reaching >= 511 continues at 144.
    for (const bool longer : {false, true}) {
        Harness h(2);
        YieldSession* s = h.sessions[0];
        const std::string handle = put_block(*h.rt, 16, 0xABCD);
        const auto man = dir / (longer ? "long.svm" : "short.svm");
        write_manifest(man, handle);

        const auto do_yield = [&] {
            std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BYIELD 0");
        };
        s->on_chunk = [&](int64_t, int) { do_yield(); };
        CHECK(h.admit_text(0, std::vector<int32_t>(512, 9)) == Flow::next);
        s->on_chunk = {};
        CHECK(h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 128 && s->whole_from == 495);

        std::vector<int32_t> img_prompt(512, 9);
        for (int i = 128; i < 144; ++i) img_prompt[(size_t) i] = kImagePad;
        s->on_image = do_yield;
        s->chunks.clear();
        CHECK(h.admit_geni(0, man, img_prompt) == Flow::next);
        s->on_image = {};
        CHECK(s->img_calls == 1);
        CHECK(h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 256 && s->whole_from == 495);

        std::vector<int32_t> follow = img_prompt;
        if (!longer) follow.resize(260);
        s->chunks.clear();
        CHECK(h.admit_geni(0, man, follow) == Flow::next);
        CHECK(h.rt->bs[0].active);
        CHECK(!s->chunks.empty() && s->chunks.front().first == (longer ? 256 : 0));
        CHECK(s->img_calls == (longer ? 1 : 2));
    }

    // 3. Non-zero kv_trim does not clear whole_from; kv_trim(0) does.
    {
        YieldSession s;
        s.whole_from = 495;
        s.pos_held = 256;
        s.kv_trim(128);
        CHECK(s.whole_from == 495 && !s.can_resume(128, 300));
        s.kv_trim(0);
        CHECK(s.whole_from == 0 && s.can_resume(0, 10));
    }

    if (g_fail) {
        std::printf("yielded_resume_test: FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("yielded_resume_test: ok\n");
    return 0;
}
