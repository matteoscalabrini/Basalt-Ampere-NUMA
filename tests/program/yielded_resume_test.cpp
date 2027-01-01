// tests/program/yielded_resume_test.cpp - serving-side can_resume guards for a yielded prompt prefix (CPU only):
// a read that gave way after leaving late-layer rows short serves only a prompt ending at or past its own stop,
// drops intermediate checkpoint stops before that stop, falls back to earlier valid checkpoints for shorter prompts,
// and preserves the stop limit across images and non-zero KV trims.
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/progress.hpp"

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
#ifdef __linux__
#include <csignal>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#endif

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
    int fold_win = 1;
    int64_t fold_max = 128;
    int max_win = 1;
    int batch_cap = 16;
    bool measured = false;
    std::pair<int, int> routed{0, 0};
    int batch_calls = 0;
    int mixed_batch_calls = 0;
    int max_batch_rows_seen = 0;
    int max_reading_rows_seen = 0;
    bool* shared_tier_lent = nullptr;
    int* shared_tier_lends = nullptr;
    int* shared_tier_reclaims = nullptr;
    bool follow_flag = false;
    bool refuse_kv = false;
    bool enforce_kv_backed = false;
    int64_t kv_backed = 0;
    struct ChunkMeta { int64_t pos; int n; bool more; bool between; bool queued_more; };
    std::vector<ChunkMeta> chunk_meta;
    bool leaves_rows = true;
    int64_t whole_from = 0;
    int64_t pos_held = 0;
    int full_reads = 0;
    int img_calls = 0;
    int decode_calls = 0;
    std::vector<std::pair<int64_t, int>> chunks;
    int64_t restored_pos = -1;
    std::function<void(int64_t, int)> on_chunk;
    std::function<void()> on_image;
    std::function<void()> on_restore;

    int prefill_window_rows() const override { return grid; }
    int prefill_alone_rows() const override { return grid; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    int batch_rows() const override { return batch_cap; }
    int max_window() const override { return max_win; }
    int prompt_fold_window() const override { return fold_win; }
    int64_t prompt_fold_max_rows() const override { return fold_max; }
    bool measured_rounds() const override { return measured; }
    std::pair<int, int> routed_experts() const override { return routed; }
    basalt::model::Result decode_batch(basalt::model::ModelSession* const* ss,
                                       const basalt::model::DecodeRequest* reqs, int n) override {
        ++batch_calls;
        int sum = 0;
        bool saw_read = false, saw_dec = false;
        for (int i = 0; i < n; ++i) {
            sum += reqs[i].n_tokens;
            const bool reading = reqs[i].row_tokens == nullptr && reqs[i].n_tokens > 1;
            if (reading) {
                saw_read = true;
                max_reading_rows_seen = std::max(max_reading_rows_seen, reqs[i].n_tokens);
                if (reqs[i].next_token == nullptr)
                    return {basalt::model::Status::Error, "reading segment missing next_token"};
            } else {
                saw_dec = true;
            }
            if (auto r = ss[i]->decode_window(reqs[i]); !r.ok()) return r;
        }
        max_batch_rows_seen = std::max(max_batch_rows_seen, sum);
        if (sum > batch_cap) return {basalt::model::Status::Error, "batch_rows exceeded"};
        if (saw_read && saw_dec) ++mixed_batch_calls;
        return {};
    }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    void admissions_follow(bool more) override { follow_flag = more; }
    void end_prompt() override {
        if (shared_tier_lent && !follow_flag && *shared_tier_lent) {
            *shared_tier_lent = false;
            if (shared_tier_reclaims) ++(*shared_tier_reclaims);
        }
    }
    basalt::model::Result kv_back(int64_t positions) override {
        if (refuse_kv) return {basalt::model::Status::Refused, "injected pool refusal"};
        kv_backed = std::max(kv_backed, positions);
        return {};
    }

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
        if (shared_tier_lent && !*shared_tier_lent) {
            *shared_tier_lent = true;
            if (shared_tier_lends) ++(*shared_tier_lends);
        }
        chunks.emplace_back(r.pos, r.n_tokens);
        chunk_meta.push_back({r.pos, r.n_tokens, r.more, r.between, r.queued_more});
        if (on_chunk) on_chunk(r.pos, r.n_tokens);
        if (shared_tier_lent && ((!r.more && !r.queued_more) || r.between) && *shared_tier_lent) {
            *shared_tier_lent = false;
            if (shared_tier_reclaims) ++(*shared_tier_reclaims);
        }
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
        if (shared_tier_lent) CHECK(!*shared_tier_lent);
        if (enforce_kv_backed && r.pos + r.n_tokens > kv_backed)
            return {basalt::model::Status::Error, "decode window exceeds kv_backed"};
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
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        kv.clear();
        basalt::core::ConversationKv layer;
        layer.cells = positions;
        layer.page_size = 1;
        kv.push_back(std::move(layer));
        return {};
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t positions) override {
        if (on_restore) on_restore();
        restored_pos = positions;
        pos_held = positions;
        whole_from = 0;
        return {};
    }

    void kv_trim(int64_t positions) override {
        const int64_t keep = std::max<int64_t>(0, positions);
        if (kv_backed > keep) kv_backed = keep;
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

    explicit Harness(int n_slots = 2, int64_t max_ctx = 4096) {
        opts.max_context = max_ctx;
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

    Flow admit_text(int slot, const std::vector<int32_t>& ids, int64_t max_new = 4) {
        rt->solo_slot = -1;
        rt->admit_slot = slot;
        rt->admit_max_new = max_new;
        rt->line = "GEN 1 " + join_ids(ids);
        SessionRequest req(*rt);
        return req.execute();
    }

    uint64_t hold(const std::vector<int32_t>& ids) {
        Runtime::HeldPrompt prompt;
        prompt.ids = ids;
        return rt->hold_prompt(std::move(prompt));
    }

    int64_t admit_handle(int slot, uint64_t handle, bool more = false, int64_t outputs = 4) {
        {
            std::lock_guard<std::mutex> lock(rt->in_mu);
            rt->in_lines.push_back("BGEN " + std::to_string(slot) + " " + std::to_string(outputs) +
                (more ? " more=1" : "") + " #" + std::to_string(handle));
        }
        CHECK(rt->dispatch() == Flow::next);
        return rt->pp_from;
    }

    void finish_slots(int limit = 256) {
        int rounds = 0;
        while (rt->batch_running() && ++rounds <= limit) CHECK(rt->next_batch_window());
        CHECK(!rt->batch_running());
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

    // 3. Async NVMe disk restore beside running decode windows: running slot advances during disk read,
    // landed bytes advance, restore_reserved and checks_read clear on completion, and eviction pin / watchdog /
    // STOP semantics hold when the read blocks.
    {
        auto make_disk_image = [](const std::vector<int32_t>& ids) {
            basalt::core::SavedConversation saved;
            saved.live.ids = ids;
            saved.checkpoints.push_back(saved.live);
            basalt::core::ConversationKv kv;
            kv.cells = (int64_t) ids.size();
            kv.page_size = 1;
            kv.k.resize((size_t) ids.size() * 256);
            kv.k.visit(0, kv.k.size(), [](uint8_t* ptr, size_t n, size_t) {
                std::memset(ptr, 0x3c, n);
                return true;
            });
            saved.kv.push_back(std::move(kv));
            return saved;
        };
        const std::vector<int32_t> prompt(8193, 17);
        const std::vector<int32_t> prefix(prompt.begin(), prompt.end() - 1);
        {
            const std::string ddir = (dir / "disk-beside").string();
            Harness h(2, 16384);
            h.opts.conversation_cache_min_tokens = 0;
            h.opts.conversation_cache_min_free_mib = 0;
            h.opts.turn_token = -1;
            auto& store = h.rt->disk;
            std::string serr;
            CHECK(store.open(ddir, 17, 16 << 20, serr));
            CHECK(store.put(make_disk_image(prefix), 16 << 20));
            store.flush();
            std::vector<int32_t> other(128, 5);
            h.admit_handle(0, h.hold(other), true, 64);
            const int64_t before = h.rt->bs[0].p;
            int64_t at_restore = -1;
            h.sessions[1]->on_restore = [&] { at_restore = h.rt->bs[0].p; };
            CHECK(h.admit_handle(1, h.hold(prompt), false, 4) == 8192);
            CHECK(h.sessions[1]->restored_pos == 8192);
            CHECK(at_restore > before);
            CHECK(h.rt->restore_reserved == 0 && !h.rt->checks_read);
            CHECK(store.landed() > 0);
            h.finish_slots();
        }
#ifdef __linux__
        auto within = [](int ms, auto&& done) {
            for (; ms > 0 && !done(); --ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return done();
        };
        for (const bool stop : {false, true}) {
            const std::string hdir = (dir / (stop ? "disk-hang-stop" : "disk-hang")).string();
            uint64_t counted = 0;
            for (const bool sizing : {true, false}) {
                Harness h(2, 120000);
                h.opts.conversation_cache_min_tokens = 0;
                h.opts.conversation_cache_min_free_mib = 0;
                h.opts.turn_token = -1;
                auto& rt = *h.rt;
                auto& store = rt.disk;
                std::string serr;
                CHECK(store.open(hdir, 17, sizing ? (16 << 20) : counted * 3 / 2, serr));
                if (sizing) {
                    CHECK(store.put(make_disk_image(prefix), 16 << 20));
                    store.flush();
                    counted = store.stats().counted;
                    continue;
                }
                int fd = -1;
                for (const auto& f : std::filesystem::directory_iterator(hdir))
                    if (f.path().filename().string().find("-s") != std::string::npos)
                        fd = ::open(f.path().c_str(), O_RDWR | O_CLOEXEC);
                const auto old = std::signal(SIGIO, SIG_IGN);
                if (fd < 0 || ::fcntl(fd, F_SETLEASE, F_WRLCK) != 0) {
                    CHECK(fd >= 0);
                    std::puts("SKIP: this file system gives no lease");
                } else {
                    h.admit_handle(0, h.hold(std::vector<int32_t>(128, 5)), true, stop ? 100000 : 64);
                    auto second = make_disk_image(std::vector<int32_t>(8192, 23));
                    const auto beats = [] { return basalt::core::progress().beats.load(); };
                    bool waits = false, kept = false, as_meant = false;
                    std::thread other([&] {
                        waits = within(10000, [&] { return ::fcntl(fd, F_GETLEASE) != F_WRLCK; });
                        kept = !store.put(std::move(second), 16 << 20);
                        if (stop) {
                            rt.stop_req.store(true);
                            const uint64_t from = beats();
                            as_meant = within(5000, [&] { return beats() > from + 100; });
                        } else {
                            as_meant = within(50, [&] {
                                const uint64_t from = beats();
                                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                                return beats() == from;
                            });
                        }
                        ::fcntl(fd, F_SETLEASE, F_UNLCK);
                    });
                    const int64_t from = h.admit_handle(1, h.hold(prompt), false, 4);
                    other.join();
                    CHECK(waits);
                    CHECK(kept);
                    CHECK(as_meant);
                    if (!stop) CHECK(from == 8192);
                    rt.bs[0].stop = true;
                    h.finish_slots();
                }
                if (fd >= 0) ::close(fd);
                std::signal(SIGIO, old);
            }
        }
#endif
    }

    // 4. Non-zero kv_trim does not clear whole_from; kv_trim(0) does.
    {
        YieldSession s;
        s.whole_from = 495;
        s.pos_held = 256;
        s.kv_trim(128);
        CHECK(s.whole_from == 495 && !s.can_resume(128, 300));
        s.kv_trim(0);
        CHECK(s.whole_from == 0 && s.can_resume(0, 10));
    }

    // 5. prompt_fold_max_rows() and mixed prefill-in-decode-batch folding (w.reading + DraftCost packing).
    {
        // Default prompt_fold_max_rows() == 128: a 256-tok prompt with fold_win=16 is NOT folded.
        Harness h(2, 4096);
        h.opts.turn_token = -1;
        for (auto* s : h.sessions) {
            s->fold_win = 16;
            s->max_win = 6;
            s->batch_cap = 32;
            CHECK(s->basalt::model::ModelSession::prompt_fold_max_rows() == 128);
        }
        h.admit_handle(0, h.hold(std::vector<int32_t>(257, 11)), false, 4);
        CHECK(!h.sessions[0]->chunks.empty());
        CHECK(h.rt->bs[0].pend.empty());
        h.finish_slots();
    }
    {
        // With prompt_fold_max_rows() == 384 and fold_win == 16 (while max_window == 6, batch_rows == 32):
        // 256-tok prompt folds into BSlot::pend and rides inside mixed decode_batch windows alongside
        // 3 active decoding slots without exceeding batch_rows; 385-tok prompt stays on prefill_chunk.
        Harness h(4, 4096);
        h.opts.turn_token = -1;
        for (auto* s : h.sessions) {
            s->fold_win = 16;
            s->fold_max = 384;
            s->max_win = 6;
            s->batch_cap = 32;
            s->measured = true;
            s->routed = {384, 8};
        }
        // Start 3 active decoding slots (prompts > 384 so they start decoding immediately via prefill).
        for (int b = 0; b < 3; ++b) {
            h.admit_handle(b, h.hold(std::vector<int32_t>(400, 10 + b)), false, 64);
            CHECK(!h.sessions[(size_t) b]->chunks.empty());
            CHECK(h.rt->bs[(size_t) b].active && h.rt->bs[(size_t) b].pend.empty());
            // Give each decoding slot full speculative drafts to exercise DraftCost row budgeting.
            h.rt->bs[(size_t) b].n_dr = 5;
            for (int k = 0; k < 5; ++k) {
                h.rt->bs[(size_t) b].dr[k] = kGenTok;
                h.rt->bs[(size_t) b].dprob[k] = 0.99f;
            }
        }
        // Admit slot 3 with a 256-tok prompt (n = 257): must fold into pend with 0 prefill_chunk calls.
        h.admit_handle(3, h.hold(std::vector<int32_t>(257, 25)), false, 4);
        CHECK(h.sessions[3]->chunks.empty());
        CHECK(h.rt->bs[3].active && h.rt->bs[3].pend.size() == 256 && h.rt->bs[3].pend_check == 256);
        // Run one mixed batch round: all 4 slots must fit in one batch (<= 32 rows) with slot 3 reading 16 rows.
        h.sessions[0]->batch_calls = 0;
        h.sessions[0]->mixed_batch_calls = 0;
        h.sessions[0]->max_batch_rows_seen = 0;
        h.sessions[0]->max_reading_rows_seen = 0;
        CHECK(h.rt->next_batch_window());
        CHECK(h.sessions[0]->batch_calls == 1);
        CHECK(h.sessions[0]->mixed_batch_calls == 1);
        CHECK(h.sessions[0]->max_batch_rows_seen <= 32);
        CHECK(h.sessions[0]->max_reading_rows_seen == 16);
        CHECK(h.rt->bs[3].pend.size() == 240 && h.rt->bs[3].p == 16);
        // Finish all 4 slots; verify slot 3 saves its turn checkpoint at 256 and produces its reply.
        h.finish_slots(128);
        bool saw_cp_256 = false;
        for (const auto& ck : h.rt->bs[3].checks)
            if (ck.ids.size() == 256) saw_cp_256 = true;
        CHECK(saw_cp_256);
        // Boundary check: 385-tok delta (n = 386) exceeds fold_max=384 and uses prefill_chunk.
        h.sessions[3]->chunks.clear();
        h.admit_handle(3, h.hold(std::vector<int32_t>(386, 29)), false, 4);
        CHECK(!h.sessions[3]->chunks.empty());
        CHECK(h.rt->bs[3].pend.empty());
        h.finish_slots(64);
    }
    {
        // 5b. Reading-slot KV backing after preemption (swap_out/swap_in) when fold_win > max_win,
        // plus --reproducible mixed-batch packing.
        Harness h(4, 4096);
        h.opts.turn_token = -1;
        h.opts.reproducible = true;
        for (auto* s : h.sessions) {
            s->fold_win = 16;
            s->fold_max = 384;
            s->max_win = 6;
            s->batch_cap = 32;
            s->enforce_kv_backed = true;
        }
        for (int b = 0; b < 3; ++b) {
            h.admit_handle(b, h.hold(std::vector<int32_t>(400, 30 + b)), false, 64);
            h.rt->bs[(size_t) b].n_dr = 5;
            for (int k = 0; k < 5; ++k) { h.rt->bs[(size_t) b].dr[k] = kGenTok; h.rt->bs[(size_t) b].dprob[k] = 0.99f; }
        }
        h.admit_handle(3, h.hold(std::vector<int32_t>(257, 35)), false, 4);
        h.sessions[0]->batch_calls = 0;
        h.sessions[0]->max_batch_rows_seen = 0;
        CHECK(h.rt->next_batch_window());
        CHECK(h.sessions[0]->batch_calls == 1 && h.sessions[0]->max_batch_rows_seen <= 32);
        CHECK(h.rt->bs[3].p == 16 && h.rt->bs[3].pend.size() == 240);
        // Preempt reading slot 3 (kv_trim(0) zeroes kv_backed) and verify swap_in + next_batch_window
        // back >= p + 16 (32) rather than p + max_window (22).
        CHECK(h.rt->swap_out(3));
        CHECK(h.rt->bs[3].swapped && h.sessions[3]->kv_backed == 0);
        CHECK(h.rt->next_batch_window());
        CHECK(!h.rt->bs[3].swapped && h.sessions[3]->kv_backed >= 32 && h.rt->bs[3].p == 32);
        h.finish_slots(128);
    }

    // 6. PrefillRequest::queued_more signaling and airtight kept-prompt reclaim across STOP/timeout/BWAIT/non-request/fold.
    {
        // 6a. Multi-chunk prompt continuing between chunks sets queued_more=true on chunk 1 and false on final chunk.
        bool lent = false;
        int lends = 0, reclaims = 0;
        Harness h(2, 4096);
        h.opts.turn_token = -1;
        for (auto* s : h.sessions) {
            s->grid = 128;
            s->shared_tier_lent = &lent;
            s->shared_tier_lends = &lends;
            s->shared_tier_reclaims = &reclaims;
        }
        h.admit_handle(0, h.hold(std::vector<int32_t>(64, 1)), false, 64);
        CHECK(!lent);
        h.sessions[1]->chunk_meta.clear();
        lends = 0; reclaims = 0;
        h.admit_handle(1, h.hold(std::vector<int32_t>(300, 2)), false, 4);
        CHECK(h.sessions[1]->chunk_meta.size() >= 2);
        CHECK(h.sessions[1]->chunk_meta.front().more && h.sessions[1]->chunk_meta.front().between &&
              h.sessions[1]->chunk_meta.front().queued_more);
        CHECK(!h.sessions[1]->chunk_meta.back().more && !h.sessions[1]->chunk_meta.back().queued_more);
        CHECK(!lent && lends == reclaims && lends >= 2);
        h.finish_slots(128);
    }
    auto wire_tier = [](Harness& h, bool& lent, int& lends, int& reclaims, int grid_sz = 512) {
        h.opts.turn_token = -1;
        for (auto* s : h.sessions) {
            s->grid = grid_sz;
            s->shared_tier_lent = &lent;
            s->shared_tier_lends = &lends;
            s->shared_tier_reclaims = &reclaims;
        }
    };
    {
        // 6b. Back-to-back batch_first BGEN 1 (more=1) -> BGEN 2 keeps tier open (1 lend), then reclaims cleanly.
        bool lent = false; int lends = 0, reclaims = 0;
        Harness h(3, 4096); wire_tier(h, lent, lends, reclaims);
        h.admit_handle(1, h.hold(std::vector<int32_t>(200, 3)), /*more=*/true, 4);
        CHECK(h.sessions[1]->chunk_meta.size() == 1 && h.sessions[1]->chunk_meta[0].queued_more);
        CHECK(lent && lends == 1 && reclaims == 0);
        h.admit_handle(2, h.hold(std::vector<int32_t>(200, 4)), /*more=*/false, 4);
        CHECK(h.sessions[2]->chunk_meta.size() == 1 && !h.sessions[2]->chunk_meta[0].queued_more);
        CHECK(!lent && lends == 1 && reclaims == 1);
        h.finish_slots(64);
    }
    {
        // 6c. Another BGEN already queued in in_lines (without more=1) sets queued_more=true on batch_first slot.
        bool lent = false; int lends = 0, reclaims = 0;
        Harness h(3, 4096); wire_tier(h, lent, lends, reclaims);
        const uint64_t h1 = h.hold(std::vector<int32_t>(200, 5));
        const uint64_t h2 = h.hold(std::vector<int32_t>(200, 6));
        { std::lock_guard<std::mutex> lk(h.rt->in_mu);
          h.rt->in_lines.push_back("BGEN 1 4 #" + std::to_string(h1));
          h.rt->in_lines.push_back("BGEN 2 4 #" + std::to_string(h2)); }
        CHECK(h.rt->dispatch() == Flow::next);
        CHECK(h.sessions[1]->chunk_meta.size() == 1 && h.sessions[1]->chunk_meta[0].queued_more);
        CHECK(lent && lends == 1 && reclaims == 0);
        CHECK(h.rt->dispatch() == Flow::next);
        CHECK(h.sessions[2]->chunk_meta.size() == 1 && !h.sessions[2]->chunk_meta[0].queued_more);
        CHECK(!lent && lends == 1 && reclaims == 1);
        h.finish_slots(64);
    }
    {
        // 6d. admit_hold (more=1) timeout: dispatch() reclaims kept prompt BEFORE next_batch_window().
        bool lent = false; int lends = 0, reclaims = 0;
        Harness h(3, 4096); wire_tier(h, lent, lends, reclaims);
        h.admit_handle(1, h.hold(std::vector<int32_t>(200, 7)), /*more=*/true, 4);
        CHECK(lent && lends == 1 && reclaims == 0);
        CHECK(h.rt->dispatch() == Flow::next);
        CHECK(!lent && reclaims == 1);
        h.finish_slots(64);
    }
    {
        // 6e. Mid-chunk STOP on more=1 request reclaims tier cleanly.
        bool lent = false; int lends = 0, reclaims = 0;
        Harness h(3, 4096); wire_tier(h, lent, lends, reclaims);
        h.sessions[1]->on_chunk = [&](int64_t, int) { h.rt->stop_req.store(true); };
        h.admit_handle(1, h.hold(std::vector<int32_t>(200, 8)), /*more=*/true, 4);
        CHECK(!lent && lends == 1 && reclaims == 1);
    }
    {
        // 6f. Follow-up BWAIT (kv_back Refused) reclaims tier kept by previous more=1 request.
        bool lent = false; int lends = 0, reclaims = 0;
        Harness h(3, 4096); wire_tier(h, lent, lends, reclaims);
        h.admit_handle(1, h.hold(std::vector<int32_t>(200, 9)), /*more=*/true, 4);
        CHECK(lent && lends == 1 && reclaims == 0);
        h.sessions[2]->refuse_kv = true;
        h.admit_handle(2, h.hold(std::vector<int32_t>(200, 10)), /*more=*/false, 4);
        CHECK(!lent && reclaims == 1);
        h.finish_slots(64);
    }
    {
        // 6g. Non-request control command (BSTOP) after more=1 reclaims tier cleanly.
        bool lent = false; int lends = 0, reclaims = 0;
        Harness h(3, 4096); wire_tier(h, lent, lends, reclaims);
        h.admit_handle(1, h.hold(std::vector<int32_t>(200, 11)), /*more=*/true, 4);
        CHECK(lent && lends == 1 && reclaims == 0);
        { std::lock_guard<std::mutex> lk(h.rt->in_mu); h.rt->in_lines.push_back("BSTOP 1"); }
        CHECK(h.rt->dispatch() == Flow::next);
        CHECK(!lent && reclaims == 1);
        h.finish_slots(64);
    }
    {
        // 6h. Follow-up folded request (<= fold_max, skips prefill_chunk) reclaims tier kept by previous slot.
        bool lent = false; int lends = 0, reclaims = 0;
        Harness h(3, 4096); wire_tier(h, lent, lends, reclaims);
        for (auto* s : h.sessions) { s->fold_win = 16; s->fold_max = 384; s->max_win = 6; s->batch_cap = 32; }
        h.admit_handle(1, h.hold(std::vector<int32_t>(400, 12)), /*more=*/true, 64);
        CHECK(lent && lends == 1 && reclaims == 0);
        h.admit_handle(2, h.hold(std::vector<int32_t>(257, 13)), /*more=*/false, 4);
        CHECK(h.sessions[2]->chunks.empty() && !lent && reclaims == 1);
        h.finish_slots(128);
    }
    {
        // 6i. Queued solo GEN -> GEN and non-folded BGEN 0 (more=1) must NEVER leave tier lent during decode().
        bool lent = false; int lends = 0, reclaims = 0;
        Harness h(2, 4096); wire_tier(h, lent, lends, reclaims);
        const uint64_t g0 = h.hold(std::vector<int32_t>(200, 14));
        const uint64_t g1 = h.hold(std::vector<int32_t>(200, 15));
        { std::lock_guard<std::mutex> lk(h.rt->in_mu);
          h.rt->in_lines.push_back("GEN 4 #" + std::to_string(g0));
          h.rt->in_lines.push_back("GEN 4 #" + std::to_string(g1)); }
        CHECK(h.rt->dispatch() == Flow::next);
        CHECK(!h.sessions[0]->chunk_meta.empty() && !h.sessions[0]->chunk_meta.back().queued_more && !lent);
        CHECK(h.rt->dispatch() == Flow::next && !lent);
        h.sessions[0]->chunk_meta.clear();
        h.admit_handle(0, h.hold(std::vector<int32_t>(200, 16)), /*more=*/true, 4);
        CHECK(!h.sessions[0]->chunk_meta.empty() && !h.sessions[0]->chunk_meta.back().queued_more && !lent);
        h.finish_slots(64);
    }
    {
        // 6j. more=1 followed by a request hitting prompt_first_windows releases kept prompt before decode windows.
        bool lent = false; int lends = 0, reclaims = 0;
        Harness h(3, 4096); wire_tier(h, lent, lends, reclaims, 256);
        h.admit_handle(0, h.hold(std::vector<int32_t>(128, 17)), /*more=*/true, 32);
        CHECK(!lent);
        h.admit_handle(1, h.hold(std::vector<int32_t>(128, 18)), /*more=*/true, 32);
        CHECK(lent);
        // Slot 2 prompt (600 >= grid 256) triggers first_turn_fresh -> prompt_first_windows -> next_batch_window().
        h.admit_handle(2, h.hold(std::vector<int32_t>(600, 19)), /*more=*/false, 4);
        CHECK(!lent && h.rt->bs[0].p > 128);
        h.finish_slots(128);
    }

    if (g_fail) {
        std::printf("yielded_resume_test: FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("yielded_resume_test: ok\n");
    return 0;
}
