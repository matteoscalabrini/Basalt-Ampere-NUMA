// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"

#include <cstdio>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

static void early_experts() {
    using Plan = EarlyExperts;
    constexpr int n = Plan::kSlots;
    CHECK(Plan::limit(-32, false) == 0 && Plan::limit(0, false) == 0 && Plan::limit(31, false) == 0);
    CHECK(Plan::limit(32, false) == 1 && Plan::limit(32 * n - 1, false) == n - 1);
    CHECK(Plan::limit(32 * n, false) == n && Plan::limit(kHomeChunk, false) == n);
    CHECK(Plan::limit(32, true) == 0 && Plan::limit(kHomeChunk, true) == 0);
    // A repeated prediction can claim only one destination, even with a partially filled buffer.
    uint8_t src[2 * n] = {}, dst[n] = {};
    Plan partial;
    for (int i = 0; i < n; ++i) partial.slots[i].dst = dst + i;
    partial.slots[0] = {7, src + 7, dst};
    partial.slots[1] = {7, src + 7, dst + 1};
    partial.slots[2] = {4, src + 4, dst + 2};
    partial.match({1, 7, 9}, 3);
    CHECK(partial.slots[1].ready(0, 7, src + 7));
    CHECK(partial.slots[1].dst == dst);
    for (int i = 0; i < n; ++i) {
        if (i != 1) CHECK(!partial.slots[i].src);
        for (int j = 0; j < i; ++j) CHECK(partial.slots[i].dst != partial.slots[j].dst);
    }
    // The row budget can end the first launch before the expert limit. The next launch uses the other buffer.
    for (int first : {1, 4, kStageExperts - 1, kStageExperts}) {
        Plan plan;
        std::vector<int> used;
        for (int i = 0; i < n; ++i) {
            used.push_back(i);
            plan.slots[i] = {n - i - 1, src + n - i - 1, dst + i};
        }
        plan.match(used, first);
        for (int i = 0; i < n; ++i) {
            const auto& slot = plan.slots[i];
            const int e = i < first ? i : i - kStageExperts + first;
            if (i < first || i >= kStageExperts) {
                CHECK(slot.ready(i / kStageExperts, e, src + e));
                CHECK(slot.dst == dst + n - 1 - e);
            } else {
                CHECK(!slot.src && slot.dst);
            }
            for (int j = 0; j < i; ++j) CHECK(slot.dst != plan.slots[j].dst);
        }
    }
    // Even IDs are predicted in reverse order. Odd IDs need their own free slots.
    for (int count : {0, 1, kStageExperts - 1, kStageExperts, kStageExperts + 1, n - 1, n, n + 1}) {
        std::vector<int> used;
        for (int e = 0; e < count; ++e) used.push_back(e);
        Plan plan;
        for (int i = 0; i < n; ++i) {
            const int e = 2 * (n - i - 1);
            plan.slots[i] = {e, src + e, dst + i};
        }
        plan.match(used, std::min(count, kStageExperts));
        bool taken[n] = {};
        for (int i = 0; i < n; ++i) {
            const auto& slot = plan.slots[i];
            CHECK(slot.dst != nullptr);
            if (!slot.dst) continue;
            const auto at = slot.dst - dst;
            CHECK(at >= 0 && at < n && !taken[at]);
            if (at >= 0 && at < n) taken[at] = true;
            const int group = i / kStageExperts;
            const bool hit = i < count && i % 2 == 0;
            CHECK(slot.ready(group, i, src + i) == hit);
            if (hit) CHECK(at == n - 1 - i / 2);
            CHECK(!slot.ready(group, i, src + i + 1));  // changed RAM backing
            CHECK(!slot.ready(group, i + 1, src + i));  // short first launch
            CHECK(!slot.ready(group + 2, i, src + i));  // reused stage
        }
    }
}

static void cpu_small() {
    using Ids = std::vector<int>;
    static const uint8_t blob[100] = {};
    const auto ram = [](int e) { return blob + e; };
    const auto rows = [](std::initializer_list<int> n) {
        std::vector<std::vector<int32_t>> by;
        for (int c : n) by.emplace_back((size_t) c);
        return by;
    };
    const Ids used = {0, 1, 2, 3, 4, 5};
    const auto by = rows({1, 1, 3, 9, 9, 9});
    const auto take = [&](int pinned, int cap, int most, const EarlyExperts* early = nullptr) {
        return cpu_small_experts(used, by, pinned, cap, most, early, ram);
    };
    CHECK(take(6, 100, 8) == Ids({0, 1}));
    CHECK(take(7, 100, 8) == Ids({0, 1}));
    CHECK(take(8, 100, 8) == Ids({0, 1, 2}));
    CHECK(take(100, 4, 8) == Ids({0, 1}));
    CHECK(take(100, 5, 8) == Ids({0, 1, 2}));
    CHECK(take(100, 100, 9).size() == 6);
    CHECK(take(100, 100, 0).empty());
    // Early-staged expert is skipped (matching both expert ID and source pointer); mismatched pointer is not skipped.
    EarlyExperts early;
    early.slots[5].expert = 0;
    early.slots[5].src = blob;
    CHECK(take(6, 100, 8, &early) == Ids({1, 2}));
    early.slots[5].src = blob + 1;
    CHECK(take(6, 100, 8, &early) == Ids({0, 1}));
    // Both staging groups scanned; shared source pointer does not exclude other experts or consume budget.
    EarlyExperts both;
    both.slots[0] = {0, blob, nullptr};
    both.slots[EarlyExperts::kSlots - 1] = {2, blob, nullptr};
    const auto shared = [](int) { return blob; };
    CHECK(cpu_small_experts({0, 1, 2, 3}, rows({1, 1, 1, 1}), 4, 2, 1, &both, shared) == Ids({1, 3}));
    CHECK(cpu_small_experts({0, 1, 2}, rows({3, 2, 1}), 100, 100, 8, nullptr,
                            [&](int e) { return e == 1 ? nullptr : ram(e); }) == Ids({2, 0}));

    // NUMA co-exec policy: respects max_experts, row_cap, job_max_t job splitting, and skips early copies in both groups.
    const auto nby = rows({4, 5, 9, 10, 12});   // with job_max_t=8 -> 1, 1, 2, 2, 2 jobs
    CHECK(cpu_numa_experts({0, 1, 2, 3, 4}, nby, 4, 100, 16, 4, 8, nullptr, ram) == Ids({0, 1, 2}));
    CHECK(cpu_numa_experts({0, 1, 2, 3, 4}, nby, 2, 100, 16, 10, 8, nullptr, ram) == Ids({0, 1}));
    EarlyExperts nearly;
    nearly.slots[0] = {0, blob + 0, nullptr};
    nearly.slots[EarlyExperts::kSlots - 1] = {2, blob + 2, nullptr};
    CHECK(cpu_numa_experts({0, 1, 2, 3, 4}, nby, 4, 100, 16, 4, 8, &nearly, ram) == Ids({1, 3}));
    // Reproducible mode passes early=nullptr and retains the fixed selection.
    CHECK(cpu_numa_experts({0, 1, 2, 3, 4}, nby, 4, 100, 16, 4, 8, nullptr, ram) == Ids({0, 1, 2}));
    // Non-NUMA experts (ram returns nullptr) are excluded.
    CHECK(cpu_numa_experts({0, 1, 2}, rows({2, 2, 2}), 4, 100, 16, 10, 8, nullptr,
                           [&](int e) { return e == 1 ? nullptr : ram(e); }) == Ids({0, 2}));
}

int main() {
    early_experts();
    cpu_small();
    constexpr uint64_t GiB = 1ull << 30;
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        const auto resumes = [&](int64_t pos, int64_t held, int64_t stop) { return may_resume(pos, held, stop, whole, kWin); };
        CHECK(resumes(kStop, kStop, kStop + 1) && resumes(whole, kStop, kStop));
        CHECK(!resumes(whole - 1, kStop, kStop) && !resumes(cut, kStop, kStop) && !resumes(1, kStop, kStop));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(resumes(cut, cut, kStop) && resumes(0, kStop, 1));
        // a read given up at 8192 goes on to its own stop or a later one; a sooner stop and a decode step need the rows left short
        CHECK(resumes(8192, 8192, kStop) && resumes(8192, 8192, kStop + 5000));
        CHECK(!resumes(8192, 8192, kStop - 1) && !resumes(8192, 8192, 8200));
        CHECK(!may_decode(8192, whole) && may_decode(kStop, whole) && may_decode(0, whole) && may_decode(8192, 0));
    }
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;

    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    CHECK(engram_scratch_rows(kMinChunk) == 5 * kMinChunk);
    CHECK(engram_scratch_rows(kGridChunk) == 5120);
    CHECK(engram_scratch_rows(kMaxChunk) == kMaxChunk);
    CHECK(engram_stripe(kMinChunk) == kMinChunk);
    CHECK(engram_stripe(kHomeChunk) == 1024);
    CHECK(engram_stripe(kMaxChunk) == 3072);
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) ==
          per_token_bytes(d) * 4096 - 1024ull * d.n_embd * sizeof(float));
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == kShortChunk * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    // Short read 1025..2048 planned for its own length: one 2048 chunk when room holds it, degrades cleanly to kShortChunk.
    CHECK(plan_chunk(d, chunk_bytes(d, 2048, 1500) + kShortMargin, kShortMargin, std::max(kShortChunk, 1500)).chunk == 2048);
    CHECK(plan_chunk(d, chunk_bytes(d, 1024, 1500) + kShortMargin, kShortMargin, std::max(kShortChunk, 1500)).chunk == kShortChunk);
    CHECK(plan_chunk(d, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, std::max(kShortChunk, 42)).chunk == kShortChunk);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    {
        Dims flash = d;
        flash.n_expert = 384;
        CHECK(stage_rows(6, 8192, 384) == 12288);
        CHECK(stage_rows(6, 4096, 384) == kStageRows);
        CHECK(stage_rows(6, 16384, 384) == kStageRows);
        CHECK(stage_rows(6, 8192, 256) == kStageRows);
        CHECK(fixed_bytes(flash, 8192) + (100ull << 20) < fixed_bytes(flash, 4096));
        CHECK(workspace_bytes(flash, 4096) < workspace_bytes(flash, 8192));
        const auto budget = workspace_bytes(flash, 8192) + kMargin;
        CHECK(plan_chunk(flash, budget, kMargin, 32000).chunk == 8192);
        CHECK(plan_chunk(flash, budget - 1, kMargin, 32000).chunk == 4096);
    }
    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kMaxChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2).chunk == kMaxChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2 + 1).chunk == kMaxChunk);
    // the staged groups count from the pairs a chunk of this prompt holds
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + ahead_bytes(d));
    // a chunk that fits only without its staged groups does not fit
    const int64_t pairs_chunk = (kAheadPairs + d.n_used - 1) / d.n_used;
    CHECK(chunk_bytes(d, (int) pairs_chunk, kLong) == workspace_bytes(d, (int) pairs_chunk) + ahead_bytes(d));
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);
    // the batched attention is a prompt workspace: it counts in every chunk, so the room a tier leaves beside a short
    // read (the short chunk's workspaces and kShortMargin) holds it, and a chunk is never planned without it
    {
        Dims a = d;
        a.attn_fixed_bytes = 600ull << 20;
        a.attn_token_bytes = 10272;
        CHECK(workspace_bytes(a, kShortChunk) ==
              workspace_bytes(d, kShortChunk) + a.attn_fixed_bytes + a.attn_token_bytes * kShortChunk);
        CHECK(workspace_bytes(a, 8192) - workspace_bytes(a, 4096) == per_token_bytes(a) * 4096 - 1024ull * a.n_embd * sizeof(float));
        CHECK(plan_chunk(a, workspace_bytes(a, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk == kShortChunk);
        CHECK(plan_chunk(a, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk < kShortChunk);
    }

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);

    // Engram layer ordering: picture rows skip Engram completely (nothing staged or timed); text rows sort & filter by n_run
    {
        const std::vector<int> layers = {15, 1, -1, 25};
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/true).empty());
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/false) == (std::vector<size_t>{1, 0, 3}));
        CHECK(engram_layer_order(layers, 21, /*picture_rows=*/false) == (std::vector<size_t>{1, 0}));
        CHECK(engram_layer_order(layers, 10, /*picture_rows=*/false) == (std::vector<size_t>{1}));
        CHECK(engram_layer_order(layers, 1, /*picture_rows=*/false).empty());
        CHECK(engram_layer_order({}, 40, /*picture_rows=*/false).empty());
    }

    // Reopened chunk planning: cap at remaining tokens so short trailing chunks stay beside the warm VRAM tier
    {
        CHECK(plan_chunk_tokens(0, 10000, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 5904, 4096, true) == 5904);
        CHECK(plan_chunk_tokens(10000, 1808, 1808, false) == 1808);
        CHECK(plan_chunk_tokens(4500, 404, 404, false) == 404);
        CHECK(plan_chunk_tokens(4500, 34, 34, false) == 34);
        CHECK(plan_chunk_tokens(10000, 0, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(596, 4904, 4096, true) == 4904);
        CHECK(plan_chunk_tokens(596, 4096, 4096, false) == 4096);
        CHECK(plan_chunk_tokens(4500, 100, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 4096, true) == 4096);
        CHECK(plan_chunk_tokens(1000, 0, 4096, true) == 4096);
    }

    // STQ peer prefill load balancing: symmetric peer-heavy pulls largest-ne experts to main;
    // main-heavy hands smallest-ne RAM experts to peer; zero/invalid rates safely no-op.
    {
        const double link = 63.0e9, rows = 2.1e6;
        const uint64_t blob = 9500000ull;
        // 1) Peer holds 200 large experts, main has 0 VRAM / 80 RAM experts -> pulls largest-ne from peer
        std::vector<StqPeerItem> peer_heavy(200, {300, blob});
        for (size_t i = 0; i < 40; ++i) peer_heavy[i].rows = 800;
        std::vector<StqPeerItem> ram_light(80, {150, blob});
        const StqPeerSplit s1 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_heavy, ram_light);
        CHECK(s1.pull_from_peer > 0);
        CHECK(s1.give_from_ram == 0);
        // 2) Main holds 240 RAM experts, peer holds only 40 -> hands smallest-ne RAM experts to peer
        std::vector<StqPeerItem> peer_small(40, {180, blob});
        std::vector<StqPeerItem> ram_heavy(240, {220, blob});
        const StqPeerSplit s2 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s2.pull_from_peer == 0);
        CHECK(s2.give_from_ram > 0 && s2.give_from_ram < ram_heavy.size());
        // 3) Asymmetric weak peer (1/4 compute) receives fewer RAM experts than symmetric peer
        const StqPeerSplit s3 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, peer_small, ram_heavy);
        CHECK(s3.give_from_ram < s2.give_from_ram);
        // 4) Non-positive rates safely return 0 moves
        const StqPeerSplit s4 =
            plan_stq_peer_split(0.0, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s4.pull_from_peer == 0 && s4.give_from_ram == 0);
        // 5) Peer-side reduction: with VRAM-resident main + peer-heavy experts, pulls fewer than unreduced (P2P capped at [T])
        const StqPeerSplit s5_unred = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                          0.0, peer_heavy, {}, /*peer_reduce=*/false);
        const StqPeerSplit s5_red = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                        0.0, peer_heavy, {}, /*peer_reduce=*/true);
        CHECK(s5_red.pull_from_peer < s5_unred.pull_from_peer);
        // 6) Split-mode offload (empty peer_items, main-VRAM items with from_ram=false): offloads ~35-50% to idle partner
        std::vector<StqPeerItem> split_vram(384, {340, blob, /*from_ram=*/false});
        const StqPeerSplit s6 = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, {},
                                                    split_vram, /*peer_reduce=*/true);
        CHECK(s6.pull_from_peer == 0);
        CHECK(s6.give_from_ram > 100 && s6.give_from_ram < 250);
        // 7) Split-mode with weaker partner offloads fewer experts than symmetric partner
        const StqPeerSplit s7 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, {}, split_vram, /*peer_reduce=*/true);
        CHECK(s7.give_from_ram < s6.give_from_ram);
    }

    // STQ peer prefill reserve: covers at least the smallest chunk candidate's footprint + runtime slack + tier slack
    // across both uniform and mixed-rate v8 packs (issue #2622).
    {
        StqPeerDims sp;
        sp.n_embd = 5120;
        sp.n_ff = 1536;
        sp.max_tokens = kMaxChunk;
        sp.max_rows = (int64_t) kMaxChunk * 8;
        sp.max_blob_bytes = 10ull << 20;
        sp.fused_scratch_bytes = 2ull << 20;
        sp.fused_plan_bytes = 64;

        const uint64_t fp_min = stq_peer_footprint(sp, kStqPeerMinChunkRows);
        const uint64_t fp_max = stq_peer_footprint(sp, 2048);
        const uint64_t res = stq_peer_reserve_bytes(sp);
        CHECK(fp_min > (448ull << 20));   // the old flat 448 MiB constant was already smaller than footprint(512)
        CHECK(fp_max > fp_min);
        CHECK(res == fp_min + kStqPeerSlackBytes + kStqPeerTierSlackBytes);
        // After open_slots/allocator overhead up to kStqPeerTierSlackBytes, open()'s check still passes.
        CHECK(res - kStqPeerTierSlackBytes >= fp_min + kStqPeerSlackBytes);

        // Larger mixed-rate v8 blob grows the reserve by 2 * delta (double-buffered d_blob_[2]).
        StqPeerDims v8 = sp;
        v8.max_blob_bytes = 35ull << 20;
        CHECK(stq_peer_reserve_bytes(v8) - res == 2 * (v8.max_blob_bytes - sp.max_blob_bytes));

        // Optional peer-side reduction buffers grow footprint(with_acc=true) without changing the required reserve.
        const uint64_t fp_acc = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/true);
        const uint64_t acc_delta = (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 4 + 2 * (uint64_t) sp.max_rows * 4;
        CHECK(fp_acc == fp_min + acc_delta);
        CHECK(stq_peer_reserve_bytes(sp) == res);

        // FP16-only activation mode halves d_x_ and omits the FP32-only fused scratch/plan buffers.
        const uint64_t fp_f16 = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/false, /*fp16_x=*/true);
        const uint64_t f16_save =
            (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 2 + sp.fused_scratch_bytes + sp.fused_plan_bytes;
        CHECK(fp_min - fp_f16 == f16_save);

        // Tight peer VRAM geometry: 5120 x 2304, 16384-token chunk, 11 MiB max blob, with available peer VRAM slightly
        // below the FP32 512-row footprint + slack. Without fp16_x fallback open() declines; with allow_fp16_x=true it
        // opens at full 2048 chunk_rows without costing any peer decode slots.
        StqPeerDims ds = sp;
        ds.n_ff = 2304;
        ds.max_blob_bytes = 11ull << 20;
        const uint64_t avail_tight = 562ull << 20;
        const uint64_t ds_fp32_min = stq_peer_footprint(ds, kStqPeerMinChunkRows, false, false);
        CHECK(ds_fp32_min + kStqPeerSlackBytes > avail_tight);
        const StqPeerConfig no_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/false);
        CHECK(no_fb.chunk_rows == 0);
        const StqPeerConfig with_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(with_fb.chunk_rows == 2048);
        CHECK(!with_fb.with_acc);
        CHECK(with_fb.fp16_x);

        // When ample VRAM is free, FP32 d_x_ is still chosen (unchanged behavior).
        const StqPeerConfig ample = stq_peer_pick_config(ds, 1024ull << 20, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(ample.chunk_rows == 2048);
        CHECK(!ample.fp16_x);

        // With enable_reduce=true, keeps peer-side reduction via fp16_x when FP32+acc would spill over avail.
        const uint64_t fp_acc_f16 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/true);
        const uint64_t fp_acc_f32 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/false);
        CHECK(fp_acc_f16 < fp_acc_f32);
        const StqPeerConfig red_fb =
            stq_peer_pick_config(ds, fp_acc_f16 + kStqPeerSlackBytes, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(red_fb.chunk_rows == 512);
        CHECK(red_fb.with_acc);
        CHECK(red_fb.fp16_x);

        // Truly insufficient VRAM still declines cleanly.
        const StqPeerConfig oom = stq_peer_pick_config(ds, 128ull << 20, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(oom.chunk_rows == 0);

        // Invalid dimensions yield 0.
        StqPeerDims bad = sp;
        bad.max_tokens = 0;
        CHECK(stq_peer_footprint(bad, kStqPeerMinChunkRows) == 0);
        CHECK(stq_peer_reserve_bytes(bad) == 0);
        CHECK(stq_peer_pick_config(bad, 1024ull << 20, true, true).chunk_rows == 0);
    }

    // Wide MXFP8 attention pieces: no growth at kAttnSub, 4K in / 2K out for >= 4K chunks.
    {
        const AttnPieces a0 = attn_pieces(false, false, 8192);
        CHECK(a0.in == kAttnSub && a0.out == kAttnSub);
        const AttnPieces a1 = attn_pieces(true, true, 1024);
        CHECK(a1.in == 1024 && a1.out == 1024);
        const AttnPieces a2 = attn_pieces(true, true, 2048);
        CHECK(a2.in == 2048 && a2.out == 2048);
        const AttnPieces a4 = attn_pieces(true, true, 8192);
        CHECK(a4.in == kAttnWideIn && a4.out == kAttnWideOut);

        Dims dm{};
        dm.n_embd = 5120;
        dm.n_used = 8;
        dm.n_expert = 384;
        dm.n_ff_exp = 2048;
        dm.expert_blob_bytes = 18ull << 20;
        dm.attn_fixed_bytes = 300ull << 20;
        const uint64_t base_1k = fixed_bytes(dm, 1024);
        const uint64_t base_4k = fixed_bytes(dm, 4096);
        dm.attn_in_bytes = (512ull + 1280ull) * 4ull;
        dm.attn_out_bytes = 8192ull * 4ull;
        CHECK(fixed_bytes(dm, 1024) == base_1k);
        const uint64_t want_delta = dm.attn_in_bytes * 3072ull + dm.attn_out_bytes * 1024ull + 4ull * 3072ull;
        CHECK(fixed_bytes(dm, 4096) == base_4k + want_delta);
    }

    // Shared short-prompt workspace reuse and AttnBatch cacheability boundaries.
    {
        CHECK(short_prefill_reusable(true, kShortChunk, 256));
        CHECK(short_prefill_reusable(true, kShortChunk, kShortChunk));
        CHECK(short_prefill_reusable(true, kShortChunk, 1536));
        CHECK(short_prefill_reusable(true, kShortChunk, kShortPrompt));
        CHECK(short_prefill_reusable(true, kShortPrompt, 1536));
        CHECK(short_prefill_reusable(true, 512, 256));
        CHECK(short_prefill_reusable(true, 512, 512));
        CHECK(!short_prefill_reusable(true, 512, 1024));
        CHECK(!short_prefill_reusable(true, 512, kShortPrompt));
        CHECK(!short_prefill_reusable(false, kShortChunk, 512));
        CHECK(!short_prefill_reusable(true, 0, 256));
        CHECK(!short_prefill_reusable(true, kShortChunk, 0));

        CHECK(!attn_batch_cacheable(0));
        CHECK(!attn_batch_cacheable(-1));
        CHECK(attn_batch_cacheable(256));
        CHECK(attn_batch_cacheable(kShortChunk));
        CHECK(attn_batch_cacheable(kShortPrompt));
        CHECK(attn_batch_cacheable(kGridChunk));
        CHECK(!attn_batch_cacheable(kGridChunk + 1));
        CHECK(!attn_batch_cacheable(kMaxChunk));

        // Burst-kept lent workspace reuse across queued short and grid-sized prompts.
        CHECK(shared_prefill_reusable(true, false, kShortChunk, 700));
        CHECK(!shared_prefill_reusable(false, false, kShortChunk, 3000));
        CHECK(shared_prefill_reusable(true, true, kShortChunk, 813));
        CHECK(shared_prefill_reusable(true, true, kShortChunk, 1536));
        CHECK(!shared_prefill_reusable(false, true, kShortChunk, 3000));
        CHECK(shared_prefill_reusable(true, true, kGridChunk, 813));
        CHECK(shared_prefill_reusable(false, true, kGridChunk, 3000));
        CHECK(shared_prefill_reusable(false, true, kGridChunk, 8192));
        CHECK(shared_prefill_reusable(true, false, 512, 700));
        CHECK(shared_prefill_reusable(true, false, 512, 1536));
        CHECK(shared_prefill_reusable(true, false, 256, 700));
        CHECK(!shared_prefill_reusable(true, false, 256, 1536));
        CHECK(shared_prefill_reusable(true, true, 512, 700));

        // Pre-lend minimum chunk allows short prompts (<= kShortPrompt) to try smaller chunks beside the warm
        // tier before lending, while 2K-4K+ long prompts still require their full power-of-two target.
        CHECK(pre_lend_min_chunk(642, true) == kMinChunk);
        CHECK(pre_lend_min_chunk(813, true) == kMinChunk);
        CHECK(pre_lend_min_chunk(1024, true) == kMinChunk);
        CHECK(pre_lend_min_chunk(1536, true) == 512);
        CHECK(pre_lend_min_chunk(2048, true) == 512);
        CHECK(pre_lend_min_chunk(2900, false) == 4096);
        CHECK(pre_lend_min_chunk(4096, false) == 4096);
        CHECK(pre_lend_min_chunk(8192, false) == kHomeChunk);
        CHECK(pre_lend_min_chunk(16384, false) == kHomeChunk);

        // Lend target avoids double-counting free_floor and keeps short-prompt lends compact.
        Dims dl{};
        dl.n_embd = 5120; dl.n_used = 6; dl.n_expert = 384; dl.n_ff_exp = 2304;
        dl.expert_blob_bytes = 11ull << 20; dl.attn_fixed_bytes = 370ull << 20;
        const uint64_t floor_512 = 512ull << 20;
        const uint64_t tp_128 = 128ull << 20;
        const uint64_t s_lend = lend_target_bytes(dl, 642, floor_512, tp_128, /*short_lend=*/true);
        const uint64_t l_lend = lend_target_bytes(dl, 642, floor_512, tp_128, /*short_lend=*/false);
        CHECK(s_lend + floor_512 == chunk_bytes(dl, 1024, 642) + floor_512 + tp_128 + (128ull << 20));
        CHECK(l_lend + floor_512 == chunk_bytes(dl, 1024, 642) + kMargin + tp_128 + (256ull << 20));
        CHECK(s_lend < l_lend);
        // Short lend caps chunk target at kShortChunk (1024) even for 1K-2K prompts to minimize expert evictions.
        CHECK(lend_target_bytes(dl, 1536, floor_512, tp_128, true) + floor_512 ==
              chunk_bytes(dl, kShortChunk, 1536) + floor_512 + tp_128 + (128ull << 20));
        // With zero floor, short lend still covers kShortMargin + slack.
        CHECK(lend_target_bytes(dl, 642, 0, 0, true) == chunk_bytes(dl, 1024, 642) + kShortMargin + (128ull << 20));
    }

    // Mixed reading+decoding batch folding policy, segment caps, compact head packing, and drafter stage target.
    {
        CHECK(prompt_fold_limit(0) == 0);
        CHECK(prompt_fold_limit(1) == 0);
        CHECK(prompt_fold_limit(2) == 128);
        CHECK(prompt_fold_limit(5) == 128);
        CHECK(prompt_fold_limit(6) == 256);
        CHECK(prompt_fold_limit(15) == 256);
        CHECK(prompt_fold_limit(16) == 320);
        CHECK(prompt_fold_limit(23) == 320);
        CHECK(prompt_fold_limit(24) == 384);
        CHECK(prompt_fold_limit(32) == 384);

        CHECK(batch_seg_max_rows(32, 6, 24) == 6);
        CHECK(batch_seg_max_rows(32, 32, 32) == 32);
        CHECK(batch_seg_max_rows(32, 16, 8) == 8);
        CHECK(batch_seg_max_rows(32, 0, 16) == 1);

        // Decoding-only batch -> full_contiguous fast path.
        {
            const int r0[] = {0, 6, 12, 18};
            const int nr[] = {6, 6, 6, 6};
            const int hd[] = {6, 6, 6, 6};
            const BatchHeadPlan bp = plan_batch_heads(r0, nr, hd, 4);
            CHECK(bp.total_rows == 24 && bp.total_head == 24 && bp.full_contiguous);
            CHECK(bp.head_off[0] == 0 && bp.head_off[3] == 18);
            CHECK(bp.src_row0[0] == 0 && bp.src_row0[3] == 18);
        }
        // Mixed 1 reading (6 rows -> 1 head) + 3 decoding (6 rows each -> 6 heads each).
        {
            const int r0[] = {0, 6, 12, 18};
            const int nr[] = {6, 6, 6, 6};
            const int hd[] = {1, 6, 6, 6};
            const BatchHeadPlan bp = plan_batch_heads(r0, nr, hd, 4);
            CHECK(bp.total_rows == 24 && bp.total_head == 19 && !bp.full_contiguous);
            CHECK(bp.head_off[0] == 0 && bp.src_row0[0] == 5);
            CHECK(bp.head_off[1] == 1 && bp.src_row0[1] == 6);
            CHECK(bp.head_off[2] == 7 && bp.src_row0[2] == 12);
            CHECK(bp.head_off[3] == 13 && bp.src_row0[3] == 18);
        }
        // Mixed decoding + middle reading (head == 0) + decoding.
        {
            const int r0[] = {0, 4, 12};
            const int nr[] = {4, 8, 3};
            const int hd[] = {4, 0, 3};
            const BatchHeadPlan bp = plan_batch_heads(r0, nr, hd, 3);
            CHECK(bp.total_rows == 15 && bp.total_head == 7 && !bp.full_contiguous);
            CHECK(bp.head_off[0] == 0 && bp.src_row0[0] == 0);
            CHECK(bp.head_off[1] == 4 && bp.src_row0[1] == 12);
            CHECK(bp.head_off[2] == 4 && bp.src_row0[2] == 12);
        }
        // Reading-only batch with head == 0 skips head completely.
        {
            const int r0[] = {0, 6};
            const int nr[] = {6, 6};
            const int hd[] = {0, 0};
            const BatchHeadPlan bp = plan_batch_heads(r0, nr, hd, 2);
            CHECK(bp.total_rows == 12 && bp.total_head == 0 && !bp.full_contiguous);
        }
        // Drafter staging prefers the last decoding segment over a reading segment.
        {
            const bool d1[] = {true, false, true, false};
            CHECK(batch_stage_drafter_seg(d1, 4) == 2);
            const bool d2[] = {false, false, false};
            CHECK(batch_stage_drafter_seg(d2, 3) == 2);
            const bool d3[] = {true, true};
            CHECK(batch_stage_drafter_seg(d3, 2) == 1);
        }
    }

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
