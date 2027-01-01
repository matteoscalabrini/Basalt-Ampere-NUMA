// tests/core/expert_tier_grow_test.cpp - async ExpertCache zeroing, whole-expert bulk restore/seed above kMaxPending,
// reclaim(restore=false)+grow_start ordering, and two-card overlapped grow_start/grow_finish.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
// Report a failed completion after the real sync drains the work, without poisoning the CUDA context for the retry.
static std::atomic_bool fail_bulk_sync = false;
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t stream);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    const cudaError_t result = __real_cudaStreamSynchronize(stream);
    if (result == cudaSuccess && fail_bulk_sync.exchange(false)) return cudaErrorUnknown;
    return result;
}
static std::atomic_int fail_event_sync = 0;   // the nth wait from now reports a failure
extern "C" cudaError_t __real_cudaEventSynchronize(cudaEvent_t event);
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t event) {
    const cudaError_t result = __real_cudaEventSynchronize(event);
    if (result == cudaSuccess && fail_event_sync > 0 && --fail_event_sync == 0) return cudaErrorUnknown;
    return result;
}
static std::atomic_int fail_h2d = 0;   // the nth host-to-device copy from now is refused at submission
static std::atomic_int fail_peer = 0;  // the nth copy on device 1 of fail_peer_kind is refused
static std::atomic<cudaMemcpyKind> fail_peer_kind{cudaMemcpyHostToDevice};
extern "C" cudaError_t __real_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t st);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t st) {
    int dev = 0;
    if (fail_peer > 0 && kind == fail_peer_kind.load() && cudaGetDevice(&dev) == cudaSuccess && dev == 1 && --fail_peer == 0)
        return cudaErrorInvalidValue;
    if (kind == cudaMemcpyHostToDevice && fail_h2d > 0 && --fail_h2d == 0) return cudaErrorInvalidValue;
    return __real_cudaMemcpyAsync(dst, src, n, kind, st);
}
#endif

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 4, kExperts = 48, kDim = 256, kQ4K = 12;
constexpr int kBaseTarget = 4, kTotalTarget = 40;   // 4 * 36 = 144 ext slots > kMaxPending (128)

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

bool verify_all_resident(core::ExpertTier& tier, int dev, const std::vector<uint8_t>& data, uint64_t blob,
                         int& out_resident) {
    CHECK(cudaSetDevice(dev) == cudaSuccess);
    std::vector<uint8_t> got((size_t) blob);
    out_resident = 0;
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source src = tier.locate(l, e);
            if (!src.dev) continue;
            ++out_resident;
            if (cudaMemcpy(got.data(), src.dev, (size_t) blob, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            const uint8_t* want = data.data() + ((size_t) l * kExperts + (size_t) e) * (size_t) blob;
            if (std::memcmp(got.data(), want, (size_t) blob) != 0) return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_grow_test: no GPU, skipped\n");
        return 77;
    }

    // 1. ExpertCache::open_sized with an explicit non-blocking zero_stream orders subsequent copies on that stream.
    {
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
        core::ExpertCache cache;
        std::string err;
        const std::vector<int64_t> sizes(8, 4096);
        CHECK(cache.open_sized(sizes, 2, 4, err, st));
        std::vector<uint8_t> pat(4096);
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = (uint8_t) ((i * 131 + 17) & 0xff);
        CHECK(cudaMemcpyAsync(cache.device_slot(0), pat.data(), pat.size(), cudaMemcpyHostToDevice, st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        std::vector<uint8_t> got0(4096, 0), got1(4096, 0xff);
        CHECK(cudaMemcpy(got0.data(), cache.device_slot(0), got0.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(got1.data(), cache.device_slot(1), got1.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(got0.data(), pat.data(), pat.size()) == 0);
        bool slot1_zero = true;
        for (uint8_t b : got1) slot1_zero = slot1_zero && (b == 0);
        CHECK(slot1_zero);
        cache.close();
        cudaStreamDestroy(st);
    }

    const uint64_t blob = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    const uint64_t aligned = (blob + 255) / 256 * 256;
    const uint64_t one_each = (uint64_t) kLayers * aligned;

    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_grow_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * (size_t) blob);
    Lcg rng{98765};
    for (uint8_t& b : data) b = (uint8_t) rng.next();
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    std::string err;
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaMallocHost((void**) &h_rows, (size_t) kDim * sizeof(float)) == cudaSuccess);

    auto make_spec = [&](int dev, bool keep_homes, const char* name) {
        core::ExpertTierSpec sp;
        sp.area = "basalt test";
        sp.name = name;
        sp.n_layers = kLayers;
        sp.n_expert = kExperts;
        sp.top_k = 2;
        sp.n_embd = kDim;
        sp.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l)
            sp.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        sp.path = path;
        sp.fd = fd;
        sp.range = core::FileRange(path, 0, data.size());
        sp.diag_tier_ram = kExperts;
        sp.diag_tier_vram = kTotalTarget;
        sp.keep_homes = keep_homes;
        sp.claims_per_row = 4;   // small claim_cap_ verifies bulk restore ignores per-token claim caps
        sp.gpus.mode = program::GpuMode::One;
        sp.gpus.cards.push_back({});
        sp.gpus.cards.back().device = dev;
        return sp;
    };

    auto open_with_ext = [&](core::ExpertTier& tier, int dev, bool keep_homes) -> bool {
        CHECK(cudaSetDevice(dev) == cudaSuccess);
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
        const uint64_t base_room = (uint64_t) kBaseTarget * one_each + one_each / 2;
        if (free_b <= base_room + (uint64_t) kTotalTarget * one_each) return false;
        core::ExpertTier::Reserve res;
        if (keep_homes) res.homes = free_b - base_room;
        else res.copies = free_b - base_room;
        res.beside_homes = 0;
        res.modules = 0;
        core::LoadPlan plan;
        std::string oerr;
        if (!tier.open(res, h_rows, plan, oerr)) {
            std::fprintf(stderr, "open dev %d failed: %s\n", dev, oerr.c_str());
            return false;
        }
        core::Loader ld;
        if (!ld.run(plan, oerr) || !tier.attach(oerr)) {
            std::fprintf(stderr, "attach dev %d failed: %s\n", dev, oerr.c_str());
            return false;
        }
        return true;
    };

    // 2. Single-card homes + ext (> 128 ext slots): shrink -> grow_start -> grow_finish restores exact bytes.
    {
        core::ExpertTier tier(make_spec(0, /*keep_homes=*/true, "grow-homes"));
        CHECK(open_with_ext(tier, 0, /*keep_homes=*/true));
        const int64_t full_slots = tier.slots();
        CHECK(full_slots == kLayers * kTotalTarget);
        // Set a small claim_cap_ via begin_token(1) before shrink/grow to verify bulk restore does not hit claim_cap_.
        tier.begin_token(1);
        int32_t warm[2] = {kBaseTarget, kBaseTarget + 1};
        core::ExpertTier::Lookup lk;
        for (int l = 0; l < kLayers; ++l) CHECK(tier.lookup(l, warm, 2, lk, err));
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
        // Put a non-profile expert in an ext slot so the retry must preserve the recall, not just reseed the profile.
        int32_t bases[kBaseTarget] = {0, 1, 2, 3};
        int32_t extra = kExperts - 1;
        CHECK(tier.lookup(0, bases, kBaseTarget, lk, err));
        for (int i = 0; i < 2; ++i) {
            tier.begin_token(1);
            CHECK(tier.lookup(0, &extra, 1, lk, err));
            tier.promote(0, lk);
            tier.settle();
        }
        CHECK(tier.locate(0, extra).dev != nullptr);
#endif
        tier.shrink();
        const int64_t base_slots = tier.slots();
        CHECK(base_slots > 0 && full_slots - base_slots > 128);
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
        CHECK(tier.locate(0, extra).dev == nullptr && tier.locate(0, extra).pinned != nullptr);
        tier.grow_start();
        fail_bulk_sync = true;
        CHECK(!tier.grow_finish());
        CHECK(!fail_bulk_sync && tier.slots() == base_slots);
        int base_resident = 0;
        CHECK(verify_all_resident(tier, 0, data, blob, base_resident));
        CHECK(base_resident == base_slots);
        CHECK(tier.lookup(0, &extra, 1, lk, err) && lk.dev[0] == nullptr && lk.host[0] != nullptr);
        CHECK(lk.host[0] && std::memcmp(lk.host[0], data.data() + (size_t) extra * blob, (size_t) blob) == 0);
#endif
        tier.grow_start();
        CHECK(tier.grow_finish());
        CHECK(tier.slots() == full_slots);
        int n_res = 0;
        CHECK(verify_all_resident(tier, 0, data, blob, n_res));
        CHECK(n_res == full_slots);
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
        CHECK(tier.locate(0, extra).dev != nullptr);
#endif
        for (int l = 0; l < kLayers; ++l) {
            CHECK(tier.lookup(l, warm, 2, lk, err));
            CHECK(lk.dev[0] != nullptr && lk.dev[1] != nullptr);
        }
    }

    // 3. Copies-only tier: lend_all -> reclaim(restore=false) -> grow_start -> grow_finish syncs stream-0 base zeroing.
    {
        core::ExpertTier tier(make_spec(0, /*keep_homes=*/false, "grow-copies"));
        CHECK(open_with_ext(tier, 0, /*keep_homes=*/false));
        const int64_t full_slots = tier.slots();
        CHECK(full_slots == kLayers * kTotalTarget);
        tier.shrink();
        CHECK(full_slots - tier.slots() > 128);
        tier.grow();
        tier.lend_all();
        CHECK(tier.slots() == 0);
        // Simulate a full card without allocating the remaining VRAM. The lend must survive until a later retry.
        tier.set_free_floor(1LL << 20);
        bool no_room = false;
        CHECK(!tier.reclaim(err, /*restore=*/true, &no_room));
        CHECK(no_room && !err.empty() && !tier.tier_failed() && tier.slots() == 0);
        CHECK(tier.closed_wanted(0) > tier.free_floor());
        CHECK(tier.locate(0, 0).dev == nullptr && tier.locate(0, 0).pinned != nullptr);
        tier.set_free_floor(-1);
        err.clear();
        CHECK(tier.reclaim(err, /*restore=*/false, &no_room));
        CHECK(!no_room);
        tier.grow_start();
        tier.grow_finish();
        CHECK(tier.slots() == full_slots);
        int n_res = 0;
        CHECK(verify_all_resident(tier, 0, data, blob, n_res));
        CHECK(n_res == full_slots);
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
        // A failed restore with enough room must never be reported as a capacity shortfall.
        tier.lend_all();
        no_room = true;
        fail_bulk_sync = true;
        CHECK(!tier.reclaim(err, /*restore=*/true, &no_room));
        CHECK(!fail_bulk_sync && !no_room && !err.empty());
#endif
    }

#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
    // 3b. Two promotions land in one lookup and the wait for the second fails: neither may be served, then or after settle().
    {
        auto spec = make_spec(0, false, "test-land-wait-failure");
        spec.n_layers = 1;
        spec.layers.resize(1);
        spec.diag_tier_vram = kBaseTarget;
        spec.admit_uses = 2;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        const bool open = tier.open({}, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
        CHECK(open);
        if (open) {
            const int ids[2] = {kExperts - 2, kExperts - 1};
            core::ExpertTier::Lookup lk;
            for (int r = 0; r < 2; ++r) {
                tier.begin_token(1);
                CHECK(tier.lookup(0, ids, 2, lk, err));
                tier.promote(0, lk);
                tier.mark_gap(nullptr);
                if (r == 0) tier.pump(0, 0);
            }
            fail_event_sync = 2;
            CHECK(!tier.lookup(0, ids, 2, lk, err) && tier.tier_failed() && fail_event_sync == 0);
            const auto served = [&] {
                return tier.residency_table()[(size_t) ids[0]] >= 0 || tier.residency_table()[(size_t) ids[1]] >= 0;
            };
            CHECK(!served());
            tier.settle();
            CHECK(!served());
        }
        fail_event_sync = 0;
        err.clear();
    }
    // 3c. A fetch whose copy is refused at submission keeps the expert on the CPU and never serves the slot.
    {
        auto spec = make_spec(0, false, "test-refused-fetch");
        spec.n_layers = 1;
        spec.layers.resize(1);
        spec.diag_tier_vram = kBaseTarget;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        const bool open = tier.open({}, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
        CHECK(open);
        if (open) {
            const int ids[2] = {kExperts - 2, kExperts - 1};
            core::ExpertTier::Lookup lk;
            tier.begin_token();
            CHECK(tier.lookup(0, ids, 2, lk, err) && !lk.dev[0] && !lk.dev[1] && lk.host[0] && lk.host[1]);
            fail_h2d = 1;
            tier.fetch(0, lk);
            CHECK(fail_h2d == 0 && tier.tier_failed());
            CHECK(!lk.dev[0] && !lk.dev[1] && lk.host[0] && lk.host[1] && !lk.fetched[0] && !lk.fetched[1]);
            const auto served = [&] {
                return tier.residency_table()[(size_t) ids[0]] >= 0 || tier.residency_table()[(size_t) ids[1]] >= 0;
            };
            CHECK(!tier.lookup(0, ids, 2, lk, err) && !served());
            tier.settle();
            CHECK(!served());
        }
        fail_h2d = 0;
        err.clear();
    }
    // 3d. Spill-path file read failure rolls back ram_idx_ so partial bytes are never served; retrying the same ID succeeds.
    {
        const std::string spath = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_spill_fault.bin";
        const size_t l0_bytes = (size_t) kExperts * (size_t) blob;
        {
            std::ofstream f(spath, std::ios::binary | std::ios::trunc);
            f.write((const char*) data.data(), (std::streamsize) l0_bytes);
        }
        const int sfd = platform::open_fd_utf8(spath);
        CHECK(sfd >= 0);
        if (sfd >= 0) {
            auto spec = make_spec(0, false, "test-spill-read-fault");
            spec.n_layers = 1;
            spec.layers.resize(1);
            spec.path = spath;
            spec.fd = sfd;
            spec.range = core::FileRange(spath, 0, l0_bytes);
            spec.diag_tier_vram = kBaseTarget;
            spec.diag_tier_ram = 4;   // force spill-path FileReads
            core::ExpertTier tier(spec);
            core::LoadPlan plan;
            core::Loader loader;
            const bool open = tier.open({}, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
            CHECK(open);
            if (open) {
                const int target = kExperts - 1;
                CHECK(tier.ram_table()[(size_t) target] < 0);
                // Truncate file before target's offset so the async spill read fails cleanly.
                {
                    std::ofstream f(spath, std::ios::binary | std::ios::trunc);
                    f.write((const char*) data.data(), (std::streamsize) ((size_t) (kExperts - 2) * (size_t) blob));
                }
                core::ExpertTier::Lookup lk;
                tier.begin_token();
                CHECK(tier.lookup(0, &target, 1, lk, err) && lk.reading[0]);
                // await_reads inside the next lookup must fail and clear ram_idx_[target].
                CHECK(!tier.lookup(0, &target, 1, lk, err));
                CHECK(tier.ram_table()[(size_t) target] < 0);
                err.clear();
                // Restore full file and retry the same expert ID: must re-read and serve intact bytes.
                {
                    std::ofstream f(spath, std::ios::binary | std::ios::trunc);
                    f.write((const char*) data.data(), (std::streamsize) l0_bytes);
                }
                CHECK(tier.lookup(0, &target, 1, lk, err) && lk.reading[0]);
                tier.settle();
                CHECK(tier.ram_table()[(size_t) target] >= 0);
                const uint8_t* got_blob = tier.locate(0, target).pinned;
                CHECK(got_blob != nullptr &&
                      std::memcmp(got_blob, data.data() + (size_t) target * (size_t) blob, (size_t) blob) == 0);
            }
            platform::close_fd(sfd);
        }
        err.clear();
    }
    // 3e. A second-card exchange piece refused at submission (D2H or H2D) fails the tier without publishing moves.
    if (n_dev >= 2) {
        uint64_t free1 = 0, total1 = 0;
        std::string why1;
        CHECK(cudaSetDevice(1) == cudaSuccess);
        const bool mem1_ok = core::device_memory(-1, free1, total1, why1);
        CHECK(cudaSetDevice(0) == cudaSuccess);
        const uint64_t keep1 = (uint64_t) 24 * one_each + (12ull << 20);
        if (mem1_ok && free1 > keep1) {
            for (const cudaMemcpyKind kind : {cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice}) {
                core::ExpertTierSpec sp = make_spec(0, /*keep_homes=*/false, "test-refused-peer-piece");
                sp.top_k = 6;
                sp.diag_tier_vram = 8;
                sp.admit_uses = 2;
                sp.share_stride = blob;
                sp.share_max_tokens = 16;
                sp.peer_reserve_mib = (int) ((free1 - keep1) >> 20);
                sp.gpus.mode = program::GpuMode::Peer;
                sp.gpus.cards.resize(2);
                sp.gpus.cards[1].device = 1;
                auto tier_p = std::make_unique<core::ExpertTier>(sp);
                auto& tier = *tier_p;
                core::LoadPlan plan;
                core::ExpertTier::Reserve res;
                bool ok = tier.open(res, h_rows, plan, err);
                if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
                CHECK(ok && tier.peer_homes() > 0);
                if (!ok) break;
                // In peer_shadow_ram mode swaps are H2D-only, so skip D2H when shadow RAM is active.
                if (tier.peer_shadow_ram() && kind == cudaMemcpyDeviceToHost) continue;
                const auto published = [&] {
                    std::vector<int32_t> v = tier.ram_table();
                    for (const auto& p : tier.peers()) v.insert(v.end(), p->residency().begin(), p->residency().end());
                    return v;
                };
                std::vector<std::vector<int32_t>> cold(kLayers);
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 0; e < kExperts; ++e)
                        if (tier.home_card(l, e) < 0 && !tier.locate(l, e).dev) cold[(size_t) l].push_back(e);
                Lcg r{99};
                bool refused = false;
                for (int t = 0; t < 1000 && !refused; ++t) {
                    tier.begin_token(1);
                    for (int l = 0; l < kLayers && !refused; ++l) {
                        const std::vector<int32_t>& c = cold[(size_t) l];
                        if (c.size() < 6) break;
                        int32_t ids[6];
                        for (int n = 0; n < 6;) {
                            const int32_t e = c[r.next() % c.size()];
                            if (std::find(ids, ids + n, e) == ids + n) ids[n++] = e;
                        }
                        core::ExpertTier::Lookup lk;
                        CHECK(tier.lookup(l, ids, 6, lk, err));
                        tier.promote(l, lk);
                        tier.mark_gap(nullptr);
                        const std::vector<int32_t> before = published();
                        fail_peer_kind = kind;
                        fail_peer = 1;
                        tier.pump(l, 3);
                        refused = fail_peer == 0;
                        fail_peer = 0;
                        if (!refused) continue;
                        CHECK(tier.tier_failed());
                        CHECK(published() == before);
                        tier.settle();
                        CHECK(published() == before);
                    }
                }
                CHECK(refused);
                err.clear();
            }
        }
    }
#endif

    // 4. Two-card overlapped grow_start/grow_finish.
    if (n_dev >= 2) {
        auto t0 = std::make_unique<core::ExpertTier>(make_spec(0, /*keep_homes=*/true, "grow-card0"));
        auto t1 = std::make_unique<core::ExpertTier>(make_spec(1, /*keep_homes=*/true, "grow-card1"));
        const bool ok0 = open_with_ext(*t0, 0, /*keep_homes=*/true);
        const bool ok1 = open_with_ext(*t1, 1, /*keep_homes=*/true);
        CHECK(ok0 && ok1);
        if (ok0 && ok1) {
            const int64_t s0 = t0->slots(), s1 = t1->slots();
            CHECK(cudaSetDevice(0) == cudaSuccess);
            t0->shrink();
            CHECK(s0 - t0->slots() > 128);
            CHECK(cudaSetDevice(1) == cudaSuccess);
            t1->shrink();
            CHECK(s1 - t1->slots() > 128);
            CHECK(cudaSetDevice(0) == cudaSuccess);
            t0->grow_start();
            CHECK(cudaSetDevice(1) == cudaSuccess);
            t1->grow_start();
            CHECK(cudaSetDevice(0) == cudaSuccess);
            t0->grow_finish();
            CHECK(cudaSetDevice(1) == cudaSuccess);
            t1->grow_finish();
            CHECK(t0->slots() == s0 && t1->slots() == s1);
            int n0 = 0, n1 = 0;
            CHECK(verify_all_resident(*t0, 0, data, blob, n0));
            CHECK(verify_all_resident(*t1, 1, data, blob, n1));
            CHECK(n0 == s0 && n1 == s1);
        }
        CHECK(cudaSetDevice(1) == cudaSuccess);
        t1.reset();
        CHECK(cudaSetDevice(0) == cudaSuccess);
        t0.reset();
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_grow_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
