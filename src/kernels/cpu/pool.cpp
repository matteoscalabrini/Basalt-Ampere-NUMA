// src/kernels/cpu/pool.cpp - the CPU expert pool.  Read pool.hpp first; it explains the protocol.
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/platform/numa.hpp"

#include <cmath>
#include <cstring>
#include <unordered_set>
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/pool_balance.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels::cpu {

struct ExpertPool::Exl3PoolBuf {
    Exl3Act g_act[MAXT];
    Exl3Act u_act[MAXT];
    Exl3Act d_act[MAXT];
    std::atomic<uint8_t> g_state[MAXT];   // 0 = idle, 1 = prepping, 2 = ready
    std::atomic<uint8_t> u_state[MAXT];
};

namespace {
constexpr uint64_t pack_head(uint32_t epoch, uint32_t n, uint32_t i) {
    return ((uint64_t) epoch << 32) | ((uint64_t) n << 16) | (uint64_t) i;
}

struct NativeBatchGate {
    std::binary_semaphore& sem;
    void lock() { sem.acquire(); }
    void unlock() { sem.release(); }
};
}  // namespace

std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity) {
    return detect_cpu_topology(skip_first, affinity).worker_cores;
}

int auto_pool_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota, PoolAffinity affinity) {
    int n = worker_cores;
    if (hybrid && affinity != PoolAffinity::All) {
        // The P-cores but the host's.  The auto affinity adds every E-core: they run the expert kernels slower, but a
        // layer's CPU share is split into many small tasks, so each one still shortens it.
        n = std::max(1, p_cores - 1);
        if (affinity == PoolAffinity::Auto) n = std::min(n + e_cores, worker_cores);   // never past the free cores
    }
    // A CPU quota throttles the whole group once spent: the workers and the host thread together must fit it.
    if (cpu_quota > 0) {
        const int fit = std::max(1, (int) cpu_quota - 1);
        if (fit < n) n = fit;
    }
    return std::max(1, n);
}

int auto_pool_low_workers(int worker_cores, int p_cores, int e_cores, bool hybrid, double cpu_quota) {
    const int low = auto_pool_workers(worker_cores, p_cores, e_cores / 2, hybrid, cpu_quota, PoolAffinity::Auto);
    return low < auto_pool_workers(worker_cores, p_cores, e_cores, hybrid, cpu_quota, PoolAffinity::Auto) ? low : 0;
}

PoolCount start_pool_workers(int given, bool affinity_given, PoolAffinity affinity) {
    if (given > 0) return {given};
    const CpuTopology topo = detect_cpu_topology(true);
    const PoolAffinity pick = !affinity_given || affinity == PoolAffinity::Auto ? PoolAffinity::Auto
                              : affinity == PoolAffinity::PCores               ? PoolAffinity::PCores
                                                                               : PoolAffinity::All;
    const int cores = (int) topo.worker_cores.size();
    const double quota = cgroup_cpu_quota();
    const int n = auto_pool_workers(cores, topo.p_cores, topo.e_cores, topo.is_hybrid, quota, pick);
    if (affinity_given) return {n};
    return {n, auto_pool_low_workers(cores, topo.p_cores, topo.e_cores, topo.is_hybrid, quota)};
}

namespace {
/// The clock of one wait: the time is read every 1024 spins, and `progress` (any number that changes when the wait is
/// getting somewhere) restarts it.  `expired` is true once ExpertPool::kStall has passed without any.  It is armed by its
/// first reading, so it does not depend on how many spins that takes to come round.
class StallClock {
public:
    bool expired(uint32_t progress) {
        if ((++spins_ & 1023u) != 0) return false;
        const auto now = std::chrono::steady_clock::now();
        if (!armed_ || progress != seen_) {
            armed_ = true;
            seen_ = progress;
            t0_ = now;
            return false;
        }
        return now - t0_ > ExpertPool::kStall;
    }

private:
    uint32_t spins_ = 0, seen_ = 0;
    bool armed_ = false;
    std::chrono::steady_clock::time_point t0_{};
};

std::atomic<const ExpertPool*> g_diag_pool{nullptr};
void diag_active_pool(std::FILE* f) {
    if (const ExpertPool* p = g_diag_pool.load()) p->diag(f);
}
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

uint32_t ExpertPool::count_parked() const {
    uint32_t p = 0;
    for (int i = 0; i < n_; ++i) {
        const int32_t s = wstate_[(size_t) i].v.load(std::memory_order_acquire);
        if (s == kParked || s == kSleeping) ++p;
    }
    return p;
}

void ExpertPool::diag(std::FILE* f) const {
    const uint64_t h = head_.load();
    std::fprintf(f, "  expert pool: epoch %u, batch epoch %u: %u of %u jobs claimed, %u done; %u of %d workers parked, "
                    "%u sleeping; mode %d\n", epoch_.load(), (uint32_t) (h >> 32), (uint32_t) h & 0xffffu,
                 (uint32_t) (h >> 16) & 0xffffu, done_.load(), count_parked(), n_, sleepers_.load(),
                 mode_.load(std::memory_order_relaxed));
    std::fprintf(f, "  expert pool active workers: %d\n", active_.load());
    std::fprintf(f, "  expert pool threads:");
    for (int i = 0; i < n_; ++i) {
        const int32_t s = wstate_[(size_t) i].v.load();
        if (s == kParked) std::fprintf(f, " w%d=parked", i);
        else if (s == kSleeping) std::fprintf(f, " w%d=sleeping", i);
        else if (s == kBetween) std::fprintf(f, " w%d=draining", i);
        else std::fprintf(f, " w%d=job%d", i, s);
    }
    const int32_t hs = hstate_.load();
    const char* hn = hs == kIdle ? "idle" : hs == kWaitParked ? "waiting for the workers to park"
                   : hs == kWaitDone ? "waiting for the jobs to finish" : "running a job";
    std::fprintf(f, "; host %s", hn);
    if (hs >= 0) std::fprintf(f, " %d", hs);
    std::fprintf(f, " for %lld ms\n", (long long) (now_ms() - hstate_ms_.load()));
}

ExpertPool::ExpertPool(int n_workers, PoolAffinity affinity)
    : affinity_(affinity), topo_(detect_cpu_topology(true, affinity)) {
    n_ = n_workers;
    if (n_ < 1) n_ = 1;
    active_.store(n_);
    wstate_.reset(new WorkerState[(size_t) n_]);
    for (int i = 0; i < n_; ++i) wstate_[(size_t) i].v.store(kBetween, std::memory_order_relaxed);
    hstate_ms_.store(now_ms());
    g_diag_pool.store(this);
    basalt::core::diag_pool_fn().store(&diag_active_pool);
    split_multi_.resize((size_t) kMaxSplitMulti);
    fused_.reset(new FusedExpert[(size_t) kMaxSplitMulti]);
    threads_.reserve((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        threads_.emplace_back([this, i] { worker(i); });
    }
    bool numa_pinned = false;
    if (basalt::platform::numa_shard_enabled() && !topo_.is_hybrid && n_ >= 2) {
        std::unordered_set<int> phys_set(topo_.worker_cores.begin(), topo_.worker_cores.end());
        if (topo_.host_core >= 0) phys_set.insert(topo_.host_core);
        const int reserve_cpu = topo_.host_core >= 0 ? topo_.host_core : 0;
        const auto discovered = basalt::platform::discover_numa_nodes(kMaxNuma);
        std::vector<int> node_ids;
        std::vector<std::vector<int>> node_cpus;
        int host_grp = -1;
        for (const auto& nd : discovered) {
            std::vector<int> cpus;
            bool has_host = false;
            for (int c : nd.cpus) {
                if (c == reserve_cpu) has_host = true;
                if (c != reserve_cpu && phys_set.count(c)) cpus.push_back(c);
            }
            if (!cpus.empty()) {
                if (has_host) host_grp = (int) node_ids.size();
                node_ids.push_back(nd.node_id);
                node_cpus.push_back(std::move(cpus));
            }
        }
        int total_avail = 0;
        for (const auto& v : node_cpus) total_avail += (int) v.size();
        const int G = (int) node_ids.size();
        // Every NUMA group must own at least one worker so mode 10 barriers can never wait on an empty group.
        if (G >= 2 && G <= kMaxNuma && n_ >= G && total_avail >= n_) {
            std::vector<int> take((size_t) G, 0);
            int left = n_;
            while (left > 0) {
                bool progressed = false;
                for (int g = 0; g < G && left > 0; ++g) {
                    if (take[(size_t) g] < (int) node_cpus[(size_t) g].size()) {
                        ++take[(size_t) g];
                        --left;
                        progressed = true;
                    }
                }
                if (!progressed) break;
            }
            bool all_nonempty = (left == 0);
            for (int g = 0; g < G && all_nonempty; ++g) {
                if (take[(size_t) g] <= 0) all_nonempty = false;
            }
            if (all_nonempty) {
                numa_G_ = G;
                numa_group_.assign((size_t) n_, 0);
                numa_lid_.assign((size_t) n_, 0);
                numa_gsize_.assign((size_t) n_, 1);
                int wi = 0;
                for (int g = 0; g < G; ++g) {
                    numa_node_id_[g] = node_ids[(size_t) g];
                    numa_first_cpu_[g] = node_cpus[(size_t) g][0];
                    numa_gsize_arr_[g] = take[(size_t) g];
                    for (int l = 0; l < take[(size_t) g]; ++l, ++wi) {
                        numa_group_[(size_t) wi] = g;
                        numa_lid_[(size_t) wi] = l;
                        numa_gsize_[(size_t) wi] = take[(size_t) g];
                        (void) basalt::platform::pin_thread_to_cpus(threads_[(size_t) wi], {node_cpus[(size_t) g][(size_t) l]});
                    }
                }
                int max_take = 0;
                for (int g = 0; g < G; ++g) max_take = (std::max)(max_take, take[(size_t) g]);
                const char* ha_env = std::getenv("BASALT_NUMA_HOST_ASSIST");
                const bool ha_ok = !(ha_env && ha_env[0] == '0');
                if (ha_ok && host_grp >= 0 && take[(size_t) host_grp] < max_take) {
                    numa_host_group_ = host_grp;
                    numa_host_cpu_ = reserve_cpu;
                }
                numa_pinned = true;
                if (numa_host_group_ >= 0) {
                    basalt::log::info("basalt",
                                      "expert pool: NUMA %d-node static pinning active (%d workers, host core %d assists node %d)",
                                      numa_G_, n_, reserve_cpu, numa_node_id_[numa_host_group_]);
                } else {
                    basalt::log::info("basalt", "expert pool: NUMA %d-node static pinning active (%d workers, host core %d free)",
                                      numa_G_, n_, reserve_cpu);
                }
            }
        }
    }
    if (!numa_pinned && !topo_.is_hybrid && n_ > 1) {
        std::vector<int> allowed = topo_.worker_cores;
        if (topo_.host_core >= 0) allowed.push_back(topo_.host_core);
        const int hcpu = basalt::platform::current_cpu();
        const auto plan = plan_l3_worker_groups(n_, hcpu >= 0 ? hcpu : topo_.host_core,
                                                basalt::platform::cpu_l3_groups(), allowed);
        for (size_t i = 0; i < plan.size(); ++i)
            (void) basalt::platform::pin_thread_to_cpus(threads_[i], plan[i]);
    }
}

ExpertPool::ExpertPool(PoolCount n, PoolAffinity affinity) : ExpertPool(n.workers, affinity) {
    if (n.low >= 1 && n.low < n_) {
        tune_low_ = n.low;
        basalt::log::info("basalt", "expert pool: comparing %d and %d workers over %d warm-up and %d measured "
                          "CPU decode batches", tune_low_, n_, kTuneRuns, kTuneRuns * kTuneBlocks);
    }
}

ExpertPool::~ExpertPool() {
    const ExpertPool* self = this;
    g_diag_pool.compare_exchange_strong(self, nullptr);
    idle_stop();
    stop_.store(true, std::memory_order_release);
    // wake the workers above the active count (they wait for a change of it, not of the epoch)
    active_.store(n_, std::memory_order_release);
    active_.notify_all();
    // Bump the epoch so a PARKED worker notices the stop flag rather than sleeping through it.
    publish();
    for (auto& t : threads_) t.join();
    for (int g = 0; g < kMaxNuma; ++g) {
        if (numa_ff_local_[g] != nullptr) {
            basalt::platform::free_numa_bound(numa_ff_local_[g], numa_ff_local_bytes_);
            numa_ff_local_[g] = nullptr;
        }
        if (numa_fd_rep_[g] != nullptr) {
            basalt::platform::free_numa_bound(numa_fd_rep_[g], numa_fd_rep_bytes_);
            numa_fd_rep_[g] = nullptr;
        }
    }
    numa_ff_local_bytes_ = 0;
    numa_fd_rep_bytes_ = 0;
    if (tune_low_ > 0)
        basalt::log::info("basalt", "expert pool: comparison unfinished at shutdown (%d of %d CPU decode batches)",
                          tune_run_, kTuneRuns * (1 + kTuneBlocks));
}

void ExpertPool::publish() {
    // Both sides are seq_cst, and that is the whole lost-wakeup argument: a worker going to sleep does
    // `sleepers_++` and then reads `epoch_`, the host does `epoch_++` and then reads `sleepers_`.  In one total
    // order at least one of them sees the other's write - the worker sees the new epoch and does not sleep, or
    // the host sees the sleeper and notifies under the mutex the worker holds until it is inside `wait`.
    // On x86 the fetch_add is a locked xadd either way, so this costs the token path nothing.
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) != 0) {
        std::lock_guard<std::mutex> lk(sleep_mu_);
        sleep_cv_.notify_all();
    }
}

void ExpertPool::worker(int id) {
    uint32_t seen = 0;
    // Mark parked on entry so wait_parked() sees every worker ready before any set_active_workers/split_by_groups.
    wstate_[(size_t) id].v.store(kParked, std::memory_order_release);
    for (;;) {
        // Park: wait for work with _mm_pause and zero shared atomic writes (per-worker 64B-aligned wstate_ stays
        // exclusive in this core's L1D). Defer reading steady_clock until 64 pause spins pass so back-to-back layers
        // skip the vDSO clock read completely.
        std::chrono::steady_clock::time_point parked_at{};
        std::chrono::steady_clock::time_point yield_at{};
        bool armed = false;
        uint32_t spins = 0;
        while (epoch_.load(std::memory_order_acquire) == seen) {
            if (stop_.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (!armed) {
                parked_at = now;
                yield_at = now + kYieldEvery;
                armed = true;
            }
            if (now - parked_at < spin_before_sleep_) {
                if (now >= yield_at) {
                    std::this_thread::yield();
                    yield_at = now + kYieldEvery;
                }
                continue;
            }
            std::unique_lock<std::mutex> lk(sleep_mu_);
            wstate_[(size_t) id].v.store(kSleeping, std::memory_order_release);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            sleep_cv_.wait(lk, [&] {
                return epoch_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_relaxed);
            });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
            wstate_[(size_t) id].v.store(kParked, std::memory_order_release);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        // acquire: the batch this epoch published (`head`, and the description before it) is visible from here
        seen = epoch_.load(std::memory_order_acquire);
        // An inactive worker stays counted as parked and claims nothing.  It blocks until the active count reaches it:
        // spinning through every epoch would take power and cores from the active ones, and sleeping on `sleep_cv_`
        // would have every publish notify it.  Back in the park it joins the batches from the next epoch on.
        if (id >= active_.load(std::memory_order_acquire)) {
            for (int a; id >= (a = active_.load(std::memory_order_acquire)) && !stop_.load(std::memory_order_acquire);)
                active_.wait(a, std::memory_order_acquire);
            // Back to the park for the NEXT published epoch: with `seen` left at the epoch this worker went inactive
            // in, the park would pass at once and drain a batch already done while the host writes the next one.
            seen = epoch_.load(std::memory_order_acquire);
            continue;
        }

        // Drain: each worker's own 64B-aligned state tracks park/busy without cross-socket RMW contention.
        wstate_[(size_t) id].v.store(kBetween, std::memory_order_release);
        drain(id, seen);
        wstate_[(size_t) id].v.store(kParked, std::memory_order_release);
    }
}

int ExpertPool::claim(uint32_t epoch) {
    uint64_t h = head_.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;               // not the batch this thread woke for
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n) return -1;                                       // exhausted
        if (head_.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire))
            return (int) i;
    }
}

uint32_t ExpertPool::begin_batch(int n) {
    if (n < 0 || n > 0xffff) {
        basalt::log::error("basalt", "expert pool batch of %d jobs is out of range", n);
        std::abort();
    }
    // Every job of the previous batch has completed (`wait_done`), and a claim of it can no longer succeed, so
    // nothing adds to `done` until this batch's first claim - which the release below orders after the reset.
    done_.store(0, std::memory_order_relaxed);
    const uint32_t e = epoch_.load(std::memory_order_relaxed) + 1;   // only the host bumps the epoch
    head_.store(pack_head(e, (uint32_t) n, 0), std::memory_order_release);
    publish();
    return e;
}

void ExpertPool::stalled() {
    // releases the GPU's wait on this layer's flag, then leaves: a fault report would hold the process and its device
    // memory while it is written
    basalt::core::end_engine(basalt::core::kStallExit);
}

void ExpertPool::wait_parked(const char* what) {
    hstate_.store(kWaitParked, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    for (;;) {
        const uint32_t p = count_parked();
        if (p == (uint32_t) n_) break;
        spin();
        if (clock.expired(p)) {
            basalt::log::error("basalt", "the CPU expert pool stalled %s (%u of %d workers parked) - stopping the engine "
                                 "so the server can start it again",
                         what, count_parked(), n_);
            stalled();
        }
    }
}

void ExpertPool::wait_done(int n) {
    hstate_.store(kWaitDone, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    for (;;) {
        const uint32_t d = done_.load(std::memory_order_acquire);
        if (d >= (uint32_t) n) return;                                // `>=`: never a wait that an overshoot outlives
        spin();
        if (clock.expired(d)) {                                       // progress restarts the clock
            basalt::log::error("basalt", "the CPU expert pool stalled: %u of %d jobs done, %u of %d workers parked - "
                                 "stopping the engine so the server can start it again",
                         d, n, count_parked(), n_);
            stalled();
        }
    }
}

void ExpertPool::wait_ready(int e) {
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    while (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        spin();
        if (clock.expired(done_.load(std::memory_order_relaxed))) {
            basalt::log::error("basalt", "the CPU expert pool stalled: the gate/up rows of expert %d of the batch did not finish "
                                 "(%u of %d tasks done, %u of %d workers parked) - stopping the engine so the server can "
                                 "start it again",
                         e, done_.load(), njobs_, count_parked(), n_);
            stalled();
        }
    }
}

int ExpertPool::claim_from(std::atomic<uint64_t>& head, uint32_t epoch, uint32_t limit) {
    uint64_t h = head.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n || i >= limit) return -1;
        if (head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return (int) i;
    }
}

bool ExpertPool::split_by_groups(const std::vector<std::vector<int>>& groups) {
    const int G = (int) groups.size();
    if (G < 2 || G > kMaxGroups || n_ < G) return false;
    int max_cpu = 0;
    for (const auto& g : groups) {
        if (g.empty()) return false;
        for (int c : g) max_cpu = (std::max)(max_cpu, c);
    }
    std::vector<int> cg((size_t) max_cpu + 1, -1);
    for (int g = 0; g < G; ++g)
        for (int c : groups[(size_t) g]) cg[(size_t) c] = g;
    idle_stop();
    wait_parked("before pinning the workers to their groups");
    std::vector<int> wg((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        wg[(size_t) i] = i % G;
        if (!basalt::platform::pin_thread_to_cpus(threads_[(size_t) i], groups[(size_t) (i % G)])) {
            basalt::log::warn("basalt", "expert pool: cannot pin worker %d to its L3 group", i);
            return false;
        }
    }
    cpu_group_ = std::move(cg);
    worker_group_ = std::move(wg);
    n_groups_ = G;
    return true;
}

int ExpertPool::group_here() const {
    const int c = basalt::platform::current_cpu();
    return c >= 0 && c < (int) cpu_group_.size() && cpu_group_[(size_t) c] >= 0 ? cpu_group_[(size_t) c] : 0;
}

void ExpertPool::warm_clear() {
    idle_stop();
    for (int g = 0; g < n_groups_; ++g) {
        warm_[g].clear();
        warm_next_[g].store(0, std::memory_order_relaxed);
    }
}

void ExpertPool::warm_expert(const NativeFmt& f, const uint8_t* blob) {
    constexpr uint64_t kChunk = 64u << 10;   // a worker's claim
    const auto add = [&](int g, const uint8_t* p, uint64_t n) {
        for (uint64_t o = 0; o < n; o += kChunk) warm_[g].push_back({p + o, (uint32_t) (std::min)(kChunk, n - o)});
    };
    for (int g = 0; g < n_groups_; ++g) {
        int flo = 0, fhi = 0, dlo = 0, dhi = 0;
        group_rows(g, n_groups_, (int) f.n_ff, flo, fhi);
        group_rows(g, n_groups_, (int) f.n_embd, dlo, dhi);
        if (f.relu2_cap <= 0.f) add(g, blob + (size_t) flo * f.gu_row, (uint64_t) (fhi - flo) * f.gu_row);   // gateless: no gate rows
        add(g, blob + f.up_off + (size_t) flo * f.up_row, (uint64_t) (fhi - flo) * f.up_row);
        add(g, blob + f.down_off + (size_t) dlo * f.d_row, (uint64_t) (dhi - dlo) * f.d_row);
    }
}

void ExpertPool::warm_start() {
    if (n_groups_ > 0) idle_start(&ExpertPool::warm_work, this);
}

// A parked worker's warm work: its group's spans, a claim at a time, one load a cache line, until they run out or the
// pool stops the work (checked every 4 KiB).
void ExpertPool::warm_work(void* ctx, int, int, const std::atomic<bool>& stop) {
    ExpertPool& pool = *(ExpertPool*) ctx;
    const int g = pool.group_here();
    const std::vector<WarmSpan>& sp = pool.warm_[g];
    uint64_t acc = 0;
    for (;;) {
        const int i = pool.warm_next_[g].fetch_add(1, std::memory_order_relaxed);
        if (i >= (int) sp.size()) break;
        const uint8_t* p = sp[(size_t) i].p;
        const uint32_t n = sp[(size_t) i].n;
        for (uint32_t o = 0; o < n; o += 4096) {
            if (stop.load(std::memory_order_relaxed)) {
                pool.warm_sink_.fetch_add(acc, std::memory_order_relaxed);
                return;
            }
            const uint32_t end = (std::min)(n, o + 4096);
            for (uint32_t q = o; q < end; q += 64) acc += *(const volatile uint8_t*) (p + q);
        }
    }
    pool.warm_sink_.fetch_add(acc, std::memory_order_relaxed);
}

int ExpertPool::part_row_tail(int part, int parts, int rows, int tail) {
    const int small = (std::min)(tail, parts / 2), big = parts - small;
    const int64_t units = 4 * (int64_t) (std::min)(part, big) + (std::max)(0, part - big);
    return (int) ((int64_t) rows * units / (4 * (int64_t) big + small));
}

void ExpertPool::drain_groups(int id, uint32_t epoch) {
    const int G = n_groups_, mine = id >= 0 ? worker_group_[(size_t) id] : group_here();
    for (;;) {
        int g = 0, i = -1;
        for (int k = 0; k < G && i < 0; ++k) {
            g = (mine + k) % G;
            i = claim_from(ghead_[g].h, epoch, 0xffffu);
        }
        if (i < 0) break;
        if (id >= 0) wstate_[(size_t) id].v.store(i, std::memory_order_relaxed);
        else { hstate_.store(i, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        run_group_task(g, i, epoch);
        done_.fetch_add(1, std::memory_order_release);
    }
}

void ExpertPool::run_group_task(int g, int i, uint32_t epoch) {
    const int n = fused_n_, pg = group_gu_parts_, pd = group_d_parts_, G = n_groups_;
    if (i < n * pg) {
        const int e = i / pg, part = i % pg;
        int lo = 0, hi = 0;
        group_rows(g, G, (int) nfmt_->n_ff, lo, hi);
        native_gu_range(e, lo + part_row_tail(part, pg, hi - lo, group_tail_),
                        lo + part_row_tail(part + 1, pg, hi - lo, group_tail_));
        FusedExpert& fe = fused_[(size_t) e];
        if (fe.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            native_quantize(e);
            fe.ready.store(1, std::memory_order_release);
        }
        return;
    }
    const int k = i - n * pg, e = k / pd, part = k % pd;
    int lo = 0, hi = 0;
    group_rows(g, G, (int) nfmt_->n_embd, lo, hi);
    const int r0 = lo + part_row_tail(part, pd, hi - lo, group_tail_);
    const int r1 = lo + part_row_tail(part + 1, pd, hi - lo, group_tail_);
    const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
    if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0)
        help_until_ready(e, epoch, mjobs_[e].blob + jf.down_off + (size_t) r0 * jf.d_row, (size_t) (r1 - r0) * jf.d_row);
    native_down_range(e, r0, r1);
}

void ExpertPool::help_until_ready(int e, uint32_t epoch, const uint8_t* down, size_t down_bytes) {
    StallClock clock;
    YieldSpin spin(kYieldEvery);
    const uint32_t gu_tasks = (uint32_t) (fused_n_ * group_gu_parts_);
    bool loaded = false;
    while (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        int g = 0, i = -1;
        for (; g < n_groups_ && i < 0; ++g) i = claim_from(ghead_[g].h, epoch, gu_tasks);
        if (i >= 0) {
            run_group_task(g - 1, i, epoch);
            done_.fetch_add(1, std::memory_order_release);
            continue;
        }
        if (!loaded) {   // nothing left to help with: this part's down rows into the cache meanwhile
            prefetch_until_ready(e, down, down_bytes);
            loaded = true;
            continue;
        }
        spin();
        if (clock.expired(done_.load(std::memory_order_relaxed))) {
            basalt::log::error("basalt", "the CPU expert pool stalled: the gate/up rows of expert %d of the grouped batch did "
                                 "not finish (%u of %d tasks done) - stopping the engine so the server can start it again",
                         e, done_.load(), njobs_);
            stalled();
        }
    }
}

void ExpertPool::prefetch_numa_down_until_ready(int e, int target, const uint8_t* p, size_t bytes) const {
    // Demand-prefetch this worker's W_down slice into L2/L3 while waiting on lagging NUMA nodes to finish gu(e),
    // checking every 4 KiB so the worker exits immediately once all nodes have quantized expert e.
    uint64_t acc = 0;
    for (size_t o = 0; o < bytes; o += 64) {
        acc += *(const volatile uint8_t*) (p + o);
        if ((o & 4095) == 4032 && numa_exp_ready_[(size_t) e].v.load(std::memory_order_acquire) >= target) break;
    }
    static thread_local uint64_t tls_pf_sink = 0;
    tls_pf_sink ^= acc;
    std::atomic_signal_fence(std::memory_order_relaxed);
}

void ExpertPool::drain_numa(int id, uint32_t epoch) {
    if (id >= n_ || (id < 0 && !numa_host_assist_) || epoch_.load(std::memory_order_acquire) != epoch) return;
    static const bool pin_host = [] {
        const char* e = std::getenv("BASALT_NUMA_PIN_HOST");
        return !e || e[0] != '0';
    }();
    basalt::platform::ScopedCpuPin host_pin((id < 0 && pin_host) ? numa_host_cpu_ : -1);
    const NativeFmt& f = *nfmt_;
    const int G = numa_G_;
    const int g = (id >= 0) ? numa_group_[(size_t) id] : numa_host_group_;
    const int n_exp = fused_n_;
    const int g_ff = (int) f.n_ff / G;
    const int g_ff_r0 = g * g_ff;
    const int g_d = (int) f.n_embd / G;
    const int g_d_r0 = g * g_d;
    const bool gateless = f.relu2_cap > 0.f;
    const size_t gu_row = gateless ? f.up_row : f.gu_row;
    const size_t up_off_s = (size_t) g_ff * gu_row;
    const size_t down_off_s = (size_t) (gateless ? 1u : 2u) * (size_t) g_ff * gu_row;
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    const uint64_t gu_tag = ((uint64_t) epoch + 1ull) << 12;
    const size_t hq_off = (size_t) (g * (g_ff / 32)) * 34u;
    const bool pipe = numa_pipe_;
    static const bool mxfp4_exact = [] {
        const char* e = std::getenv("BASALT_MXFP4_EXACT");
        return e && e[0] == '1';
    }();
    auto run_gu = [&](const ExpertJobMulti& j, float* const* ff_off, int r0, int r1) {
        const bool use_fast = !mxfp4_exact && j.nt >= 3;
        if (gateless) {
            if (use_fast)
                mxfp4_256_down_rows_fast(j.numa_blobs[g], gu_row, (int) f.n_embd, j.nact, j.nt, ff_off, r0, r1,
                                         j.act_q8_1, gu_tag);
            else
                mxfp4_256_down_rows(j.numa_blobs[g], gu_row, (int) f.n_embd, j.nact, j.nt, ff_off, r0, r1, j.act_q8_1);
            const float cap = f.relu2_cap;
            const bool fin = std::isfinite(cap);
            for (int t = 0; t < j.nt; ++t) {
                float* row = ff_off[t];
                for (int r = r0; r < r1; ++r) {
                    const float x = row[r];
                    const float v = (x <= 0.f && fin) ? 0.f : cap * std::tanh(x / cap);
                    row[r] = v * v;
                }
            }
        } else {
            if (use_fast)
                mxfp4_256_gu_rows_fast(j.numa_blobs[g], gu_row, up_off_s, (int) f.n_embd, glu, j.nact, j.nt, ff_off, r0,
                                       r1, j.act_q8_1, gu_tag);
            else
                mxfp4_256_gu_rows(j.numa_blobs[g], gu_row, up_off_s, (int) f.n_embd, glu, j.nact, j.nt, ff_off, r0, r1,
                                  j.act_q8_1);
        }
    };
    const bool use_local_ff = numa_use_local_ff_;
    const bool use_fast_down = numa_use_fast_down_;
    float* const lff_base = use_local_ff ? numa_ff_local_[g] : nullptr;
    const int fd_nb = numa_fd_nb_;
    const int g_nb = g_ff / 32;
    const int g_b0 = g * g_nb;

    auto ff_row = [&](int e, int t) -> float* {
        return numa_use_wide_ ? (numa_ff_.data() + ((size_t) e * (size_t) numa_max_nt_ + (size_t) t) * numa_ff_stride_)
                              : split_multi_[(size_t) e].ff[t];
    };
    auto ff_slice = [&](int e, int t) -> float* {
        return use_local_ff
                   ? (lff_base + ((size_t) e * (size_t) numa_ff_local_max_nt_ + (size_t) t) * numa_ff_local_stride_)
                   : (ff_row(e, t) + g_ff_r0);
    };
    auto hq_row = [&](int e, int t) -> uint8_t* {
        return numa_use_wide_ ? (numa_hq_.data() + ((size_t) e * (size_t) numa_max_nt_ + (size_t) t) * numa_hq_stride_)
                              : split_multi_[(size_t) e].hq[t];
    };
    const int fd_nrep = numa_fd_nrep_;
    const int fd_my_rep = numa_fd_rep_of_[g];
    const size_t fd_m_off = numa_fd_m_off_;
    auto sparse_ff_row = [&](int e, int t) -> const float* {
        if (use_fast_down) {
            return reinterpret_cast<const float*>(numa_fd_rep_[fd_my_rep]) +
                   ((size_t) e * (size_t) numa_max_nt_ + (size_t) t) * numa_ff_stride_;
        }
        return ff_row(e, t);
    };
    auto publish_sparse_ff = [&](int e) {
        if (!use_fast_down) return;
        const ExpertJobMulti& jx = mjobs_[e];
        const size_t bytes = (size_t) g_ff * sizeof(float);
        for (int t = 0; t < jx.nt; ++t) {
            const float* src = ff_slice(e, t);
            const size_t dst_off = ((size_t) e * (size_t) numa_max_nt_ + (size_t) t) * numa_ff_stride_ + (size_t) g_ff_r0;
            for (int rep = 0; rep < fd_nrep; ++rep) {
                float* dst = reinterpret_cast<float*>(numa_fd_rep_[rep]) + dst_off;
                std::memcpy(dst, src, bytes);
            }
        }
    };
    auto quant_node_expert = [&](int e) {
        const ExpertJobMulti& jx = mjobs_[e];
        if (use_fast_down && jx.nt >= 3) {
            const int np = (jx.nt + 7) / 8;
            // Quantize & pack node g's local slice once into a tiny L1-resident scratch, then broadcast to replicas.
            alignas(64) static thread_local uint8_t tmp_y[512 * 8 * 32];
            alignas(64) static thread_local Mxfp4FastBlkMeta tmp_m[512];
            const size_t m_bytes = (size_t) g_nb * sizeof(Mxfp4FastBlkMeta);
            for (int p = 0; p < np; ++p) {
                const int t0 = p * 8;
                const int kp = (std::min)(8, jx.nt - t0);
                const float* hs[8];
                for (int k = 0; k < kp; ++k) hs[k] = ff_slice(e, t0 + k);
                if (fd_nrep == 1 || g_nb > 512) {
                    for (int rep = 0; rep < fd_nrep; ++rep) {
                        uint8_t* ey = numa_fd_rep_[rep] + (size_t) e * numa_fd_y_stride_;
                        Mxfp4FastBlkMeta* em =
                            reinterpret_cast<Mxfp4FastBlkMeta*>(numa_fd_rep_[rep] + fd_m_off) + (size_t) e * numa_fd_m_stride_;
                        mxfp4_256_quant_pack_q8_0(hs, kp, g_b0, g_nb, ey + (size_t) t0 * (size_t) fd_nb * 32u,
                                                  em + (size_t) p * (size_t) fd_nb);
                    }
                } else {
                    mxfp4_256_quant_pack_q8_0(hs, kp, 0, g_nb, tmp_y, tmp_m);
                    const size_t y_bytes = (size_t) g_nb * (size_t) kp * 32u;
                    const size_t y_off = (size_t) t0 * (size_t) fd_nb * 32u + (size_t) g_b0 * (size_t) kp * 32u;
                    const size_t m_idx = (size_t) p * (size_t) fd_nb + (size_t) g_b0;
                    for (int rep = 0; rep < fd_nrep; ++rep) {
                        uint8_t* ey = numa_fd_rep_[rep] + (size_t) e * numa_fd_y_stride_;
                        Mxfp4FastBlkMeta* em =
                            reinterpret_cast<Mxfp4FastBlkMeta*>(numa_fd_rep_[rep] + fd_m_off) + (size_t) e * numa_fd_m_stride_;
                        std::memcpy(ey + y_off, tmp_y, y_bytes);
                        std::memcpy(em + m_idx, tmp_m, m_bytes);
                    }
                }
            }
        } else {
            for (int t = 0; t < jx.nt; ++t)
                native_quant_q8_0_slice(ff_slice(e, t), hq_row(e, t) + hq_off, g_ff);
        }
    };
    auto run_down = [&](int e, const ExpertJobMulti& j, const void* const* hqp, float* const* out_off, int r0, int r1) {
        const bool use_fast = !mxfp4_exact && j.nt >= 3;
        if (use_fast && use_fast_down) {
            const int np = (j.nt + 7) / 8;
            const uint8_t* rep_base = numa_fd_rep_[fd_my_rep];
            const uint8_t* ey = rep_base + (size_t) e * numa_fd_y_stride_;
            const Mxfp4FastBlkMeta* em =
                reinterpret_cast<const Mxfp4FastBlkMeta*>(rep_base + fd_m_off) + (size_t) e * numa_fd_m_stride_;
            Mxfp4FastPanelView views[4];
            for (int p = 0; p < np; ++p) {
                const int t0 = p * 8;
                const int kp = (std::min)(8, j.nt - t0);
                views[p] = {ey + (size_t) t0 * (size_t) fd_nb * 32u, em + (size_t) p * (size_t) fd_nb, kp};
            }
            mxfp4_256_down_rows_fast_prepped(j.numa_blobs[g] + down_off_s, f.d_row, (int) f.n_ff, views, np, j.nt,
                                             out_off, r0, r1);
        } else if (use_fast) {
            const uint64_t d_tag = gu_tag | (((uint64_t) e & 0x7ffull) << 1) | 1ull;
            mxfp4_256_down_rows_fast(j.numa_blobs[g] + down_off_s, f.d_row, (int) f.n_ff, hqp, j.nt, out_off, r0, r1,
                                     false, d_tag);
        } else {
            mxfp4_256_down_rows(j.numa_blobs[g] + down_off_s, f.d_row, (int) f.n_ff, hqp, j.nt, out_off, r0, r1);
        }
    };

    const bool sparse_down = numa_sparse_down_;
    if (numa_host_assist_ && g == numa_host_group_) {
        const int gu_ch = numa_h_gu_chunk_;
        const int gu_per = g_ff / gu_ch;
        const int gu_tot = n_exp * gu_per;
        for (;;) {
            const int ci = numa_h_gu_next_.fetch_add(1, std::memory_order_relaxed);
            if (ci >= gu_tot) break;
            const int e = ci / gu_per;
            const int r0 = (ci % gu_per) * gu_ch;
            const ExpertJobMulti& j = mjobs_[e];
            if (j.numa_dirty != nullptr) {
                const size_t g_row_off = (size_t) (g_ff_r0 + r0) * gu_row;
                const size_t n_gu_b = (size_t) gu_ch * gu_row;
                uint8_t* dst = const_cast<uint8_t*>(j.numa_blobs[g]);
                if (gateless) {
                    std::memcpy(dst + (size_t) r0 * gu_row, j.blob + f.up_off + g_row_off, n_gu_b);
                } else {
                    std::memcpy(dst + (size_t) r0 * gu_row, j.blob + g_row_off, n_gu_b);
                    std::memcpy(dst + up_off_s + (size_t) r0 * gu_row, j.blob + f.up_off + g_row_off, n_gu_b);
                }
            }
            float* ff_off[kJobMaxT];
            for (int t = 0; t < j.nt; ++t) ff_off[t] = ff_slice(e, t);
            run_gu(j, ff_off, r0, r0 + gu_ch);
            if (pipe) {
                if (numa_gu_exp_left_[g].gu_left[e].v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    if (sparse_down) publish_sparse_ff(e);
                    else quant_node_expert(e);
                    numa_exp_ready_[e].v.fetch_add(1, std::memory_order_acq_rel);
                }
            } else if (numa_h_gu_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == gu_tot) {
                if (sparse_down) {
                    for (int ex = 0; ex < n_exp; ++ex) publish_sparse_ff(ex);
                } else {
                    for (int ex = 0; ex < n_exp; ++ex) quant_node_expert(ex);
                }
                numa_nodes_ready_.fetch_add(1, std::memory_order_acq_rel);
            }
        }
        if (!pipe) {
            while (numa_nodes_ready_.load(std::memory_order_acquire) < G)
                basalt::platform::cpu_relax();
        }
        const int d_ch = numa_h_d_chunk_;
        const int d_per = g_d / d_ch;
        const int d_tot = n_exp * d_per;
        for (;;) {
            const int ci = numa_h_d_next_.fetch_add(1, std::memory_order_relaxed);
            if (ci >= d_tot) break;
            const int e = ci / d_per;
            const int r0 = (ci % d_per) * d_ch;
            const ExpertJobMulti& j = mjobs_[e];
            if (pipe && numa_exp_ready_[e].v.load(std::memory_order_acquire) < G) {
                if (!sparse_down && j.numa_dirty == nullptr) {
                    prefetch_numa_down_until_ready(e, G, j.numa_blobs[g] + down_off_s + (size_t) r0 * f.d_row,
                                                   (size_t) d_ch * f.d_row);
                }
                while (numa_exp_ready_[e].v.load(std::memory_order_acquire) < G)
                    basalt::platform::cpu_relax();
            }
            if (sparse_down) {
                const float* ffp[kJobMaxT];
                float* out_off[kJobMaxT];
                for (int t = 0; t < j.nt; ++t) {
                    ffp[t] = sparse_ff_row(e, t);
                    out_off[t] = j.out[t] + g_d_r0;
                }
                mxfp4_256_sparse_down_rows(j.numa_blobs[g] + down_off_s, g_d, (int) f.n_ff, ffp, j.nt, out_off,
                                           r0, r0 + d_ch);
            } else {
                if (j.numa_dirty != nullptr) {
                    const size_t d_row_off = (size_t) (g_d_r0 + r0) * f.d_row;
                    const size_t n_d_b = (size_t) d_ch * f.d_row;
                    uint8_t* dst = const_cast<uint8_t*>(j.numa_blobs[g] + down_off_s);
                    std::memcpy(dst + (size_t) r0 * f.d_row, j.blob + f.down_off + d_row_off, n_d_b);
                }
                const void* hqp[kJobMaxT];
                float* out_off[kJobMaxT];
                for (int t = 0; t < j.nt; ++t) {
                    hqp[t] = hq_row(e, t);
                    out_off[t] = j.out[t] + g_d_r0;
                }
                run_down(e, j, hqp, out_off, r0, r0 + d_ch);
            }
        }
        if (id >= 0 && numa_done_left_[g].v.fetch_sub(1, std::memory_order_acq_rel) == 1)
            done_.fetch_add((uint32_t) numa_gsize_arr_[g], std::memory_order_release);
        return;
    }

    const int lid = numa_lid_[(size_t) id];
    const int gs = numa_gsize_[(size_t) id];
    const int w_r0 = (g_ff * lid) / gs;
    const int w_r1 = (g_ff * (lid + 1)) / gs;

    for (int e = 0; e < n_exp; ++e) {
        const ExpertJobMulti& j = mjobs_[e];
        if (j.numa_dirty != nullptr) {
            const size_t g_row_off = (size_t) (g_ff_r0 + w_r0) * gu_row;
            const size_t n_gu_b = (size_t) (w_r1 - w_r0) * gu_row;
            uint8_t* dst = const_cast<uint8_t*>(j.numa_blobs[g]);
            if (gateless) {
                std::memcpy(dst + (size_t) w_r0 * gu_row, j.blob + f.up_off + g_row_off, n_gu_b);
            } else {
                std::memcpy(dst + (size_t) w_r0 * gu_row, j.blob + g_row_off, n_gu_b);
                std::memcpy(dst + up_off_s + (size_t) w_r0 * gu_row, j.blob + f.up_off + g_row_off, n_gu_b);
            }
        }
        float* ff_off[kJobMaxT];
        for (int t = 0; t < j.nt; ++t) ff_off[t] = ff_slice(e, t);
        run_gu(j, ff_off, w_r0, w_r1);
        if (pipe) {
            if (numa_gu_exp_left_[g].gu_left[e].v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                if (sparse_down) publish_sparse_ff(e);
                else quant_node_expert(e);
                numa_exp_ready_[e].v.fetch_add(1, std::memory_order_acq_rel);
            }
        }
    }

    if (!pipe) {
        if (numa_gu_left_[g].v.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (sparse_down) {
                // Skip Q8_0 quantization of h (sparse W_down consumes FP32 sb.ff directly) and resync any dirty
                // shadow down slices on node g before releasing node g's workers past the barrier.
                const size_t down_b = (size_t) g_d * f.d_row;
                const size_t src_off = f.down_off + (size_t) g_d_r0 * f.d_row;
                for (int e = 0; e < n_exp; ++e) {
                    const ExpertJobMulti& j = mjobs_[e];
                    publish_sparse_ff(e);
                    if (j.numa_dirty != nullptr) {
                        uint8_t* dst = const_cast<uint8_t*>(j.numa_blobs[g] + down_off_s);
                        std::memcpy(dst, j.blob + src_off, down_b);
                        mxfp4_permute_down_colmajor(dst, g_d, (int) f.n_ff);
                    }
                }
            } else {
                for (int e = 0; e < n_exp; ++e) quant_node_expert(e);
            }
            numa_nodes_ready_.fetch_add(1, std::memory_order_acq_rel);
        }
        while (numa_nodes_ready_.load(std::memory_order_acquire) < G)
            basalt::platform::cpu_relax();
    }

    if (sparse_down) {
        // Adapt sparse chunk granularity (64 -> 32 -> 16 rows) so small-n batches (e.g. Mistral-5 g_d=192 at n=1..4)
        // engage all node workers without leaving cores idle, while coalescing contiguous chunks per expert.
        const int s_gran = (n_exp * (g_d / 64) >= gs * 2) ? 64
                           : ((n_exp * (g_d / 32) >= gs) ? 32 : 16);
        const int n_chunks = g_d / s_gran;
        const int total_chunks = n_exp * n_chunks;
        const int c0 = (total_chunks * lid) / gs;
        const int c1 = (total_chunks * (lid + 1)) / gs;
        int ci = c0;
        while (ci < c1) {
            const int e = ci / n_chunks;
            const int ch_beg = ci % n_chunks;
            const int ch_end = (std::min)(n_chunks, ch_beg + (c1 - ci));
            const ExpertJobMulti& j = mjobs_[e];
            if (pipe) {
                while (numa_exp_ready_[e].v.load(std::memory_order_acquire) < G)
                    basalt::platform::cpu_relax();
            }
            const float* ffp[kJobMaxT];
            float* out_off[kJobMaxT];
            for (int t = 0; t < j.nt; ++t) {
                ffp[t] = sparse_ff_row(e, t);
                out_off[t] = j.out[t] + g_d_r0;
            }
            mxfp4_256_sparse_down_rows(j.numa_blobs[g] + down_off_s, g_d, (int) f.n_ff, ffp, j.nt, out_off,
                                       ch_beg * s_gran, ch_end * s_gran);
            ci += (ch_end - ch_beg);
        }
    } else {
        const int wd_r0 = (g_d * lid) / gs;
        const int wd_r1 = (g_d * (lid + 1)) / gs;
        for (int e = 0; e < n_exp; ++e) {
            const ExpertJobMulti& j = mjobs_[e];
            if (pipe && numa_exp_ready_[e].v.load(std::memory_order_acquire) < G) {
                if (j.numa_dirty == nullptr) {
                    prefetch_numa_down_until_ready(e, G, j.numa_blobs[g] + down_off_s + (size_t) wd_r0 * f.d_row,
                                                   (size_t) (wd_r1 - wd_r0) * f.d_row);
                }
                while (numa_exp_ready_[e].v.load(std::memory_order_acquire) < G)
                    basalt::platform::cpu_relax();
            }
            if (j.numa_dirty != nullptr) {
                const size_t d_row_off = (size_t) (g_d_r0 + wd_r0) * f.d_row;
                const size_t n_d_b = (size_t) (wd_r1 - wd_r0) * f.d_row;
                uint8_t* dst = const_cast<uint8_t*>(j.numa_blobs[g] + down_off_s);
                std::memcpy(dst + (size_t) wd_r0 * f.d_row, j.blob + f.down_off + d_row_off, n_d_b);
            }
            const void* hqp[kJobMaxT];
            float* out_off[kJobMaxT];
            for (int t = 0; t < j.nt; ++t) {
                hqp[t] = hq_row(e, t);
                out_off[t] = j.out[t] + g_d_r0;
            }
            run_down(e, j, hqp, out_off, wd_r0, wd_r1);
        }
    }
    if (numa_done_left_[g].v.fetch_sub(1, std::memory_order_acq_rel) == 1)
        done_.fetch_add((uint32_t) numa_gsize_arr_[g], std::memory_order_release);
}

void ExpertPool::drain(int id, uint32_t epoch) {
    // A late worker can see a newer mode, but its old epoch cannot claim a new job.
    // Acquire the group map too, since drain_groups reads it before the first claim.
    const int mode = mode_.load(std::memory_order_acquire);
    if (mode == 10) {
        if (id >= 0 || numa_host_assist_) drain_numa(id, epoch);
        return;
    }
    if (mode == 9) {
        drain_groups(id, epoch);
        return;
    }
    for (;;) {
        const int ci = claim(epoch);
        if (ci < 0) break;
        const uint32_t i = (uint32_t) ci;
        if (id >= 0) wstate_[(size_t) id].v.store(ci, std::memory_order_relaxed);
        else { hstate_.store(ci, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        if (mode == 7) {
            idle_fn_(idle_ctx_, (int) i, active_.load(std::memory_order_relaxed), idle_halt_);
        } else {
            // a native layer in one batch: gate/up parts, then down parts, each down part after its expert's quantize
            const int n = fused_n_, pg = fused_gu_parts_, pd = fused_d_parts_;
            if ((int) i < n * pg) {
                const int e = (int) i / pg, part = (int) i % pg;
                native_gu_range(e, part_row_gran(part, pg, (int) nfmt_->n_ff, fused_gu_gran_),
                                part_row_gran(part + 1, pg, (int) nfmt_->n_ff, fused_gu_gran_));
                FusedExpert& fe = fused_[(size_t) e];
                if (fe.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    native_quantize(e);
                    fe.ready.store(1, std::memory_order_release);
                }
            } else {
                const int k = (int) i - n * pg, e = k / pd, part = k % pd;
                const int r0 = part_row_gran(part, pd, (int) nfmt_->n_embd, fused_d_gran_);
                const int r1 = part_row_gran(part + 1, pd, (int) nfmt_->n_embd, fused_d_gran_);
                // every gate/up task is claimed before any down task, so this waits only for tasks already running;
                // the wait would leave the memory bus idle, so it first pulls this part's down rows into the cache
                const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
                if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
                    prefetch_until_ready(e, mjobs_[e].blob + jf.down_off + (size_t) r0 * jf.d_row,
                                         (size_t) (r1 - r0) * jf.d_row);
                    if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) wait_ready(e);
                }
                native_down_range(e, r0, r1);
            }
        }
        done_.fetch_add(1, std::memory_order_release);
    }
}

int ExpertPool::part_row(int part, int parts, int rows) const {
    // the last fused_tail_ parts are a quarter of the others: the threads that finish early pick up short tasks, so
    // the wait for the slowest one before the down rows, and at the end of the layer, is a quarter of a task
    const int small = (std::min)(fused_tail_, parts / 2), big = parts - small;
    const int64_t units = 4 * (int64_t) (std::min)(part, big) + (std::max)(0, part - big);
    return (int) ((int64_t) rows * units / (4 * (int64_t) big + small));
}

int ExpertPool::part_row_gran_split(int part, int parts, int rows, int gran, int tail) {
    const int nblk = rows / gran;
    if (parts >= nblk) return (std::min)(part, nblk) * gran;
    const int small = (std::min)(tail, parts / 2), big = parts - small;
    const int64_t denom = 4 * (int64_t) big + small;
    const int64_t units = 4 * (int64_t) (std::min)(part, big) + (std::max)(0, part - big);
    if (nblk >= denom) return (int) ((int64_t) nblk * units / denom) * gran;
    return (part + (int) ((int64_t) (nblk - parts) * units / denom)) * gran;
}

int ExpertPool::part_row_gran(int part, int parts, int rows, int gran) const {
    if (gran <= 1 || rows % gran != 0) return part_row(part, parts, rows);
    return part_row_gran_split(part, parts, rows, gran, fused_tail_);
}

void ExpertPool::prefetch_until_ready(int e, const uint8_t* p, size_t bytes) const {
    // into L2 (a part is tens of KB, more than L1 holds) by a load a cache line, checking every 4 KB whether the wait is
    // already over: a software prefetch is a hint the core drops when its miss queue is full (on Zen 5 most of these were)
    uint64_t acc = 0;
    for (size_t o = 0; o < bytes; o += 64) {
        acc += *(const volatile uint8_t*) (p + o);
        if ((o & 4095) == 4032 && fused_[(size_t) e].ready.load(std::memory_order_relaxed) != 0) break;
    }
    static thread_local uint64_t tls_pf_sink = 0;
    tls_pf_sink ^= acc;
    std::atomic_signal_fence(std::memory_order_relaxed);
}

void ExpertPool::native_gu_range(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    const NativeFmt& jf = j.fmt ? *j.fmt : *nfmt_;
    bool have_act = q2_native_kernels(jf.gu_type) && jf.n_embd <= kActMaxWidth && j.nt > 0;
    for (int t = 0; have_act && t < j.nt; ++t) have_act = j.act[t] != nullptr;
    if (have_act) {
        // a native Q2_0 pack: gate and up rows on the Q2_0 kernels, then the layer's SwiGLU
        thread_local float gbuf[MAXT][kNativeMaxFF], ubuf[MAXT][kNativeMaxFF];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < j.nt; ++t) { gp[t] = gbuf[t]; up[t] = ubuf[t]; }
        const int nbk = (int) (jf.n_embd / 64);
        q2_rows_any(j.blob, jf.gu_row, nbk, j.act, j.nt, gp, r0, r1);
        q2_rows_any(j.blob + jf.up_off, jf.gu_row, nbk, j.act, j.nt, up, r0, r1);
        const SwiGlu glu{jf.swiglu_limit, jf.gate_softcap, jf.up_softcap, jf.gelu};
        for (int t = 0; t < j.nt; ++t)
            for (int r = r0; r < r1; ++r)
                sb.ff[t][r] = swiglu(glu, gbuf[t][r], ubuf[t][r]);
        return;
    }
    if (exl3_supported(jf.gu_type) || stq_pair_supported(jf.gu_type)) {
        const Exl3Isa isa = exl3_isa();
        Exl3PoolBuf& eb = *exl3_buf_[(size_t) e];
        const Exl3Act* ga[MAXT];
        const Exl3Act* ua[MAXT];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < j.nt; ++t) {
            gp[t] = sb.ff[t];
            up[t] = sb.exl3_u[t];
            ga[t] = &eb.g_act[t];
            ua[t] = &eb.u_act[t];
        }
        const auto prep_one = [&](int exp_idx, bool is_up, int t) -> bool {
            const ExpertJobMulti& jx = mjobs_[exp_idx];
            if (t >= jx.nt) return false;
            const NativeFmt& jfx = jx.fmt ? *jx.fmt : *nfmt_;
            const bool is_stq = stq_pair_supported(jfx.gu_type);
            if (!is_stq && !exl3_supported(jfx.gu_type)) return false;
            Exl3PoolBuf& ebx = *exl3_buf_[(size_t) exp_idx];
            auto& st = is_up ? ebx.u_state[t] : ebx.g_state[t];
            if (st.load(std::memory_order_acquire) != 0) return false;
            uint8_t expect = 0;
            if (!st.compare_exchange_strong(expect, 1, std::memory_order_acq_rel)) return false;
            const int nex = (int) jfx.n_embd, nfx = (int) jfx.n_ff;
            const uint8_t* vecx = jx.blob + jfx.bytes - jfx.tail;
            const uint8_t* suh = is_up ? (vecx + 2 * (nex + nfx)) : vecx;
            const auto* const* xpx = (const float* const*) jx.nact;
            Exl3Act& dst = is_up ? ebx.u_act[t] : ebx.g_act[t];
            if (is_stq) stq_prep(isa, xpx[t], suh, nex, dst);
            else exl3_prep(isa, xpx[t], suh, nex, dst);
            st.store(2, std::memory_order_release);
            return true;
        };
        // Claim g and u preps of expert `e` in parallel first; while waiting for another thread to finish `e`'s
        // preps, help prep subsequent experts in this batch so later experts incur zero prep spin-wait.
        for (int t = 0; t < j.nt; ++t) {
            (void) prep_one(e, false, t);
            (void) prep_one(e, true, t);
        }
        int help_e = e + 1;
        for (int t = 0; t < j.nt; ++t) {
            YieldSpin spin(kYieldEvery);
            while (eb.g_state[t].load(std::memory_order_acquire) != 2 ||
                   eb.u_state[t].load(std::memory_order_acquire) != 2) {
                bool helped = false;
                while (help_e < fused_n_ && !helped) {
                    const int hnt = (std::min)(mjobs_[help_e].nt, MAXT);
                    for (int ht = 0; ht < hnt && !helped; ++ht)
                        helped = prep_one(help_e, false, ht) || prep_one(help_e, true, ht);
                    if (!helped) ++help_e;
                }
                if (!helped) spin();
            }
        }
        if (stq_pair_supported(jf.gu_type))
            stq_gu_rows_prepped(isa, jf, j.blob, ga, ua, j.nt, gp, up, r0, r1);
        else exl3_gu_rows_prepped(isa, jf, j.blob, ga, ua, j.nt, gp, up, r0, r1);
        return;
    }
    float* ff[MAXT];
    for (int t = 0; t < j.nt; ++t) ff[t] = sb.ff[t];
    native_gu_rows(jf, j.blob, j.nact, j.nt, ff, r0, r1, j.act_q8_1);
}

void ExpertPool::native_down_range(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    const NativeFmt& jf = j.fmt ? *j.fmt : *nfmt_;
    if (q2_native_kernels(jf.d_type) && jf.n_ff <= kActMaxWidth) {
        // Q2_0 down (most IQ layers): the AVX-512 kernel, ggml-cpu has only a scalar one on x86
        const ActQ* a2[MAXT];
        for (int t = 0; t < j.nt; ++t) a2[t] = &sb.a2[t];
        q2_rows_any(j.blob + jf.down_off, jf.d_row, (int) (jf.n_ff / 64), a2, j.nt, j.out, r0, r1);
        return;
    }
    if (exl3_supported(jf.d_type) || stq_pair_supported(jf.d_type)) {
        const Exl3Isa isa = exl3_isa();
        const Exl3PoolBuf& eb = *exl3_buf_[(size_t) e];
        const Exl3Act* da[MAXT];
        for (int t = 0; t < j.nt; ++t) da[t] = &eb.d_act[t];
        if (stq_pair_supported(jf.d_type))
            stq_down_rows_prepped(isa, jf, j.blob, da, j.nt, j.out, r0, r1);
        else exl3_down_rows_prepped(isa, jf, j.blob, da, j.nt, j.out, r0, r1);
        return;
    }
    const void* hq[MAXT];
    for (int t = 0; t < j.nt; ++t) hq[t] = sb.hq[t];
    native_down_rows(jf, j.blob, hq, j.nt, j.out, r0, r1);
}

void ExpertPool::native_quantize(int e) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
    if (exl3_supported(jf.gu_type) || stq_pair_supported(jf.gu_type)) {
        const Exl3Isa isa = exl3_isa();
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) { gp[t] = sb.ff[t]; up[t] = sb.exl3_u[t]; }
        if (stq_pair_supported(jf.gu_type))
            stq_gu_finish_swiglu(isa, jf, mjobs_[e].blob, mjobs_[e].nt, gp, up, gp);
        else exl3_gu_finish_swiglu(isa, jf, mjobs_[e].blob, mjobs_[e].nt, gp, up, gp);
        if (exl3_supported(jf.d_type) || stq_pair_supported(jf.d_type)) {
            const int ne = (int) jf.n_embd, nf = (int) jf.n_ff;
            const uint8_t* suh_d = mjobs_[e].blob + jf.bytes - jf.tail + 4 * (ne + nf);
            Exl3PoolBuf& eb = *exl3_buf_[(size_t) e];
            const bool d_stq = stq_pair_supported(jf.d_type);
            for (int t = 0; t < mjobs_[e].nt; ++t) {
                if (d_stq) stq_prep(isa, sb.ff[t], suh_d, nf, eb.d_act[t]);
                else exl3_prep(isa, sb.ff[t], suh_d, nf, eb.d_act[t]);
            }
            return;
        }
    }
    for (int t = 0; t < mjobs_[e].nt; ++t)
        if (q2_native_kernels(jf.d_type) && jf.n_ff <= kActMaxWidth) act_quant_any(sb.ff[t], (int) jf.n_ff, sb.a2[t]);
        else native_quant_h(jf, sb.ff[t], sb.hq[t]);
}

int ExpertPool::set_active_workers(int k) {
    k = (std::min)((std::max)(k, 1), n_);
    // Between batches only: with a shared pool a batch may be in flight on the OTHER card's driver, and the workers
    // park at its end - the gate is the wait for that, so the count changes with everyone parked.
    batch_gate_.acquire();
    set_active_locked(k);
    batch_gate_.release();
    return k;
}

void ExpertPool::set_active_locked(int k) {
    idle_stop();
    wait_parked("before changing the active workers");
    active_.store(k, std::memory_order_release);
    active_.notify_all();
}

int ExpertPool::tune_count(int run, int low, int high) {
    const int b = run / kTuneRuns - 1;   // -1: the warm-up block
    if (b < 0) return high;
    if (b >= kTuneBlocks) return 0;
    return ((b + 1) >> 1) & 1 ? high : low;   // low, high, high, low, low, ...
}

int ExpertPool::tune_pick(int low, int high, double low_time, double high_time) {
    return low_time <= high_time * (1.0 + kTuneMargin) ? low : high;
}

void ExpertPool::tune_step(double ms, double bytes) {
    const int k = tune_count(tune_run_, tune_low_, n_);
    if (tune_run_ >= kTuneRuns) {
        tune_ms_[k == n_] += ms;
        tune_bytes_[k == n_] += bytes;
    }
    const int next = tune_count(++tune_run_, tune_low_, n_);
    if (next == 0) {
        const double t_low = tune_ms_[0] / tune_bytes_[0], t_high = tune_ms_[1] / tune_bytes_[1];
        const int pick = tune_pick(tune_low_, n_, t_low, t_high);
        basalt::log::info("basalt", "expert pool: %d active workers (measured %d: %.3f ms/GB, %d: %.3f ms/GB)", pick,
                          tune_low_, t_low * 1e9, n_, t_high * 1e9);
        tune_low_ = 0;
        if (pick != k) set_active_locked(pick);
    } else if (next != k) {
        set_active_locked(next);
    }
}

void ExpertPool::idle_start(IdleFn fn, void* ctx, int jobs) {
    if (n_ == 1 || fn == nullptr) return;
    // A native batch holds the gate until its last job completes. Drain a previous idle
    // batch too, before switching to the new callback and publishing the epoch.
    batch_gate_.acquire();
    idle_stop();
    idle_fn_ = fn;
    idle_ctx_ = ctx;
    idle_halt_.store(false, std::memory_order_relaxed);
    mode_.store(7, std::memory_order_relaxed);
    njobs_ = jobs > 0 ? jobs : active_.load(std::memory_order_relaxed);
    begin_batch(njobs_);   // the host does not drain it
    idle_live_ = true;
    batch_gate_.release();
}

void ExpertPool::idle_stop() {
    if (!idle_live_) return;
    idle_halt_.store(true, std::memory_order_release);
    // no job of the idle batch can be claimed from here on (a late worker's claim fails), and the claimed ones end
    // before the next batch resets `done`
    uint64_t h = head_.load(std::memory_order_acquire);
    uint32_t claimed = 0;
    for (;;) {
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        claimed = i < n ? i : n;
        if (i >= n || head_.compare_exchange_weak(h, (h & ~(uint64_t) 0xffffu) | n, std::memory_order_acq_rel,
                                                  std::memory_order_acquire))
            break;
    }
    wait_done((int) claimed);
    idle_live_ = false;
    mode_.store(0, std::memory_order_relaxed);
}

void ExpertPool::run_phase(int mode, int n_tasks) {
    idle_stop();
    mode_.store(mode, std::memory_order_relaxed);
    njobs_ = n_tasks;
    const uint32_t e = begin_batch(n_tasks);
    drain(-1, e);
    wait_done(n_tasks);
    hstate_.store(kIdle, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
}

int ExpertPool::split_multi_batch(const NativeFmt& f, ExpertJobMulti* jobs, int nb, double& gu_share) {
    mjobs_ = jobs;
    nfmt_ = &f;
    bool any_exl3 = exl3_supported(f.gu_type) || stq_pair_supported(f.gu_type) ||
                    exl3_supported(f.d_type) || stq_pair_supported(f.d_type);
    bool any_stq = stq_pair_supported(f.gu_type) || stq_pair_supported(f.d_type);
    for (int e = 0; (!any_exl3 || !any_stq) && e < nb; ++e)
        if (jobs[e].fmt) {
            any_exl3 = any_exl3 || exl3_supported(jobs[e].fmt->gu_type) || stq_pair_supported(jobs[e].fmt->gu_type) ||
                       exl3_supported(jobs[e].fmt->d_type) || stq_pair_supported(jobs[e].fmt->d_type);
            any_stq = any_stq || stq_pair_supported(jobs[e].fmt->gu_type) || stq_pair_supported(jobs[e].fmt->d_type);
        }
    const int threads = active_.load(std::memory_order_relaxed) + 1;
    // ALU-bound STQ/EXL3 on hybrid P+E cores benefits from finer work-stealing slices so P-cores absorb more
    // chunks and E-core stragglers do not stall the per-layer barrier.
    const int tpt = (any_exl3 && topo_.is_hybrid) ? 16 : (cpu_avx512_ok() ? kTasksPerThread : (any_exl3 ? 12 : kTasksPerThreadAvx2));
    // One batch for the whole layer: an expert's down rows start once its own gate/up rows are done and quantized,
    // so there is no barrier between the three steps and the cores' speed differences cost one tail, not two.
    // The share of tasks follows the share of bytes of the two projections.
    gu_share = (double) f.down_off / (double) (f.down_off + f.d_row * (size_t) f.n_embd);
    fused_n_ = nb;
    fused_tail_ = threads;
    fused_gu_parts_ = (std::min)((int) f.n_ff, (std::max)(1, (int) std::lround(tpt * threads * gu_share / nb)));
    fused_d_parts_ = (std::min)((int) f.n_embd, (std::max)(1, (int) std::lround(tpt * threads * (1.0 - gu_share) / nb)));
    fused_gu_gran_ = 1;
    fused_d_gran_ = 1;
    if (any_exl3) {
        fused_gu_gran_ = (any_stq && f.n_ff % 32 == 0) ? 32 : 16;
        fused_d_gran_ = kExl3Had;
        const int gu_blks = (std::max)(1, (int) f.n_ff / fused_gu_gran_);
        const int d_blks = (std::max)(1, (int) f.n_embd / fused_d_gran_);
        fused_gu_parts_ = (std::min)(fused_gu_parts_, gu_blks);
        // Keep down-proj at 128-row Hadamard block granularity (<=40 blocks) so E-core stragglers never hold 256-512 rows.
        fused_d_parts_ = topo_.is_hybrid ? d_blks : (std::min)(fused_d_parts_, d_blks);
    }
    if (nb > 0 && nb * (fused_gu_parts_ + fused_d_parts_) > 0xffff) {
        const int cap = (std::max)(2, 0xffff / nb);
        fused_gu_parts_ = (std::min)(fused_gu_parts_, (std::max)(1, cap / 2));
        fused_d_parts_ = (std::min)(fused_d_parts_, (std::max)(1, cap - fused_gu_parts_));
    }
    if (any_exl3) {
        if ((int) exl3_buf_.size() < nb) {
            exl3_buf_.reserve((size_t) nb);
            while ((int) exl3_buf_.size() < nb)
                exl3_buf_.emplace_back(std::make_unique_for_overwrite<Exl3PoolBuf>());
        }
        for (int e = 0; e < nb; ++e) {
            const int nt = (std::min)(jobs[e].nt, MAXT);
            for (int t = 0; t < nt; ++t) {
                exl3_buf_[(size_t) e]->g_state[t].store(0, std::memory_order_relaxed);
                exl3_buf_[(size_t) e]->u_state[t].store(0, std::memory_order_relaxed);
            }
        }
    }
    for (int e = 0; e < nb; ++e) {
        fused_[(size_t) e].gu_left.store(fused_gu_parts_, std::memory_order_relaxed);
        fused_[(size_t) e].ready.store(0, std::memory_order_relaxed);
    }
    return nb * (fused_gu_parts_ + fused_d_parts_);
}

bool ExpertPool::start_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n) {
    if (n <= 0) return false;
    // One driver at a time (a pool shared by the split's two tiers): RAII holds the gate through setup so any
    // allocation failure releases it cleanly; once a batch is published, ownership hands off to finish.
    NativeBatchGate gate{batch_gate_};
    std::unique_lock hold(gate);
    pend_tasks_ = 0;
    if (n > kMaxSplitMulti) {
        // the whole layer runs here (no start/finish split), so this is where the host drains its share
        core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
        run_split_multi_native_locked(f, jobs, n);
        hold.unlock();
        return false;
    }
    pend_t0_ = std::chrono::steady_clock::now();
    idle_stop();
    if (try_start_numa_batch(f, jobs, n, pend_gu_share_, pend_epoch_)) {
        pend_tasks_ = n_;
        pend_n_ = n;
        batch_held_.store(true, std::memory_order_release);
        hold.release();
        return true;
    }
    bool has_wide = false;
    for (int e = 0; e < n; ++e)
        if (jobs[e].nt > MAXT) { has_wide = true; break; }
    if (has_wide) {
        split_wide_jobs(jobs, n, fallback_jobs_);
        if ((int) fallback_jobs_.size() > kMaxSplitMulti) {
            core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
            run_split_multi_native_locked(f, fallback_jobs_.data(), (int) fallback_jobs_.size());
            hold.unlock();
            return false;
        }
        jobs = fallback_jobs_.data();
        n = (int) fallback_jobs_.size();
        if (try_start_numa_batch(f, jobs, n, pend_gu_share_, pend_epoch_)) {
            pend_tasks_ = n_;
            pend_n_ = n;
            batch_held_.store(true, std::memory_order_release);
            hold.release();
            return true;
        }
    }
    int tasks = split_multi_batch(f, jobs, n, pend_gu_share_);
    batch_held_.store(true, std::memory_order_release);
    if (n_groups_ > 0) {
        // each group's share of the rows in its own list, the same parts per expert in each
        const int G = n_groups_;
        group_gu_parts_ = (std::min)((int) f.n_ff / G, (std::max)(1, (fused_gu_parts_ + G - 1) / G));
        group_d_parts_ = (std::min)((int) f.n_embd / G, (std::max)(1, (fused_d_parts_ + G - 1) / G));
        group_tail_ = (std::max)(1, fused_tail_ / G);
        for (int e = 0; e < n; ++e) fused_[(size_t) e].gu_left.store(G * group_gu_parts_, std::memory_order_relaxed);
        const int per = n * (group_gu_parts_ + group_d_parts_);
        tasks = G * per;
        mode_.store(9, std::memory_order_release);
        njobs_ = tasks;
        done_.store(0, std::memory_order_relaxed);
        const uint32_t ep = epoch_.load(std::memory_order_relaxed) + 1;
        head_.store(pack_head(ep, 0, 0), std::memory_order_relaxed);
        for (int g = 0; g < G; ++g) ghead_[g].h.store(pack_head(ep, (uint32_t) per, 0), std::memory_order_release);
        publish();
        pend_epoch_ = ep;
        pend_tasks_ = tasks;
        pend_n_ = n;
        hold.release();
        return true;
    }
    mode_.store(8, std::memory_order_relaxed);
    njobs_ = tasks;
    pend_epoch_ = begin_batch(tasks);
    pend_tasks_ = tasks;
    pend_n_ = n;
    hold.release();
    return true;
}

void ExpertPool::finish_split_multi_native() {
    // Only the driver whose start_split_multi_native returned true should call finish: pend_tasks_ is read under that
    // hold, and batch_held_ guards against a stray unshared finish releasing nothing.  The timer sits below that
    // check: a stray finish holds nothing and must time nothing.
    if (!batch_held_.load(std::memory_order_acquire)) return;
    core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
    if (pend_tasks_ > 0) {
        drain(-1, pend_epoch_);
        wait_done(pend_tasks_);
        if (mode_.load(std::memory_order_relaxed) == 10) {
            for (int e = 0; e < fused_n_; ++e)
                if (mjobs_[e].numa_dirty != nullptr) *mjobs_[e].numa_dirty = 0;
        }
        hstate_.store(kIdle, std::memory_order_relaxed);
        hstate_ms_.store(now_ms(), std::memory_order_relaxed);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pend_t0_).count();
        ms_multi_gu += ms * pend_gu_share_;
        ms_multi_down += ms * (1.0 - pend_gu_share_);
        multi_bytes += (int64_t) pend_n_ * (int64_t) nfmt_->bytes;
        mode_.store(0, std::memory_order_relaxed);
        pend_tasks_ = 0;
        if (tune_low_ > 0) tune_step(ms, (double) pend_n_ * (double) nfmt_->bytes);
    }
    if (batch_held_.exchange(false, std::memory_order_acq_rel)) batch_gate_.release();
}

void ExpertPool::run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, bool decode) {
    core::window_clock::Timer t(core::window_clock::Part::cpu_offload);
    NativeBatchGate gate{batch_gate_};
    std::unique_lock hold(gate);   // one batch at a time, whoever drives the pool
    const auto t0 = std::chrono::steady_clock::now();
    run_split_multi_native_locked(f, jobs, n);
    if (decode && tune_low_ > 0 && n > 0)
        tune_step(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                  (double) n * (double) f.bytes);
}

int ExpertPool::numa_job_max_t(const NativeFmt& f, bool sparse_down) const {
    static const bool wide_opt = [] {
        const char* e = std::getenv("BASALT_MXFP4_WIDE_T");
        return !e || e[0] != '0';
    }();
    static const bool sparse_down_opt = [] {
        const char* e = std::getenv("BASALT_NUMA_SPARSE_DOWN");
        return e && e[0] == '1';
    }();
    if (!wide_opt || sparse_down || numa_G_ < 2 || tune_low_ != 0 ||
        f.gu_type != GGML_TYPE_MXFP4 || f.d_type != GGML_TYPE_MXFP4 || f.d_act != GGML_TYPE_Q8_0 ||
        f.n_ffk != f.n_ff || (f.n_ff % numa_G_ != 0) || ((f.n_ff / numa_G_) % 32 != 0) ||
        (f.n_embd % numa_G_ != 0) || !mxfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        return MAXT;
    }
    const int g_d = (int) f.n_embd / numa_G_;
    if (sparse_down_opt && (f.relu2_cap > 0.f) && cpu_avx2_ok() && mxfp4_sparse_down_fits(g_d, (int) f.n_ff)) {
        return MAXT;
    }
    return kJobMaxT;
}

void ExpertPool::split_wide_jobs(const ExpertJobMulti* jobs, int n, std::vector<ExpertJobMulti>& out) const {
    out.clear();
    out.reserve((size_t) n * 2);
    for (int e = 0; e < n; ++e) {
        const ExpertJobMulti& j = jobs[e];
        if (j.nt <= MAXT) {
            out.push_back(j);
            continue;
        }
        for (int t0 = 0; t0 < j.nt; t0 += MAXT) {
            ExpertJobMulti c{};
            c.blob = j.blob;
            c.fmt = j.fmt;
            c.act_q8_1 = j.act_q8_1;
            c.numa_sparse_down = j.numa_sparse_down;
            for (int g = 0; g < 8; ++g) c.numa_blobs[g] = j.numa_blobs[g];
            c.numa_dirty = (t0 == 0) ? j.numa_dirty : nullptr;
            const int k = (std::min)(MAXT, j.nt - t0);
            c.nt = k;
            for (int t = 0; t < k; ++t) {
                c.nact[t] = j.nact[t0 + t];
                c.out[t] = j.out[t0 + t];
            }
            out.push_back(c);
        }
    }
}

bool ExpertPool::try_start_numa_batch(const NativeFmt& f, ExpertJobMulti* jobs, int n, double& gu_share, uint32_t& ep) {
    if (n <= 0 || n > kMaxSplitMulti || numa_G_ < 2 || tune_low_ != 0 ||
        active_.load(std::memory_order_acquire) != n_ ||
        f.gu_type != GGML_TYPE_MXFP4 || f.d_type != GGML_TYPE_MXFP4 || f.d_act != GGML_TYPE_Q8_0 ||
        f.n_ffk != f.n_ff || (f.n_ff % numa_G_ != 0) || ((f.n_ff / numa_G_) % 32 != 0) ||
        (f.n_embd % numa_G_ != 0) || !mxfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        return false;
    }
    for (int g = 0; g < numa_G_; ++g) {
        if (numa_gsize_arr_[g] <= 0) return false;
    }
    const int g_ff = (int) f.n_ff / numa_G_;
    const int g_d = (int) f.n_embd / numa_G_;
    int max_nt = 0;
    const bool sparse_down = jobs[0].numa_sparse_down;
    for (int i = 0; i < n; ++i) {
        if (jobs[i].nt <= 0 || jobs[i].nt > kJobMaxT) return false;
        if (jobs[i].fmt != nullptr || jobs[i].numa_sparse_down != sparse_down) return false;
        for (int g = 0; g < numa_G_; ++g) {
            if (jobs[i].numa_blobs[g] == nullptr) return false;
        }
        if (jobs[i].nt > max_nt) max_nt = jobs[i].nt;
    }
    // Sparse column-major W_down shards are only valid for gateless MXFP4; never read them as dense.
    if (sparse_down) {
        if (!(f.relu2_cap > 0.f) || !cpu_avx2_ok() || !mxfp4_sparse_down_fits(g_d, (int) f.n_ff)) {
            return false;
        }
    }
    // If a dirty expert was split across multiple MAXT jobs in this batch, disable dynamic host-assist chunking
    // for this batch so every node copies and computes in deterministic job order without racing on the same rows.
    // Reject if an earlier job would read the same shard before the dirty job refreshes it.
    bool has_dup_dirty = false;
    for (int i = 0; i < n; ++i) {
        if (jobs[i].numa_dirty == nullptr) continue;
        for (int k = 0; k < n; ++k) {
            if (k == i || jobs[k].numa_blobs[0] != jobs[i].numa_blobs[0]) continue;
            if (k < i && jobs[k].numa_dirty == nullptr) return false;
            has_dup_dirty = true;
        }
    }
    static const bool pipe_opt = [] {
        const char* e = std::getenv("BASALT_NUMA_PIPE");
        return !e || e[0] != '0';
    }();
    static const bool mxfp4_exact = [] {
        const char* e = std::getenv("BASALT_MXFP4_EXACT");
        return e && e[0] == '1';
    }();
    static const bool wide_t_on = [] {
        const char* e = std::getenv("BASALT_MXFP4_WIDE_T");
        return !e || e[0] != '0';
    }();
    const bool use_wide = (max_nt > MAXT);
    bool use_local_ff = false;
    {
        const size_t lff_stride = ((size_t) g_ff + 15u) & ~(size_t) 15u;
        const size_t need_b = (((size_t) n * (size_t) max_nt * lff_stride * sizeof(float)) + 4095u) & ~(size_t) 4095u;
        if (numa_ff_local_bytes_ < need_b || numa_ff_local_[0] == nullptr) {
            for (int g = 0; g < numa_G_; ++g) {
                if (numa_ff_local_[g] != nullptr) {
                    basalt::platform::free_numa_bound(numa_ff_local_[g], numa_ff_local_bytes_);
                    numa_ff_local_[g] = nullptr;
                }
            }
            numa_ff_local_bytes_ = 0;
            bool ok = true;
            for (int g = 0; g < numa_G_; ++g) {
                void* p = basalt::platform::alloc_numa_bound(need_b, numa_node_id_[g]);
                if (p == nullptr) { ok = false; break; }
                numa_ff_local_[g] = static_cast<float*>(p);
            }
            if (ok) {
                numa_ff_local_bytes_ = need_b;
            } else {
                for (int g = 0; g < numa_G_; ++g) {
                    if (numa_ff_local_[g] != nullptr) {
                        basalt::platform::free_numa_bound(numa_ff_local_[g], need_b);
                        numa_ff_local_[g] = nullptr;
                    }
                }
            }
        }
        if (numa_ff_local_bytes_ >= need_b && numa_ff_local_[0] != nullptr) {
            use_local_ff = true;
            numa_ff_local_stride_ = lff_stride;
            numa_ff_local_max_nt_ = max_nt;
        }
    }
    auto ensure_socket_reps = [&](size_t need_b) -> bool {
        const int nrep = (numa_G_ >= 2) ? 2 : 1;
        if (numa_fd_rep_bytes_ < need_b || numa_fd_nrep_ != nrep || numa_fd_rep_[0] == nullptr) {
            for (int r = 0; r < kMaxNuma; ++r) {
                if (numa_fd_rep_[r] != nullptr) {
                    basalt::platform::free_numa_bound(numa_fd_rep_[r], numa_fd_rep_bytes_);
                    numa_fd_rep_[r] = nullptr;
                }
            }
            numa_fd_rep_bytes_ = 0;
            numa_fd_nrep_ = 0;
            bool ok = true;
            for (int r = 0; r < nrep; ++r) {
                const int nd = numa_node_id_[(r == 0) ? 0 : (numa_G_ / 2)];
                void* p = basalt::platform::alloc_numa_bound(need_b, nd);
                if (p == nullptr) { ok = false; break; }
                numa_fd_rep_[r] = static_cast<uint8_t*>(p);
            }
            if (ok) {
                numa_fd_rep_bytes_ = need_b;
                numa_fd_nrep_ = nrep;
            } else {
                for (int r = 0; r < nrep; ++r) {
                    if (numa_fd_rep_[r] != nullptr) {
                        basalt::platform::free_numa_bound(numa_fd_rep_[r], need_b);
                        numa_fd_rep_[r] = nullptr;
                    }
                }
                return false;
            }
        }
        for (int g = 0; g < numa_G_; ++g) numa_fd_rep_of_[g] = (nrep == 2 && g >= numa_G_ / 2) ? 1 : 0;
        return true;
    };
    bool use_fast_down = (!mxfp4_exact && !sparse_down && max_nt >= 3 && cpu_avx2_ok() &&
                          (wide_t_on || !use_wide));
    if (use_fast_down) {
        // Replicate pre-packed fast W_down activations per socket half (node 0 and node G/2): eliminates both
        // 64-core redundant prep_tokens_fast and cross-socket xGMI reads while keeping broadcast writes 4x smaller
        // than per-node replication on 8-node NPS4.
        const int nb_ff = (int) f.n_ff / 32;
        const int max_np = (max_nt + 7) / 8;
        const size_t y_stride = (((size_t) max_nt * (size_t) nb_ff * 32u) + 63u) & ~(size_t) 63u;
        const size_t m_stride = (size_t) max_np * (size_t) nb_ff;
        const size_t m_off = (((size_t) n * y_stride) + 63u) & ~(size_t) 63u;
        const size_t need_b = ((m_off + (size_t) n * m_stride * sizeof(Mxfp4FastBlkMeta)) + 4095u) & ~(size_t) 4095u;
        if (ensure_socket_reps(need_b)) {
            numa_fd_nb_ = nb_ff;
            numa_fd_y_stride_ = y_stride;
            numa_fd_m_off_ = m_off;
            numa_fd_m_stride_ = m_stride;
        } else {
            use_fast_down = false;
        }
    } else if (sparse_down && use_local_ff) {
        // Replicate full FP32 ff per socket half for sparse W_down: each node runs gu+relu2 locally into
        // numa_ff_local_[g], then broadcasts its g_ff slice to 2 socket-local replicas so Socket 1 avoids xGMI reads.
        const size_t ff_stride = ((size_t) f.n_ff + 15u) & ~(size_t) 15u;
        const size_t need_b = (((size_t) n * (size_t) max_nt * ff_stride * sizeof(float)) + 4095u) & ~(size_t) 4095u;
        if (ensure_socket_reps(need_b)) {
            use_fast_down = true;   // signals drain_numa that socket-local ff replicas are active for sparse_down
            numa_max_nt_ = max_nt;
            numa_ff_stride_ = ff_stride;
        } else {
            use_local_ff = false;
        }
    }
    if (use_wide) {
        const size_t ff_stride = ((size_t) f.n_ff + 15u) & ~(size_t) 15u;
        const size_t hq_stride = (((size_t) (f.n_ff / 32) * 34u) + 63u) & ~(size_t) 63u;
        if (!use_local_ff) {
            const size_t need_ff = (size_t) n * (size_t) max_nt * ff_stride;
            if (numa_ff_.size() < need_ff) numa_ff_.resize(need_ff);
        }
        const size_t need_hq = (size_t) n * (size_t) max_nt * hq_stride;
        if (numa_hq_.size() < need_hq) numa_hq_.resize(need_hq);
        numa_max_nt_ = max_nt;
        numa_ff_stride_ = ff_stride;
        numa_hq_stride_ = hq_stride;
    }
    nfmt_ = &f;
    mjobs_ = jobs;
    fused_n_ = n;
    numa_use_wide_ = use_wide;
    numa_use_local_ff_ = use_local_ff;
    numa_use_fast_down_ = use_fast_down;
    numa_sparse_down_ = sparse_down;
    gu_share = (double) f.down_off / (double) (f.down_off + f.d_row * (size_t) f.n_embd);
    // Pick wider 4-row-aligned chunks on the host-assisted node (~8 chunks/exp for n>=4, ~10-12 for small n)
    // to cut atomic RMWs and TokBufFast prep churn while preserving tail balance when core 0 joins late.
    // For single-expert batches (n==1), upgrade to an exact multiple of the host node's thread count (h_thr)
    // only when it strictly improves sync balance without worsening the async (h_thr-1)-worker tail.
    const int h_thr = (numa_host_group_ >= 0) ? (numa_gsize_arr_[numa_host_group_] + 1) : 0;
    auto pick_chunk = [n, h_thr](int rows, int min_chunks) -> int {
        int base_c = 0;
        const int cap = rows / (min_chunks > 0 ? min_chunks : 1);
        for (int c = (cap / 4) * 4; c >= 8; c -= 4) {
            if (rows % c == 0) { base_c = c; break; }
        }
        if (base_c == 0) {
            if (rows % 12 == 0) base_c = 12;
            else if (rows % 16 == 0) base_c = 16;
            else if (rows % 8 == 0) base_c = 8;
            else return 0;
        }
        if (n == 1 && h_thr >= 2) {
            const int base_k = rows / base_c;
            const int w = h_thr - 1;
            if ((base_k % h_thr) != 0) {
                const int base_async = (base_k + w - 1) / w;
                for (int mult : {2, 3, 4}) {
                    const int k = h_thr * mult;
                    if (k <= base_k || (rows % k) != 0) continue;
                    const int c = rows / k;
                    if (c < 12 || (c % 4) != 0) continue;
                    const int cand_async = (k + w - 1) / w;
                    if (cand_async * base_k <= base_async * k) return c;
                }
            }
        }
        return base_c;
    };
    bool any_dirty = false;
    for (int i = 0; i < n; ++i)
        if (jobs[i].numa_dirty != nullptr) { any_dirty = true; break; }
    const int min_chunks = (n >= 4) ? 8 : 10;
    const int gu_ch = pick_chunk(g_ff, min_chunks);
    int d_ch = 0;
    if (sparse_down) {
        // Sparse W_down requires 16-row-aligned chunks; prefer 64/32-row passes when enough chunks exist for 8 threads.
        if (n * (g_d / 64) >= 24 && g_d % 64 == 0) d_ch = 64;
        else if (n * (g_d / 32) >= 16 && g_d % 32 == 0) d_ch = 32;
        else if (g_d % 16 == 0) d_ch = 16;
    } else {
        d_ch = pick_chunk(g_d, min_chunks);
    }
    numa_host_assist_ = (!(sparse_down && any_dirty) && !has_dup_dirty && numa_host_group_ >= 0 && gu_ch > 0 && d_ch > 0);
    numa_pipe_ = pipe_opt && !(sparse_down && any_dirty);
    for (int g = 0; g < numa_G_; ++g) {
        numa_done_left_[g].v.store(numa_gsize_arr_[g], std::memory_order_relaxed);
        if (numa_pipe_) {
            const int parts = (numa_host_assist_ && g == numa_host_group_) ? (g_ff / gu_ch) : numa_gsize_arr_[g];
            for (int e = 0; e < n; ++e) numa_gu_exp_left_[g].gu_left[e].v.store(parts, std::memory_order_relaxed);
        } else {
            numa_gu_left_[g].v.store(numa_gsize_arr_[g], std::memory_order_relaxed);
        }
    }
    if (numa_pipe_) {
        for (int e = 0; e < n; ++e) numa_exp_ready_[e].v.store(0, std::memory_order_relaxed);
    } else {
        numa_nodes_ready_.store(0, std::memory_order_relaxed);
    }
    if (numa_host_assist_) {
        numa_h_gu_chunk_ = gu_ch;
        numa_h_d_chunk_ = d_ch;
        numa_h_gu_next_.store(0, std::memory_order_relaxed);
        if (!numa_pipe_) numa_h_gu_done_.store(0, std::memory_order_relaxed);
        numa_h_d_next_.store(0, std::memory_order_relaxed);
    }
    mode_.store(10, std::memory_order_release);
    njobs_ = n_;
    ep = begin_batch(n_);
    numa_batches_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void ExpertPool::run_split_multi_native_locked(const NativeFmt& f, ExpertJobMulti* jobs, int n) {
    if (n <= 0) return;
    idle_stop();
    auto run_numa_chunk = [&](ExpertJobMulti* cjobs, int cn, double& gu_share) -> bool {
        uint32_t ep = 0;
        if (!try_start_numa_batch(f, cjobs, cn, gu_share, ep)) return false;
        if (numa_host_assist_) drain(-1, ep);
        wait_done(n_);
        for (int e = 0; e < cn; ++e)
            if (cjobs[e].numa_dirty != nullptr) *cjobs[e].numa_dirty = 0;
        hstate_.store(kIdle, std::memory_order_relaxed);
        hstate_ms_.store(now_ms(), std::memory_order_relaxed);
        return true;
    };
    // more distinct experts than buffers: run them in batches
    for (int b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const int nb = (std::min)(kMaxSplitMulti, n - b0);
        const auto a = std::chrono::steady_clock::now();
        double gu_share = 0;
        if (!run_numa_chunk(jobs + b0, nb, gu_share)) {
            bool has_wide = false;
            for (int e = 0; e < nb; ++e)
                if (jobs[b0 + e].nt > MAXT) { has_wide = true; break; }
            if (has_wide) {
                split_wide_jobs(jobs + b0, nb, fallback_jobs_);
                for (int s0 = 0; s0 < (int) fallback_jobs_.size(); s0 += kMaxSplitMulti) {
                    const int sb = (std::min)(kMaxSplitMulti, (int) fallback_jobs_.size() - s0);
                    if (!run_numa_chunk(fallback_jobs_.data() + s0, sb, gu_share)) {
                        run_phase(8, split_multi_batch(f, fallback_jobs_.data() + s0, sb, gu_share));
                    }
                }
            } else {
                run_phase(8, split_multi_batch(f, jobs + b0, nb, gu_share));
            }
        }
        // the three steps are not timed apart: the batch's time is shared out by the bytes of the two projections
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        ms_multi_gu += ms * gu_share;
        ms_multi_down += ms * (1.0 - gu_share);
    }
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    mode_.store(0, std::memory_order_relaxed);
}

}  // namespace basalt::kernels::cpu
