// Per-card workspace and queued progress records for the DeepSeek prompt loop.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::deepseek41::prefill_detail {

// One card's part of the run: its ops' layer state stands there already, this is the chunk's working set.
struct Card {
    std::unique_ptr<PrefillFfn> ffn;
    std::vector<void*> allocs;
    bool batch_open = false;   // this card's ops hold this read's batched attention
    float *x = nullptr, *cur = nullptr, *normed = nullptr, *attn = nullptr, *moe = nullptr,
          *sh = nullptr, *sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
          *rlogits = nullptr, *rw = nullptr, *kv_dev = nullptr, *rows_all = nullptr;
    int32_t* ids = nullptr;
    uint8_t* q8 = nullptr;
    cudaStream_t stage_st = nullptr;          // the Engram H2D copies of the layer ahead, beside this card's stream
    cudaEvent_t stage_host[2] = {nullptr, nullptr};   // a host piece's copy is done, so its slot may be refilled
    uint8_t* stage_raw = nullptr;             // a chunk's raw Engram rows, expanded on the card
    size_t stage_raw_bytes = 0;
    cudaEvent_t stage_ready = nullptr;        // the staged layer's last copy is done
    cudaEvent_t stage_free = nullptr;         // the last user of rows_all is done with it
    std::vector<cudaEvent_t> wait_ev;         // [2 per Engram layer] the layer's stream around its wait

    void release_gpu() {
        if (stage_st) cudaStreamSynchronize(stage_st);   // a copy still landing reads rows_all
        ffn.reset();   // drain the ID stream before freeing its source, even if recording completion failed
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        for (cudaEvent_t e : wait_ev)
            if (e) cudaEventDestroy(e);
        wait_ev.clear();
        for (cudaEvent_t& e : stage_host) {
            if (e) cudaEventDestroy(e);
            e = nullptr;
        }
        if (stage_free) { cudaEventDestroy(stage_free); stage_free = nullptr; }
        if (stage_ready) { cudaEventDestroy(stage_ready); stage_ready = nullptr; }
        if (stage_raw) { cudaFree(stage_raw); stage_raw = nullptr; }
        if (stage_st) { cudaStreamDestroy(stage_st); stage_st = nullptr; }
    }
};

struct Tick {
    const std::function<void(int)>* fn = nullptr;
    int tokens = 0;
};
inline void CUDART_CB tick(void* p) {
    const Tick* t = (const Tick*) p;
    if (t->fn && *t->fn) (*t->fn)(t->tokens);
}

// The Engram rows of a chunk, requested ahead of it into one of the host's two read sets (`set`). A ticket left open
// holds the reader's pointer into it.
struct EngramReads {
    int64_t pos0 = -1;
    int T = 0, set = -1;
    uint64_t hash = 0;
    std::vector<ngram::PleReader::Ticket> tickets;
    std::vector<uint8_t> open, issued;   // asked for and not yet collected; issued this chunk

    void finish(ngram::PleReader& reader) {
        std::string ignored;
        for (size_t k = 0; k < open.size(); ++k)
            if (open[k]) reader.collect(tickets[k], ignored);
        open.clear();
    }

    void open_set(const EngramReads& other, const EngramInfo& en, ngram::PleReader& reader,
                  const int32_t* tokens, int n_tok, int64_t pos, const std::vector<int32_t>& hist) {
        finish(reader);
        pos0 = pos; T = n_tok; set = other.set == 0 ? 1 : 0;
        hash = prefillp::engram_window_hash(en.hash.n_gram, tokens, n_tok, pos, hist);
        tickets.assign(en.layers.size(), {});
        open.assign(en.layers.size(), 0); issued.assign(en.layers.size(), 0);
    }

    void issue(size_t k, const EngramInfo& en, ngram::PleReader& reader, uint8_t* dst,
               const int32_t* tokens, const std::vector<int32_t>& hist) {
        if (issued[k]) return;
        int32_t prev[8] = {0};
        const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos0 - np + j;
            prev[j] = q >= 0 ? hist[(size_t) q] : 0;
        }
        std::vector<int32_t> ids((size_t) T * en.hash.n_cols());
        engram_hash(en.hash, (int) k, tokens, T, pos0, pos0 == 0 ? nullptr : prev, ids.data());
        std::vector<uint32_t> rows(ids.begin(), ids.end());
        tickets[k] = reader.issue(rows.data(), rows.size(), dst);
        issued[k] = open[k] = 1;
    }
};

/// Where a chunk's Engram staging went: the SSD wait, the CPU dequant, the CPU's copy and slot waits, and the GPU's
/// wait at the layer that reads the rows.
struct EngramTiming {
    double io = 0, dequant = 0, host = 0, wait = 0;
};

// dev rows [T][width] -> `<dir>/<name>.<layer>.<pos>.bin` per token, as the single-token loop writes them
inline void dump_rows_to_dir(const std::string& dir, const char* name, int layer, int64_t pos0, int T,
                             const float* dev, size_t width, int device, cudaStream_t st) {
    if (dir.empty()) return;
    core::OnDevice here(device);
    std::vector<float> h((size_t) T * width);
    cudaStreamSynchronize(st);
    basalt::core::device_copy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int t = 0; t < T; ++t) {
        const std::string path = dir + "/" + name + "." + std::to_string(layer) + "." +
                                 std::to_string(pos0 + t) + ".bin";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(h.data() + (size_t) t * width, sizeof(float), width, f);
            std::fclose(f);
        }
    }
}

}  // namespace basalt::models::deepseek41::prefill_detail
