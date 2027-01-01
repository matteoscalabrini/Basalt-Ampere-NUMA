<p align="center">
  <img src="assets/hero-banner.svg" alt="Basalt-Ampere-NUMA — sm_86 Multi-GPU Peer + Dual-EPYC NPS4 NUMA Inference Engine" width="100%">
</p>

<p align="center">
  <a href="#verified-same-clock-ab-benchmarks"><img src="https://img.shields.io/badge/Target-NVIDIA%20Ampere%20sm__86-F2662B?style=flat-square" alt="NVIDIA Ampere sm_86"></a>
  <a href="#system-architecture"><img src="https://img.shields.io/badge/NUMA-8--Node%20NPS4%20AVX2%20Mode--10-0EA5E9?style=flat-square" alt="8-Node NPS4 NUMA"></a>
  <a href="#reference-hardware--production-profiles"><img src="https://img.shields.io/badge/Models-DeepSeek--V4.1%20552B%20%7C%20Mistral--5%20422B-10B981?style=flat-square" alt="Frontier MoE Models"></a>
  <a href="#verification--quality-gates"><img src="https://img.shields.io/badge/Parity-23%2F23%20GPU%20%2B%2010%2F10%20CPU%20%2B%205%2F5%20Needles-8B5CF6?style=flat-square" alt="Parity Verified"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748B?style=flat-square" alt="MIT License"></a>
</p>

**Basalt-Ampere-NUMA** is an NVIDIA Ampere (`sm_86` — RTX 3090, RTX 3080, RTX A6000) and multi-socket / NPS4 NUMA C++20/CUDA inference engine, forked from [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) (`ampere-sm86`, `v0.10.0-ampere.1`) on top of [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) and upstream [jesdga95/basalt](https://github.com/jesdga95/basalt).

It is engineered for **frontier 422B–552B mixture-of-experts (MoE) inference up to 1M FP16 KV context** on multi-GPU Ampere + multi-socket/NPS4 AMD EPYC or Intel Xeon servers — removing both the Ampere FP8/MXFP4 Tensor-Core prefill bottleneck and the cross-socket NUMA memory-bandwidth wall during hybrid GPU+CPU decode, with **zero quality loss** (every kernel verified against FP64/FP32 parity suites and long-context needle retrieval).

| Capability | Design & Measured Impact (`9f7663f0b` on 5× RTX 3090 + Dual EPYC 7532 NPS4) |
|---|---|
| **Ampere `sm_86` Tensor-Core Prefill** | 142 TFLOP/s zero-spill FP16-accum `moe_mxfp8` (2× Ampere FP32-accum rate), 1-PRMT E4M3/FP4 unpack, 2-part FP32-exact FP16-TC sparse indexer + auto `topk12` (`>= 16K`), `sm_86` GPU MXFP8 Engram dequant (**`0 ms` exposed** vs `172–176 ms/8K`), up to **`2,185 pp/s`** @ 66K |
| **5-GPU Multi-Peer & 4-Way TP-Attn** | 4-way MXFP8 Tensor-Parallel Attention (`TpAttn`), 4-peer parallel decode striping (`PeerSplit` / `PeerDirect`), fused `Q8_1` quant+P2P broadcast, VRAM slot reclamation (**`+125` DS4.1 / `+317` M5 expert slots**), **`>= 249 MiB`** post-66K free VRAM on every GPU (`0 OOMs`) |
| **8-Node NPS4 NUMA AVX2 Pool** | `MPOL_BIND` + `MADV_HUGEPAGE` row-sharded MXFP4 shadow tier, hierarchical mode-10 barriers, zero-spill fast & `wide-nt` (`T=9..32`) AVX2 kernels, 2-socket replicated `W_down`, sustaining **`216.6 GB/s`** live DS4.1 / **`206.6 GB/s`** M5 on 16-ch DDR4-2400 (~70.5% of raw `307.2 GB/s` DRAM peak) with `0%` sync PCIe stalls |
| **Speculative Drafters & Serving** | DSpark (`cp.async` MoE + mapped-host `markov_w1`) reaching **`94.4 t/s`** greedy prose / **`240.4 t/s`** edit on DeepSeek-V4.1 552B; batched MTP with side-stream peer overlap reaching **`96.1 t/s`** `bs=4` aggregate / **`168.0 t/s`** edit on Mistral-5 422B; OpenAI & Anthropic APIs, vision, fail-closed safety |

---

## Verified Same-Clock A/B Benchmarks

> **Controlled A/B Methodology:** Every baseline (`e1fd1ed8d` / `e1fd1ed8d2`, Wave 3a safety baseline) and integrated candidate (`9f7663f0b` / `9f7663f0b8`, `perf/wave3-integrated`, 33 linear commits) run was executed **fresh on `:10002`** with an empty `--conversation-cache-dir`, identical initial `expert_profile.prof`, default environment (`BASALT_TOPK12` unset → auto `>= 16K`; `BASALT_DECODE_GRAPH=0`; `BASALT_NUMA_SPARSE_DOWN=0`), and locked NVML clocks (**GPU 0: `400 W @ 1850 MHz`**, **Peers 1–4: `300 W @ 1750 MHz`**, `+150 MHz` VF offset) on **2× AMD EPYC 7532 (64C/128T, 8-node NPS4) + 1 TiB 16-ch DDR4-2400 ECC + 5× RTX 3090 24 GiB (`sm_86`)**.

<p align="center">
  <img src="assets/bench-decode-ab.svg" alt="Controlled Same-Clock Decode Throughput A/B Benchmark — DeepSeek-V4.1-Flash 552B and Mistral-5-Flash-422B" width="100%">
</p>

<p align="center">
  <img src="assets/bench-prefill-vram.svg" alt="Long-Context Prefill Throughput and 5-GPU VRAM Expert Slot Reclamation" width="100%">
</p>

### DeepSeek-V4.1-Flash 552B (`MXFP4`, 1M `FP16` KV, DSpark `spec=32`, 4-Way `TpAttn`, `bs=4`)

- **Expert Slots & VRAM (`0 OOMs`, `0` eager fallbacks):** `5,212 → 5,337` (**`+125` total**: GPU 0 `652 → 656` [`+4` via mapped `markov_w1`, drafter `1.81 → 1.80 ms/block`], Peers `4,560 → 4,681` [`+121`: P1 `1,153`, P2 `1,139`, P3 `1,153`, P4 `1,236`] out of `15,360`). Post-66K free VRAM (`nvidia-smi` GPUs 0–4): `[523, 909, 676, 937, 937] → [521, 249, 314, 323, 323] MiB` (**`>= 249 MiB` headroom on all 5 GPUs**).
- **Engram & CPU Pool Telemetry:** Prefill Engram overhead dropped from **`172–176 ms / 8K chunk` → `0 ms` exposed** on every chunk via deferred reads + `sm_86` GPU MXFP8 dequant. `TIER final`: `peer 71.2% → 71.5%`, `CPU 18.8% → 18.6%` (**`216.6 GB/s`** sustained across `4.96 TB` of DDR4-2400 reads).

| Benchmark | Workload | Base (`e1fd1ed8d`) | Wave 3 (`9f7663f0b`) | Delta | Parity / Telemetry |
|---|---|---:|---:|---:|---|
| `math_smoke` | `T=0`, 19×12 (228) | 43.4 t/s | **52.6 t/s** | **+21.2%** | **PASS**, exact greedy SHA (`d3a312d1c4a3`) |
| `prose_g` | `T=0`, 512 tok | 86.2 t/s (`28.19 ms`) | **94.4 t/s** (`23.73 ms`) | **+9.5%** | `peer 77.3% → 78.5%`, `cpu 12.6% → 11.3%` |
| `prose_t06` | `T=0.6`, 512 tok | 88.1 t/s | 86.5 t/s | -1.8% | Stochastic sampling (`dl=2.01`) |
| `code_g` | `T=0`, 512 tok | 101.7 t/s (`34.12 ms`) | **108.3 t/s** (`28.16 ms`) | **+6.5%** | `-17.5%` decode window latency |
| `solo_edit_1` | `T=0`, 768 tok | 173.1 t/s (`57.60 ms`) | **193.6 t/s** (`43.13 ms`) | **+11.8%** | `cpu 21.8% → 18.1%`, `-25.1%` window ms |
| `solo_edit_2` | `T=0`, 768 tok | 226.0 t/s | **240.4 t/s** | **+6.4%** | **Exact greedy SHA match** (`e8509df4971e`) |
| `bs4_mixed` | 4×512 aggregate | 132.8 t/s (`15.43 s`) | **135.2 t/s** (`15.14 s`) | **+1.9%** | Matched cold graphs & empty cache |
| `bs4_edit` | 4×768 aggregate | 140.8 t/s (`21.81 s`) | **142.9 t/s** (`21.50 s`) | **+1.5%** | Matched 3/4 cold prefill + 1/4 cached |
| `needle_1p5k` | ~1.6K prompt (`1,586t`) | 526.3 pp/s | **568.0 pp/s** | **+7.9%** | **PASS** (single chunk, `0 ms` Engram) |
| `needle_8k` | ~8.4K prompt (`8,433t`) | 1,017.9 pp/s | 1,008.3 pp/s | -0.9% | **PASS** |
| `needle_32k` | ~34K prompt (`33,932t`) | 1,859.2 pp/s | **1,940.1 pp/s** | **+4.3%** | **PASS** (auto `topk12 >= 16K` active) |
| `needle_64k` | ~66K prompt (`65,807t`) | 2,136.3 pp/s | **2,185.0 pp/s** | **+2.3%** | **PASS** (steady 8K chunks `2.91–2.97 s` ≈ 2,800 pp/s) |

*Opt-in finding (`BASALT_DECODE_GRAPH=1`, Pass-1 ref `e4fa40228e`): keep default **OFF** (`0`) — variable speculative `dl` churns `BatchGraphKey` on `bs=4` (`bs4_mixed 106.5 t/s`, `bs4_edit 122.8 t/s`) and costs ~208 MiB GPU 0 VRAM.*

### Mistral-5-Flash 422B (`MXFP4`, 131K `FP8` KV, Batched MTP `spec=16`, 4-Peer `PeerDirect`, `bs=4`)

- **Expert Slots & VRAM (`0 OOMs`, `0` reclaim warnings vs 2 on base):** `8,183 → 8,500` (**`+317` total**: GPU 0 `407 → 535` [`+128` via `Session::ensure()` `ext_` auto-regrow, cutting stranded boot VRAM `1,932 → 512 MiB`], Peers `7,776 → 7,965` [`+189`: `1,997 / 1,974 / 1,997 / 1,997` across 36 MoE layers] out of `18,944`). `peer_reserve=1080 MiB` restores full **`ring=6`** (`536 MiB/peer`) on 4096-row prefill with post-32K free VRAM **`[495, 965, 960, 965, 965] MiB`**.
- **CPU Pool Telemetry:** `199.9 → 206.6 GB/s` (**`10,995 → 10,217 ms`, `-7.1%` total CPU pool time**); VRAM hit `4.8% → 5.0%`, peer hit `79.8% → 80.4%`, CPU misses `15.4% → 14.6%`.

| Benchmark | Workload | Base (`e1fd1ed8d`) | Wave 3 (`9f7663f0b`) | Delta | Parity / Telemetry |
|---|---|---:|---:|---:|---|
| `math_smoke` | `T=0`, 19×12 (228) | 41.1 t/s | **41.6 t/s** | **+1.2%** | **PASS**, exact greedy SHA (`81d0dce86575`) |
| `prose_g` | `T=0`, 512 tok | 42.7 t/s (`41.45 ms`) | 42.3 t/s (**`40.19 ms`**) | -0.9% (**-3.0% win ms**) | Faster window (`dl 1.70` vs `1.77`); opt-in `SPARSE_DOWN=1` hits **45.5 t/s (+6.6%)** |
| `solo_edit_1` | `T=0`, 768 tok | 134.9 t/s (`57.52 ms`) | 126.0 t/s (`58.57 ms`) | -6.6% | Shorter draft chain (`dl 7.38` vs `7.76`); `cpu 19.9% → 18.7%` |
| `solo_edit_2` | `T=0`, 768 tok | 165.7 t/s | **168.0 t/s** | **+1.4%** | **Exact greedy SHA match** (`51401141eb5f`) |
| `bs4_mixed` | 4×512 aggregate | 92.1 t/s (`22.24 s`) | **96.1 t/s** (`21.30 s`) | **+4.4%** | Batched MTP + packed 16-warp MXFP8 + in-place conv + `share_scores` |
| `needle_32k` | ~33–35K prompt | 989.5 pp/s (`35,518t`) | 943.0 pp/s (`33,118t`) | -4.7%\* | **PASS**, **`ring=6` restored**; \*`33.1K` = 8×4096 + 350t tail vs `35.5K` = 8×4096 + 2,750t tail |

*Opt-in finding (`BASALT_NUMA_SPARSE_DOWN=1`, Pass-1 ref `e4fa40228e`): speeds low-`T` solo decode (`math_smoke 45.2 t/s [+10.0%]`, `prose_g 45.5 t/s [+6.6%]`), but active-column union saturation makes the dense default faster on wide `T >= 4..8` batches (`solo_edit_2 168.0` vs `149.6 t/s`, `bs4_mixed 96.1` vs `91.2 t/s`).*

<details>
<summary><strong>Isolated Cold-DDR4 NUMA Mode-10 CPU Pool Microbenchmarks (<code>pool_numa_wide_test --bench</code>, 64C Dual EPYC 7532 NPS4)</strong></summary>

Interleaved A/B (`e1fd1ed8d` vs Wave-3 Pass-1/Pass-2) over 8-node `MPOL_BIND` cold-DDR4 arenas (`2.41 GB` DS4.1 / `1.87 GB` M5), verifying isolated CPU pool scaling:

| Microbenchmark Shape | Base (`e1fd1ed8d`) | Wave 3 (Mode-10 Optimized) | Effective BW / Speedup |
|---|---:|---:|---:|
| `barrier_tiny` (`n=1`, `T=1` / `T=4`) | `21.0–21.5` / `24.8–25.2 µs` | **`14.3–16.6` / `15.6–16.9 µs`** | **-27% / -35% barrier latency** |
| `DS41_gated` `n=1`, `T=4` (Pass-2 balanced chunks) | `139.1 µs` (`135 GB/s`) | **`119.8 µs` (`157 GB/s`)** | **+16.1%** (`+15.2–16.1%` across `T=3..8`) |
| `DS41_gated` `n=16` (`300.8 MB`), `T=4 / T=8` | `1,691–2,004` / `2,965–3,649 µs` | **`1,593–1,618` / `2,592–2,924 µs`** | **`187.4` / `109.5 GB/s` (+14% / +19%)** |
| `DS41_gated` `n=16` (`300.8 MB`), `T=12 / T=16` | `4,891–4,907` / `6,185–6,229 µs` | **`3,691–3,699` / `4,637–4,651 µs`** | **`81.4` / `64.8 GB/s` (+32.6% / +33.6%)** |
| `M5_dense` `n=16` (`187.2 MB`), `T=4 / T=8 / T=16` | `1,814` / `3,422` / `5,926 µs` | **`1,257` / `1,985` / `3,313 µs`** | **+44.3% / +72.4% / +78.8%** (`n=4 T=8`: **+79.5%**) |
| `M5_sparse` (`SPARSE_DOWN=1`), `n=16`, `T=1 / T=4 / T=16` | `650` / `1,578` / `5,700 µs` | **`520` / `1,084` / `3,598 µs`** | **+24.8% / +45.6% / +58.4%** (`T=1` peak **`359.5 GB/s`**) |

</details>

<details>
<summary><strong>Extended Ultra-Long-Context & Real-World Production Telemetry (Up to 480K Context)</strong></summary>

Measured on the same 5× RTX 3090 + Dual EPYC 7532 NPS4 rig in extended real-world sessions (separate from the `<= 65,536`-token controlled A/B suite above):

| Model & Workload | Context / Prompt | Prefill (`pp`) | Decode (`tg`) | Notes |
|---|---|---:|---:|---|
| DeepSeek-V4.1-Flash synthetic needle sweep (`166K`) | 166,483 tok | **2,377.2 pp/s** (peak 8K: 2,814) | 84.1 t/s | 5/5 needles PASS (`1K–166K`) |
| DeepSeek-V4.1-Flash diverse real codebase (`16K–245K`) | 245,940 tok | **1,892 pp/s** avg (`2,220` @ 16K) | — | 251/261 active RAM experts per chunk |
| DeepSeek-V4.1-Flash multimodal session (`467K → 480K`) | 467,050 tok + 51 images | **1,238 pp/s** full prompt | **111.1 t/s sustained** | 2,500 generated tokens at ~480K FP16 KV |
| Mistral-5-Flash 422B 4-peer `PeerDirect` needle (`80K`) | 79,641 tok | **1,339 pp/s** (`59.5 s`) | **48.7–51.3 t/s** | 3/3 needles PASS (`1K–80K`) |

</details>

---

## System Architecture

<p align="center">
  <img src="assets/architecture-overview.svg" alt="Basalt-Ampere-NUMA Three-Tier Hybrid Execution Architecture" width="100%">
</p>

Basalt-Ampere-NUMA partitions a 422B–552B MoE model across three latency-tiered memory domains so every decode window and prefill chunk exercises all 5 GPUs and all 16 DDR4 channels concurrently without synchronous PCIe fetch stalls:

1. **Tier 1 — Primary GPU 0 (`sm_86`, 24 GiB):** Hosts the execution control plane, full KV cache pool (up to 1M FP16 on DeepSeek-V4.1 / 131K FP8 on Mistral-5), attention/indexer kernels (coordinating 4-way MXFP8 `TpAttn` on DeepSeek-V4.1), speculative drafters (DSpark with mapped-host `markov_w1` or batched MTP with `side_` stream overlap), GPU MXFP8 Engram dequant, and the hottest GPU 0 expert slots (with automatic `ext_` regrow after KV allocations).
2. **Tier 2 — 4× Peer GPUs (`sm_86`, 96 GiB VRAM):** Hold the majority of VRAM-resident routed experts (~78–81% of decode expert traffic). All four peers execute concurrently on every layer via `PeerSplit` (DeepSeek-V4.1) and `PeerDirect` CUDA graphs (Mistral-5), fed by a stack-free fused `quantize_q8_1_push_p2p` activation broadcast and backed by shadow-RAM H2D-only expert swaps. During prefill, `PeerShare` fans RAM-resident experts across all 5 GPUs with shared pinned activations and fused host FP32 reduction.
3. **Tier 3 — Dual-EPYC 8-Node NPS4 NUMA Host Tier (1 TiB 16-ch DDR4-2400):** Holds cold MXFP4 experts in an `MPOL_BIND` + `MADV_HUGEPAGE` row-sharded shadow tier across all 8 NUMA nodes (plus 2-socket replicated pre-packed `W_down` buffers). Mode-10 pinned AVX2 workers stream strictly local DDR4 channels with hierarchical per-node barriers, balanced `n=1` host-assist chunks, and zero leaked AVX-512 (`zmm`) instructions. With `--bus-mode cpu-only`, decode incurs `0.0%` synchronous PCIe stalls while prefill co-executes CPU+GPU experts up to `T=4096`.

---

## Fork Lineage & Engineering Stack

### Repository Lineage

| Fork | Primary Target | Role in Lineage |
|---|---|---|
| [jesdga95/basalt](https://github.com/jesdga95/basalt) | NVIDIA Blackwell (`sm_120`, `sm_121`) | Upstream C++20/CUDA inference engine, `.basalt` pack format, OpenAI/Anthropic server, and model family suite |
| [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) | NVIDIA Ada Lovelace (`sm_89`) | Community Ada port (`v0.10.0-ada.2`), `sm_89` kernels and multi-arch build guards |
| [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) | NVIDIA Ampere (`sm_86`) | Community Ampere port (`ampere-sm86`, `v0.10.0-ampere.1`), software FP8/NVFP4 fallbacks, single-GPU `sm_86` parity |
| **matteoscalabrini/Basalt-Ampere-NUMA** | **Ampere `sm_86` Multi-GPU + NPS4 NUMA** | **This fork:** 142 TFLOP/s `sm_86` MoE prefill, 4-way TP-Attn, 4-peer parallel decode striping, 8-node NPS4 AVX2 mode-10 pool, VRAM slot reclamation, Wave 3a safety invariants, and Wave 3b DeepSeek-V4.1 / Mistral-5 optimizations |

### Architectural Additions by Engineering Wave

| Wave / Layer | Key Engineering Contributions |
|---|---|
| **Foundation (`sm_86` & Multi-Peer)** | Branchless 1-PRMT E4M3→FP16/BF16 unpack; 142 TFLOP/s zero-spill FP16-accum `moe_mxfp8` (MXFP8 & W4A8 MXFP4); 2-part FP32-exact FP16-TC sparse indexer (`0 / 24,576` index diffs); 5-GPU `PeerShare` prefill fanout + shared pinned `q8_1` broadcast + fused host FP32 reduction; Mistral-5-Flash-422B (`92×512`) + `sm_86` SDSA/GDP `cp.async` kernels; 4-peer `PeerSplit` & `PeerDirect` decode striping; `MPOL_BIND` NUMA shadow tier (`--numa-shard`, `--bus-mode`); AVX-VNNI-INT8 binutils portability probe |
| **Wave 1 (NUMA Mode-10 & Fused P2P)** | Fused `quantize_q8_1_push_p2p` + zero-quant CPU MXFP4; O(1) direct-index expert dedup; 8-node NUMA shadow wired into prefill `CpuRows` (co-execution up to `T=4096`); pipelined per-expert NUMA mode 10 with `prep_tag` caching & L3 prefetch; `wide-nt` L1D weight-reuse tiling (`nt=9..32`); scoped Core 0 host-assist pinning (`ScopedCpuPin`); fractional `ext_` slot allocation; ZFS ARC free-RAM accounting |
| **Wave 2 (TP-Attn & Shadow-RAM Swaps)** | 4-way MXFP8 Tensor-Parallel Attention (`TpAttn`) on DeepSeek-V4.1 across 4 GPUs; shadow-RAM H2D-only peer expert swaps + per-peer pacing + idle reconciler; batch Engram overlap; peer graph OOM eviction & eager fallback; persistent learned expert profiles across restarts |
| **Wave 3a (Correctness & Safety Invariants)** | Verified bidirectional P2P probe in `TpAttn`; fail-closed transfer, spill-read, and pageable-copy guards; segmented cache read bounds & aliased profile rejection; multi-device CUDA kernel caches + `PeerExperts` error drain + scoped doorbells; unsafe yielded prompt-prefix reuse rejection; removal of sampled lookup-adoption & draft-width lookahead biases; non-finite parity enforcement; RAII pool gate & NUMA sparse metadata binding |
| **Wave 3b — CPU NUMA Pool** | Isolated per-node pool atomics & hierarchical mode-10 barrier; zero-spill AVX2 MXFP4 fast/wide kernels (`8–20×` tighter accuracy: `4.6e-5` gu / `6.6e-6` down); NUMA-local `ff` + 2-socket replicated pre-packed `W_down`; balanced `n=1` host-assist chunking (`+16.1%` DS4.1 `n=1 T=4`); wide opt-in sparse `W_down` jobs up to `T=32` |
| **Wave 3b — VRAM & OOM Resilience** | Pinned-RAM VRAM mapping reserve reclaiming `+125` DS4.1 / `+317` M5 expert slots; mapped-host `DSpark markov_w1`; vision reserve gated on `--vision`; per-epoch `TpAttn` graph OOM negative-cache; Mistral-5 drafter direct fallback; tuned `320 MiB` DS4.1 non-TP peer reserve (`>= 249 MiB` post-66K free) & `1080 MiB` M5 reserve (`ring=6` 4096-row prefill); `Session::ensure()` GPU 0 `ext_` slot auto-regrow |
| **Wave 3b — DS4.1 & Mistral-5 GPU Kernels** | 16-warp grouped & packed-activation MXFP8 MMVQ; padded MQA QK^T & PRMT FP8/FP4 prefill attention; auto-enabled 12-bit histogram indexer `topk_kernel12` (`n_keys >= 16384`); deferred prefill Engram reads + `sm_86` GPU MXFP8 Engram dequant (`0 ms` exposed, `724.6 GB/s`); zero-stack `quantize_q8_1_push_p2p` & `scatter_attn_q8`; batched Mistral-5 MTP drafter with side-stream peer overlap; `float4` in-place DeltaProduct conv prep + batched `copy_rows_to_ptrs` + `share_scores` aliasing; `--reproducible` deterministic graph mode |

---

## Reference Hardware & Production Profiles

### Reference Multi-GPU + NUMA Rig

| Subsystem | Specification |
|---|---|
| **CPUs & NUMA Topology** | 2× AMD EPYC 7532 (64 physical cores / 128 threads total, Zen 2 AVX2), **8-node NPS4** (8 cores / 16 threads per node; Socket 0 = Nodes 0–3, Socket 1 = Nodes 4–7) |
| **System Memory** | **1 TiB ECC DDR4-2400** (16× 64 GiB across 16 channels, ~128 GiB/node, `307.2 GB/s` theoretical aggregate peak) |
| **GPUs** | **5× NVIDIA GeForce RTX 3090 24 GiB (`sm_86`, 120 GiB total VRAM)** — PCIe Gen4 host topology (GPU 0 on NUMA 3, GPUs 1–2 on NUMA 2 PHB, GPU 3 on NUMA 1, GPU 4 on NUMA 5) |
| **Controlled Benchmark Clocks / Caps** | NVML locked same-clock profile: **GPU 0: `400 W @ 1850 MHz`**, **Peers 1–4: `300 W @ 1750 MHz`** (`+150 MHz` VF offset) |
| **Software Stack** | Ubuntu 22.04 LTS (Linux 6.8), CUDA 13.0, GCC 13.4 (`-DCMAKE_CUDA_ARCHITECTURES=86`), CMake 3.24+ / Ninja |

### Live Production Serving Profiles

| Parameter | DeepSeek-V4.1-Flash (552B) | Mistral-5-Flash (422B) |
|---|---|---|
| **Pack Format / Quant** | `.basalt` v3 multi-part, **MXFP4** routed experts (`15,360` total) + MXFP8 dense/attn | `.basalt` **MXFP4** routed experts (`92×512`, `18,944` total) + MXFP8 dense/attn |
| **Context & KV Cache** | `--max-context 1048576` (**1M tokens**), `--kv fp16` (`3,200 B/pos`, unrounded) | `--max-context 131072` (**131K tokens**), `--kv fp8` (default, `528 B/pos/layer`) |
| **Speculative Drafter** | **DSpark** (`--spec 32`, mapped-host `markov_w1`) | **Batched MTP** (`--spec 16`, side-stream peer MoE overlap) |
| **Multi-GPU & NUMA Mode** | `--gpu all --gpu-mode peer --numa-shard --bus-mode cpu-only` (`4-way TpAttn` + `4-peer PeerSplit`) | `--gpu all --gpu-mode peer --numa-shard --bus-mode cpu-only` (`4-peer PeerDirect` CUDA graphs) |
| **Concurrency, Engram & Vision** | `--max-running 4`, `--ple-io ram`, `--vision dynamic` | `--max-running 4`, `--vision dynamic` |
| **Host Wrapper** | `numactl --interleave=all` (initial placement; mode-10 shadow uses explicit `MPOL_BIND`) | `numactl --interleave=all` (mode-10 shadow uses explicit `MPOL_BIND`) |

---

## Quick Start, CLI Flags & Tuning Knobs

### Build from Source

Requires **CUDA 13.0+**, **CMake 3.24+**, **Ninja**, and **GCC 13+** on Linux (or VS 2022+ on Windows). Always pass `-DCMAKE_CUDA_ARCHITECTURES=86` (omitting it defaults to Blackwell `sm_120`).

```sh
git clone https://github.com/matteoscalabrini/Basalt-Ampere-NUMA && cd Basalt-Ampere-NUMA
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBASALT_MODELS="deepseek41;mistral5"   # or -DBASALT_MODELS=all
cmake --build build -j"$(nproc)"
```

### Production Launch Examples

```sh
# DeepSeek-V4.1-Flash 552B MXFP4 — 5x RTX 3090 + 8-node NPS4 EPYC (1M FP16 KV, DSpark, Vision)
numactl --interleave=all bin/basalt serve \
  /path/to/DeepSeek-V4.1-Flash-1214-01.basalt \
  --host 127.0.0.1 --port 8080 \
  --gpu all --gpu-mode peer \
  --max-running 4 --max-context 1048576 --kv fp16 \
  --ple-io ram --spec 32 --vision dynamic \
  --numa-shard --bus-mode cpu-only
```

```sh
# Mistral-5-Flash 422B MXFP4 — 5x RTX 3090 + 8-node NPS4 EPYC (131K FP8 KV, Batched MTP, Vision)
numactl --interleave=all bin/basalt serve \
  /path/to/Mistral-5-Flash-422B-MXFP4.basalt \
  --host 127.0.0.1 --port 8080 \
  --gpu all --gpu-mode peer \
  --max-running 4 --max-context 131072 --kv fp8 \
  --spec 16 --vision dynamic \
  --numa-shard --bus-mode cpu-only
```

*Single-GPU or single-socket workstations can omit `--numa-shard` and `--bus-mode` (both default to upstream behavior).*

### Key CLI Flags

| Flag | Values / Default | Purpose |
|---|---|---|
| `--gpu` / `--gpu-mode` | `all` or comma list / `peer`, `split`, `pool` | Multi-GPU placement. `peer` runs primary layers on GPU 0 and stripes experts (and DS4.1 `TpAttn`) across up to 4 peer cards |
| `--numa-shard` | switch (default `off`) | Enables per-NUMA-node AVX2 worker pinning and `MPOL_BIND` + `MADV_HUGEPAGE` row-sharded MXFP4 shadow tier |
| `--bus-mode` | `adaptive` (default), `cpu-only`, `no-floor` | Controls decode-time synchronous PCIe offload on RAM misses; `cpu-only` eliminates synchronous `fetch_rows` stalls while keeping async H2D promotions and prefill DMA active |
| `--peer-reserve` | MiB per peer (auto default) | Post-pin free VRAM headroom reserved on each peer GPU (defaults tuned to `320 MiB` DS4.1 non-TP peer and `1080 MiB` M5 Flash `ring=6`) |
| `--kv` | DS4.1: `fp8` (default), `fp16` · M5: `fp8` (default), `int8` | KV cache storage format; `fp16` keeps unrounded DeepSeek latent/index caches |
| `--max-context` | tokens (default `8192`) | Per-conversation KV capacity (up to `1048576` on DeepSeek-V4.1) |
| `--spec` | integer window (`0` disables) | Speculative decoding window (`32` for DSpark on DS4.1, `16` for batched MTP on M5) |
| `--ple-io` | `direct` (default), `ram` | Engram / n-gram table I/O; `ram` locks the table in RAM for zero-I/O-wait GPU dequant |
| `--vision` | `off` (default), `dynamic`, `cpu`, or GPU index | Vision encoder residency (`dynamic` loads on demand and gates static VRAM reserve when off) |
| `--reproducible` | switch (default `off`) | Enforces deterministic multi-token / CUDA graph execution ordering |

### Environment Tuning Knobs (Defaults vs. Opt-In Overrides)

| Variable | Default | Mode | Effect & Guidance |
|---|---|---|---|
| `BASALT_DS41_TP_ATTN` | **Auto (`4` on ≥4 GPUs, `2` on 2–3)** | Active default | 4-way MXFP8 Tensor-Parallel Attention on DeepSeek-V4.1. Set `0`/`1` to disable or `2`/`4` to force degree |
| `BASALT_PEER_SPLIT` | **`1`** (≥3 GPUs, uniform packs) | Active default | Enables 4-peer concurrent per-layer decode striping (`PeerSplit` / `PeerDirect`). Set `0` for A/B comparison |
| `BASALT_TOPK12` | **Auto (`1` when `n_keys >= 16384`)** | Active default | 12-bit histogram sparse indexer top-k (`+4.3%` @ 32K, `+2.3%` @ 64K vs baseline, zero short-prompt penalty). Set `0` or `1` to force |
| `BASALT_PREFILL_NUMA_CPU` | **`1`** (`MAX_T=4096`, `SHARE_PCT=40`) | Active default | Co-executes RAM-resident prefill experts on the 8-node NUMA CPU pool alongside 5 GPUs. Set `0` to disable |
| `BASALT_NUMA_PIN_HOST` | **`1`** | Active default | Scopes Core 0 host-assist pinning to `drain_numa` via RAII `ScopedCpuPin` |
| `BASALT_DECODE_GRAPH` | **`0`** | **Opt-in (keep off)** | Per-composition batch head CUDA graphs on DS4.1; variable speculative `dl` churns `BatchGraphKey` at `bs=4` and costs ~208 MiB GPU 0 VRAM |
| `BASALT_NUMA_SPARSE_DOWN` | **`0`** | **Opt-in** | Column-major sparse `W_down` AVX2 kernel for ReLU² (Mistral-5). Speeds low-`T` solo decode (`+6.6%` `prose_g`), but dense default wins on wide `T >= 4..8` batches |
| `BASALT_MXFP4_EXACT` | **`0`** | **Diagnostic / Parity** | Forces exact reference AVX2 MXFP4 path instead of zero-spill fast kernel (`T >= 3`) |
| `BASALT_NUMA_SHARD` / `BASALT_BUS_MODE` | unset | Legacy fallback | Env-var equivalents of `--numa-shard` and `--bus-mode` (prefer CLI flags or `basalt_config.json`) |

---

## Verification & Quality Gates

Verified on `perf/wave3-integrated` @ `9f7663f0b` (5× RTX 3090 `sm_86`, CUDA 13.0, GCC 13.4, Ubuntu 22.04) — **23/23 GPU parity & fault tests + 10/10 CPU parity tests + 5/5 long-context needle recalls PASS (0 failures, 0 unexpected skips, 0 OOMs)**:

| Gate / Suite | Coverage | Result |
|---|---|---|
| **GPU Core / Tier / P2P (9/9)** | `expert_tier_grow_test`, `expert_tier_test`, `expert_tier_v8_homes_test`, `expert_cache_segmented_test`, `peer_reassign_test`, `peer_mapped_input_test`, `checkpoint_transfer_test`, `cuda_launch_test`, `doorbell_abort_test` | **9/9 PASS** |
| **GPU DeepSeek-V4.1 (8/8)** | `ds41_dspark_parity` (mapped `w1` bitwise FNV + 3.08× batch markov), `ds41_tp_attn_parity`, `ds41_engram_parity` (`698.95 µs`, `724.6 GB/s`), `ds41_attn_index_parity` (`topk12` + FP64 oracle), `ds41_prefill_attn_parity`, `ds41_attn_mqa_parity`, `ds41_ops_parity`, `ds41_prefill_ffn_parity` | **8/8 PASS** |
| **GPU Shared / Mistral-5 / Ampere (6/6)** | `mmvq_mx_parity` (incl. packed 16-warp MXFP8 up to `T=64`), `quantize_act_parity`, `mistral5_kernels_parity` (1-row in-place conv + `seg_of` + `copy_rows_to_ptrs`), `mistral5_sdsa_parity` (`idx_segs`), `mistral5_peer_exchange_parity` (400 stress returns), `ampere_moe_fp4_test` | **6/6 PASS** |
| **CPU NUMA & Core Parity (10/10)** | `mxfp4_cpu_rows_test`, `pool_numa_wide_test` (default + `BASALT_MXFP4_EXACT=1`), `peer_slot_plan_test`, `tp_attn_oom_test`, `mistral5_capture_or_direct_test`, `mistral5_draft_batch_collect_test`, `prefill_plan_test`, `engram_rows_test`, `context_policy_test` | **10/10 PASS** |
| **End-to-End Quality & Needles** | DS4.1 (`1.5K`, `8K`, `32K`, `64K`) + M5 (`32K`) needle retrieval; greedy `math_smoke` & `solo_edit_2` SHA verification on both models | **5/5 Needles PASS · Exact Greedy SHAs** |
| **Repository Hygiene** | `check_isa_isolation.py build`, `check_file_lines.py`, `check_stderr_logging.sh`, `check_cu_includes.sh` | **PASS (`0` AVX-512 leaks, `7 <= 7` >1000L files)** |

---

## Supported Models & Upstream Overview

Basalt-Ampere-NUMA builds all **12 upstream Basalt model families** under `-DCMAKE_CUDA_ARCHITECTURES=86` and exposes both OpenAI- and Anthropic-compatible APIs alongside the built-in web console.

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Mistral 5 Nano / Flash](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

<details>
<summary><strong>Single RTX 3090 (24 GB, sm_86) Reference Benchmark (Upstream Basalt-Ampere — Qwen4-35B-A3B, 65K ctx)</strong></summary>

| Model Quant | Engine | Decode Avg | Think Decode | Prefill (1K / 23K) | 4-Stream Conc. | Vision | VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---|
| **UD-IQ3_XXS** | `llama.cpp` (MTP n2) | 151.5 t/s | 171.3 t/s | 4,609 / 4,666 t/s | — | 40/50 | 20.4 GB VRAM |
| **UD-IQ3_XXS** | **Basalt-Ampere (DFlash 2)** | **220.0 t/s (+45%)** | **369.1 t/s (2.15×)** | **5,726 / 6,112 t/s (+31%)** | **291.9 t/s** | **42/50** | **21.9 GB VRAM (100% VRAM)** |
| **UD-Q3_K_XL** | `llama.cpp` (MTP n2) | 153.8 t/s | 189.0 t/s | 4,709 / 3,838 t/s | — | 39/50 | 22.4 GB VRAM |
| **UD-Q3_K_XL** | **Basalt-Ampere (DFlash 2)** | **162.3 t/s (+6%)** | **253.8 t/s (+34%)** | **5,547 / 6,042 t/s (+57%)** | **235.5 t/s** | **42/50** | **23.6 GB VRAM + 0.9 GB RAM** |

</details>

---

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md) · [basaltllm.com](https://basaltllm.com) · [Discord](https://discord.gg/HMakYWw9G6)
- **Run & Configure:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md), [GPUs](docs/configuration/gpus.md), [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md), [documents](docs/configuration/documents.md), [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Build & Develop:** [building](docs/building.md), [multi-GPU architecture](docs/architecture/multi-gpu.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md), [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Basalt-Ampere-NUMA:** [Matteo Scalabrini](https://github.com/matteoscalabrini) — `sm_86` FP16-accum `moe_mxfp8`, 1-PRMT E4M3/FP4 unpack, 2-part FP32-exact DeepSeek sparse indexer & auto `topk12`, 4-way MXFP8 `TpAttn`, 5-GPU multi-peer prefill fanout & 4-peer `PeerSplit`/`PeerDirect` striping, Mistral-5-Flash-422B + batched MTP & SDSA/GDP optimizations, VRAM slot reclamation, and 8-node `MPOL_BIND` NUMA mode-10 AVX2 pool.
- **Basalt-Ampere (`sm_86`):** [dunkman](https://github.com/dunkman) and contributors.
- **Basalt-Ada (`sm_89`):** [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Upstream Basalt:** [Jesús Gulfo (`jesdga95`)](https://github.com/jesdga95/basalt) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **Third-party code & models:** [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), and [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0); see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## License

MIT, see [LICENSE](LICENSE).
