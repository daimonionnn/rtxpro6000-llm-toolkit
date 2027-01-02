# DeepSeek-V4.1-Flash-1017 on one RTX PRO 6000

DeepSeek-V4.1-Flash is a 552B-parameter MoE (384 routed experts, 8B active for input
and 16B for output) with a separate Engram n-gram table of about 190B parameters.
The 1017 checkpoint is the October update and scores clearly higher than the
original release on DeepSeek's coding and agent benchmarks. Neither the weights nor
the Engram fit in 96 GB of VRAM: the profiles here keep the shared weights and the
experts of the last layers on the GPU, the experts of the first layers in RAM, and
read the Engram from the SSD.

**The project default is `deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k`**
(`scripts/start.sh`, also the boot service; since 2026-12-29, again since 2027-01-01). It runs the December
checkpoint, DeepSeek-V4.1-Flash-1214, on [Basalt](#basalt-ud-iq2_xxs) 0.12.0 (since 2027-01-01) with a
[UD-Q2_K_XL pack](#ud-q2_k_xl-1214-pack-2026-12-29) converted here from Unsloth's GGUF: 136 prose / 146 code /
98 Slovak tok/s, ~6,100 tok/s prefill at 30K ([0.12.0](#basalt-0120-against-0110-2027-01-01)), every expert in VRAM or RAM (107.5 GiB of them in RAM), images,
256K. Its quality is level with the 1017 pack within the noise.

From 2026-12-30 to 2027-01-01 the official [UD-IQ1_M pack](#ud-iq1_m-1214-pack-2026-12-29)
(`deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k`) was the default on trial. It is about half again as
fast on decode (199 / 212 / 122 tok/s) but five points lower in Slovak. The owner switched back because its Slovak is weaker and, in daily use with the Hermes agent, it did not feel noticeably faster. From 2026-12-11 to 2026-12-28 the default was the 1017
[UD-Q2_K_XL pack](#ud-q2_k_xl-pack-2026-12-10) (`deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k`,
the same speed). Before that, from 2026-11-29 to 2026-12-10, it was the official UD-IQ2_XXS pack,
which is 24 % faster on English prose.

```bash
scripts/start.sh                       # the default, on 0.0.0.0 (LAN)
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k.sh   # the same profile directly
```

| Profile | Engine | Experts | Decode | Slovak blind score |
|---|---|---|---:|---:|
| **`deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k`** (the project default; + `-vision-128k`, `-128k`, `-256k`) | Basalt 0.12.0 (measured on 0.11.0) | 1214 checkpoint, Unsloth UD-Q2_K_XL (pack converted here) | **136–146 tok/s** with DSpark (Slovak ~98) ([1214](#ud-q2_k_xl-1214-pack-2026-12-29)) | 71.3⁹ |
| `deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k` (the default on trial 2026-12-30..2027-01-01; + `-vision-128k`, `-128k`, `-256k`) | Basalt 0.11.0 | 1214 checkpoint, Unsloth UD-IQ1_M (official Basalt pack) | **199–212 tok/s** with DSpark (Slovak ~122) ([UD-IQ1_M](#ud-iq1_m-1214-pack-2026-12-29)) | 67.2¹¹ |
| `deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k` (the default 2026-12-11..12-28; + `-vision-128k`, `-128k`, `-256k`) | Basalt 0.11.0 | Unsloth UD-Q2_K_XL (pack converted here) | **137–149 tok/s** with DSpark (Slovak ~99) ([UD-Q2_K_XL](#ud-q2_k_xl-pack-2026-12-10)) | 76.8⁸ |
| `deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-256k`¹⁰ (the default until 2026-12-10; + `-vision-128k`, `-128k`, `-256k`) | Basalt 0.11.0 (measured on 0.7.2) | Unsloth UD-IQ2_XXS (official Basalt pack) | **130–172 tok/s** with DSpark (Slovak ~90) | 83.0⁶ |
| `deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-vision-256k`¹⁰ (+ `-vision-128k`, `-128k`, `-256k`) | Basalt 0.11.0 | the same pack with a refusal-direction edit ([uncensored](#uncensored-pack)) | not yet measured (expected as the official pack) | not yet graded |
| `deepseek-v4.1-flash-llamacpp-ud-q3kxl-128k`⁴ | llama.cpp PR #30817 | Unsloth UD-Q3_K_XL | 12.9–13.0 tok/s | **83 / 84.5** |
| `deepseek-v4.1-flash-ik-mxfp4-128k`⁴ | ik_llama.cpp `main` | original MXFP4 | not yet measured¹ | 75 / 79.5 |
| `deepseek-v4.1-flash-xolotl-xq-v2-128k`⁴ | Xolotl (`ds41_generate`) | IndrasMirror XQ v2, PTQ1_0 / Q2_0 / Q3_K | 60–68 tok/s (Slovak ~40) | 78² |
| `deepseek-v4.1-flash-xolotl-xq-v2-vision-128k` | the same + image input | | the same | |
| `deepseek-v4.1-flash-basalt-nvfp4-vision-256k` (+ `-vision-128k`, `-128k`, `-256k`) | Basalt 0.11.0 (measured on 0.7.2) | NVIDIA NVFP4 (official Basalt pack, about the release's own precision) | 60–73 tok/s with DSpark ([NVFP4](#nvfp4-pack-2026-12-10)) | 76.7⁷ |
| `deepseek-v4.1-flash-strata-ud-q8kxl-128k`⁴ | Strata `strata-dsv41` 0.2.10 | Unsloth UD-Q8_K_XL (original MXFP4) | ~29 tok/s with DSpark (Slovak, English, code)³ | 86.5⁵ |
| `deepseek-v4.1-flash-strata-ud-q8kxl-256k`, `-512k` | the same, 256K / 512K context | | ~19–22 tok/s at ~200K context | |
| `deepseek-v4.1-flash-strata-ud-q8kxl-vision-128k`, `-vision-256k`, `-vision-512k` | the same + image input (engine's own tower) | | the same | |
| `deepseek-v4.1-flash-strata-ist-iq2xs-128k`⁴ (+ `-256k`, `-vision`, `-vision-256k`) | Strata `strata-dsv41` 0.2.7 | ISTA-DASLab IQ2_XS, 2.25 bpw (official) | 40–59 tok/s with DSpark | 84⁵ |

¹ Its first speed runs were in the desktop's power-saver mode and were discarded;
expect it to be slower than UD-Q3_K_XL in proportion to its larger experts.

² A separate sheet with one grader (UD-Q3_K_XL 87, MXFP4 79.5 on it); see
[Xolotl XQ v2](#xolotl-xq-v2).

³ Warm, with the engine's learned hot-expert profile; the first requests of the very
first start ran at ~10 tok/s. See [Strata UD-Q8_K_XL](#strata-ud-q8_k_xl).

⁵ One grader on two sheets with the same rubric (2026-10-27/28): UD-Q3_K_XL 86, MXFP4 81,
Xolotl exact 77 on the first; see [ISTA-DASLab IQ2_XS](#ista-daslab-iq2_xs-225-bpw). A later
sheet with two graders and sampled answers as well (2026-11-03) keeps the order with a wider
gap: UD-Q8_K_XL 78.5, IQ2_XS 69.3, Xolotl 70.5 on a different scale; see
[Slovak, two graders](#slovak-two-graders-2026-11-03).

⁴ Checkpoint not on disk: the ik MXFP4 GGUF was removed earlier, the UD-Q3_K_XL
shards were deleted on 2026-10-27 to make room (the Strata UD-Q8_K_XL profile takes the
place of both), and the Xolotl XQ v2 set (`models/V41-XQ-1017`) on 2026-11-28 to make room
for the Basalt pack. On 2026-12-04 the original checkpoint's Engram shards (Xolotl's Engram) and
ISTA-DASLab's IQ2_XS set went, and on 2026-12-10 Unsloth's UD-Q8_K_XL (the Strata UD-Q8_K_XL
profiles) to make room for the NVFP4 Basalt pack. The launchers and the results below are kept;
download the checkpoint again ([Checkpoints](#checkpoints), [Xolotl XQ v2](#xolotl-xq-v2)) to
run these profiles.

⁶ Two graders, three sets, on the 2026-11-29 sheet, where UD-Q8_K_XL scores 80.2 and IQ2_XS 73.3; see
[Slovak on Basalt](#slovak-on-basalt). Its lead over UD-Q8_K_XL is one prompt.

⁷ Two graders, three sets, on the 2026-12-10 sheet, where UD-IQ2_XXS on 0.7.2 scores 73.5 (not
comparable with the 2026-11-29 sheet); see [NVFP4 quality](#nvfp4-quality-2026-12-10).

⁸ Two graders, three sets, on the nine-set 2026-12-10 sheet, where UD-IQ2_XXS scores 74.2 and NVFP4
75.8; see [UD-Q2_K_XL pack](#ud-q2_k_xl-pack-2026-12-10).

⁹ Two graders, three sets, on the 2026-12-29 sheet, where the 1017 UD-Q2_K_XL pack scores 74.2; see
[UD-Q2_K_XL 1214 pack](#ud-q2_k_xl-1214-pack-2026-12-29).

¹⁰ Pack not on disk: the official 1017 UD-IQ2_XXS pack and klee100's uncensored copy were deleted on
2026-12-29 to make room for the 1214 packs. The launchers and results are kept; download the packs
again ([Setup](#setup-2)) to run these profiles.

¹¹ Two graders, three sets, on the 2026-12-30 sheet, where the 1214 UD-Q2_K_XL pack scores 72.2; see
[UD-IQ1_M 1214 pack](#ud-iq1_m-1214-pack-2026-12-29).

The llama.cpp profiles are much slower than the Qwen3.8 Strata profiles (~140 tok/s)
and write the best Slovak measured on this machine; see [results](#results). The Xolotl
profile is about five times faster than UD-Q3_K_XL with clearly weaker Slovak.

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-llamacpp-ud-q3kxl-128k.sh
scripts/status.sh
scripts/stop.sh
```

The launcher runs the server in the background and returns once it answers and its
RAM experts are locked (about 4–6 minutes). `HOST`, `PORT`, `CTX`, `NCMOE`, `CPUSET`
and `LOCK_EXPERTS` override the defaults ([serve.sh](native/serve.sh)).

## Hardware budget

| | UD-Q3_K_XL | MXFP4 |
|---|---:|---:|
| Routed experts, all 40 layers | 271.6 GB | 288.8 GB |
| Other weights | 10.7 GB | 10.3 GB |
| Engram table (SSD, read on demand) | 202.8 GB (MXFP8) | 208.9 GB (Q8_0) |
| Expert layers in RAM (`--n-cpu-moe`) | 29 | 30 |
| Experts locked in RAM | 195.4 GB | 216.6 GB |
| VRAM in use | 89.7 GiB | 89.2 GiB |

The machine has 244 GiB of RAM. Stop the Qwen server first; nothing else large may
run beside these profiles.

### Why the experts are locked

Both engines map the GGUF with mmap, so the RAM experts live in the page cache, not
in the process's "used" memory (tools show the RAM as free). The Engram is read from
the same files at random positions, a few rows per token, and over a few hundred
tokens touches tens of GB. The kernel's LRU cannot tell the two apart: it evicted
expert pages to cache Engram rows, and the server re-read them from the SSD at
250–700 MB/s. [mlock_experts.py](native/mlock_experts.py) maps exactly the byte
ranges of the RAM experts and `mlock`s them; page-cache pages are shared between
mappings of a file, so the server's reads hit locked pages and only the Engram stays
evictable. Disk reads during decode fell to 0–35 MB/s. It needs an unlimited
`ulimit -l` (set here by `/etc/security/limits.d/30-rocm-memlock.conf`) and runs as
the user. Locking pushes other programs to swap the first time.

### Why the server is pinned to the P-cores

Unpinned, the 8 decode threads ran mostly on E-cores (4.7 GHz) while the P-cores
idled. `taskset -c 0-7` keeps them on the P-cores.

### Where the time goes

Each generated token reads 10 experts per layer. With 29–30 expert layers in RAM that
is about 5.1 GB (UD-Q3_K_XL) to 5.6 GB (MXFP4) from dual-channel DDR5-6400 per token,
so decode is bounded at roughly 13–15 tok/s by memory bandwidth alone; the profiles reach 60–70 % of that.
MXFP4 reads about 10 % more per token than UD-Q3_K_XL. Prefill streams
the RAM experts over PCIe to the GPU once per 2,048-token batch.

## Setup

### Engines

Build both against CUDA 13.3 **with `CUDAToolkit_ROOT` set**. Without it CMake links
the system `libcudart.so.12` while nvcc 13.3 compiles the kernels; `cudaDeviceProp`
then has a different layout, the engines read nonsense device limits
(`smpbo = 4294967297`) and abort in the first kernel that uses them
(llama.cpp: `SOFT_MAX failed: invalid argument`; ik_llama.cpp:
`mmq_x_best=0 ... fatal error`). `ldd .../llama-server | grep cudart` must show
`libcudart.so.13`.

```bash
# llama.cpp with the DeepSeek-V4.1 PR (open as of 2026-10-21)
git clone https://github.com/ggml-org/llama.cpp ~/development/llama.cpp-ds41
git -C ~/development/llama.cpp-ds41 fetch origin pull/30817/head:deepseek41
git -C ~/development/llama.cpp-ds41 checkout deepseek41
cmake -S ~/development/llama.cpp-ds41 -B ~/development/llama.cpp-ds41/build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120a-real -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.3 -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build ~/development/llama.cpp-ds41/build --target llama-server -j 16

# ik_llama.cpp main (deepseek41 is merged; tested at 15e7ecac)
git clone https://github.com/ikawrakow/ik_llama.cpp ~/development/ik_llama-ds41
cmake -S ~/development/ik_llama-ds41 -B ~/development/ik_llama-ds41/build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-13.3 \
  -DCMAKE_BUILD_RPATH=/usr/local/cuda-13.3/lib64 -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF
cmake --build ~/development/ik_llama-ds41/build --target llama-server -j 16
```

### Checkpoints

The two engines need different GGUF metadata for V4.1's Engram: Unsloth's files load
only in llama.cpp (ik_llama.cpp lacks `engram.layer_ids`, `head_count`, `primes`, …),
and ik-format files only in ik_llama.cpp. Verify every file against the Hugging Face
LFS sha256 after downloading; see the [RAM note](#ram-and-corrupted-downloads).

```bash
# 485 GB: 7 expert shards + the MXFP8 Engram shard
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --include "UD-Q3_K_XL/*" \
  --local-dir models/DeepSeek-V4.1-Flash-1017-GGUF
# 508 GB: MXFP4 experts as released, other weights and the Engram in Q8_0
hf download mrfakename/DeepSeek-V4.1-Flash-1017-GGUF --include "Q8_0/*" \
  --local-dir models/DeepSeek-V4.1-Flash-1017-ik-GGUF
```

Give each pattern its own `--include`: `--include a b` takes only `a` as a pattern and
`b` as a file name, and as soon as any file name is given `hf download` ignores
`--include` altogether and fetches just the named files.

## Results

Measured 2026-10-22/23, single stream, thinking off, 131,072-token context,
experts locked, server pinned to P-cores, no other GPU or heavy CPU load.

The desktop's power profile matters: the first runs were in GNOME's power-saver
mode. Switching to `performance` (`powerprofilesctl set performance`; the P-cores
then run at 5.0–5.5 GHz) raised UD-Q3_K_XL decode by 25 % and prefill by 22–36 %.

| UD-Q3_K_XL | Performance | Power saver |
|---|---:|---:|
| Decode, 300 tokens (Slovak / English story / Python) | **13.0 / 12.9 / 13.0 tok/s** | 10.1 / 10.4 / 10.3 tok/s |
| Prefill, short prompts (14–38 tokens) | 18–26 tok/s | 6–16 tok/s |
| Prefill, cold, ~3.8K / ~30K tokens | **376 / 443 tok/s (10.1 / 68.5 s)** | 277 / 364 tok/s (13.7 / 83.3 s) |

The MXFP4 profile has not been timed in performance mode yet.

At 13 tok/s UD-Q3_K_XL decode is close to the memory-bandwidth bound estimated
above.

Slovak: the ten prompts of `bench/language_samples.py`, one greedy answer each,
shuffled into one sheet (`logs/language-samples/sk/blind-20261023-051943.md`) with the
best Qwen3.8 configurations, two LLM graders who saw only the sheet:

| Configuration | Grader 7 | Grader 8 | Weighted errors | Mean rank |
|---|---:|---:|---:|---:|
| **DeepSeek V4.1 1017 UD-Q3_K_XL** | **83** | **84.5** | 19 / 18 | 1.5 / 1.5 |
| DeepSeek V4.1 1017 MXFP4 | 75 | 79.5 | 18 / 18 | 1.9 / 1.5 |
| Qwen3.8 Q8_0, ik_llama.cpp | 67 | 70.5 | 38 / 37 | 3.0 / 3.1 |
| Qwen3.8 AWQ g32, vLLM | 67 | 68 | 44 / 46 | 3.5 / 3.7 |
| Qwen3.8 abliterated Q8_0, Strata 0.1.44.1 | 63 | 65 | 41 / 45 | 3.8 / 3.8 |

Both DeepSeek variants made about half the weighted errors of every Qwen3.8
configuration, mostly on idioms, the grammar correction and noun inflection. The
UD-Q3_K_XL lead over MXFP4 comes almost entirely from one prompt (inflection, 9 against
5) and is within the noise of one answer per prompt.

### DSpark

Speculative decoding did not help. Unsloth's 1017 drafter does not load in
ik_llama.cpp (missing `dflash.attention.indexer.head_count`); pokey2025's ik-format
drafter is built for the original V4.1 and accepted only 15–44 % of its drafts,
which made MXFP4 decode slower than without it. Even a matching drafter gains little here:
each drafted token routes to different experts, so verifying five tokens reads more
expert bytes from RAM, not fewer.

## Known issues

- **llama.cpp PR #30817 is not merged.** Its discussion reports corrupted output with
  `--lazy-mode on` (a race in the Engram row upload) and with KV prompt-prefix reuse.
  The UD-Q3_K_XL profile uses lazy mode; check important output and prefer the MXFP4
  profile when exact text matters.
- **The local UD-Q3_K_XL Engram shard (00008) does not match its sha256** after two
  downloads. The seven expert shards match. A few flipped bits in a 203 GB Engram
  table affect at most some n-gram rows; replace the shard if it matters.
- `--fit` does not work for this architecture in the PR: it tries to place every
  expert on the GPU. The profile sets `--n-cpu-moe` explicitly.
- ik_llama.cpp copies the RAM experts into pinned memory by default (247 GiB, killed by
  the OOM killer); the profile sets `GGML_CUDA_NO_PINNED=1`.
- mrfakename's `Q3_K_M` quantizes every tensor, including attention, the
  hyper-connection mixers and the Engram, to Q3_K; it is not used here.

### RAM and corrupted downloads

All five downloads of single files above 180 GB (188, 203 twice and 366 GB twice)
arrived with a changed sha256, as did one 38.6 GB shard, which differed from the
original in a single bit. That pattern points at
memory, not the downloader: the four 64 GB non-ECC modules (two kits rated
DDR5-6400 for two modules each) ran at 6667 MT/s. Two files still failed after the
change to 6400 MT/s. Run memtest86+ and consider a lower speed for four modules;
silent bit flips also reach weights served from the page cache.

## Xolotl XQ v2

[Xolotl](https://github.com/Indras-Mirror/Xolotl) is a Strata fork with its own
DeepSeek-V4.1 engine. Its XQ quant stores the dense weights in Q8_0 (re-quantized to
Q6_K at load) and every routed expert as PTQ1_0, Q2_0 or Q3_K, chosen per expert from a
calibration run: 152.2 GB in all. On this card the engine keeps 9,633 of the 15,360
experts in VRAM and the rest in a 72 GiB pinned RAM arena, so nothing is read from the
model file during decode. Speculative decode uses the MTP sidecar (DSpark).

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-xolotl-xq-v2-128k.sh   # ready in ~1 minute
```

[serve.sh](xolotl/serve.sh) writes the server config to
`logs/deepseek-v4.1-flash-xolotl-xq-v2-config.json`; `CTX`, `ARENA_GIB`, `ROUTE_BIAS`,
`DSPARK` and `CPUSET` override its defaults. The config allows the chat UI's origin
(`cors_origins`, port 5173) and clamps oversized `max_tokens` (`fit_max_tokens`). The profile shares `native/stop.sh` and the
pid file with the llama.cpp profiles.

Setup:

```bash
git clone https://github.com/Indras-Mirror/Xolotl ~/development/xolotl
# build per its README for sm_120 with -DCUDAToolkit_ROOT=/usr/local/cuda-13.3 (see Engines)
cd ~/development/xolotl && uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
# models/V41-XQ-1017: the IndrasMirror repository (tokenizer/, the MTP sidecar, v2/ in 15 parts)
bash models/V41-XQ-1017/v2/reassemble.sh models/V41-XQ-1017/v2   # joins and sha256-checks
# Engram: shards 47 and 48 + index of the original checkpoint, sha256-verified
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 model-00047-of-00048.safetensors \
  model-00048-of-00048.safetensors model.safetensors.index.json config.json \
  --local-dir models/DeepSeek-V4.1-Flash-1017-orig
```

The engine follows the checkpoint's `model.safetensors.index.json`, so `--engram` points
at the original directory; Xolotl's `extract_engram.py` copy (another 203 GB) is only
needed on slow filesystems such as exFAT.

XQ v2 has the refusal direction removed from its dense weights.

| Routing | Prose / code / Slovak decode (512 tokens, runs 2–3) | Slovak, one grader |
|---|---:|---:|
| **exact** (`ROUTE_BIAS="0 0"`, default) | **60–62 / 60–68 / 40–42 tok/s** | **78** |
| Xolotl's fast routing (`ROUTE_BIAS="0.5 0.3"`) | 83–86 / 94–97 / 56–61 tok/s | 72.5 |

The fast routing favours experts already in VRAM; on Slovak it cost case endings and
looped on the grammar correction, so exact routing is the default here. Its errors even
with exact routing ("hlavné mesta", "na brehu Orava", Czech "úsměv", missed
"jablka" -> "jablká") put it below both llama.cpp profiles on the same sheet
(`logs/language-samples/sk/blind-20261023-155939*.md`: UD-Q3_K_XL 87, MXFP4 79.5; the
exact-routing re-run in `blind-20261023-160420.md` was not fully blind, as the greedy
UD-Q3_K_XL answers were identical).

### Image input

`deepseek-v4.1-flash-xolotl-xq-v2-vision-128k` is the same server with pictures: Xolotl's
`tools/v41/vision/ds41_vision.py` encodes them with DeepSeek's vision tower, which the
MTP sidecar carries in Q8_0, and DeepSeek's reference `vision.py` / `image_processor.py`
from the original checkpoint's `inference/` folder.

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-xolotl-xq-v2-vision-128k.sh
VISION_GPU=1 scripts/start-deepseek-v4.1-flash-xolotl-xq-v2-vision-128k.sh   # encoder on the GPU
```

It needs torch in Xolotl's venv and a fix in Xolotl itself: since its Windows commit
`38ab2166`, `ds41_vision.py` defines `_pread` twice and the encoder stops at start
(`TypeError: _pread() missing 1 required positional argument`).
[ds41-vision-pread.patch](xolotl/ds41-vision-pread.patch) renames the first one.

```bash
uv pip install --python ~/development/xolotl/.venv/bin/python "torch==2.13.0" \
  --index-url https://download.pytorch.org/whl/cu130
git -C ~/development/xolotl apply "$PWD/deepseek-v4.1-flash/xolotl/ds41-vision-pread.patch"
```

Measured 2026-10-27 with the two image fixtures of the Qwen3.8 vision profiles
(`bench/vision_smoke.py`, 1,536×1,024 PNGs with a code and three colored shapes;
1,013 prompt tokens): every answer named the code, colors, shapes and order correctly.

| Encoder | New picture | Same picture again | Experts in VRAM | Decode, Slovak / English / Python¹ |
|---|---:|---:|---:|---:|
| CPU (default, 8 P-cores, f32) | 27–29 s | 10 s | 9,635 | 37.0 / 44.7 / 60.1 tok/s |
| GPU (`VISION_GPU=1`) | 11–12 s | 10 s | 9,264 | 37.1 / 43.7 / 54.2 tok/s |

¹ 300-token answers, thinking off, mean of rounds 2–3 (the same prompts as the Strata
profile; not comparable with the 512-token table above).

The server caches encoded pictures by hash, so a repeated picture skips the encoder; the
1,013-token prompt itself takes ~9 s. The CPU encoder adds ~18 s per new picture and
leaves decode as it is; the GPU encoder takes ~1–2 s but costs 371 VRAM experts. The CPU
encoder is the default.

### Prefill and agent use

From an agent session on 2026-10-23 (68 tools, thinking on, 3K–65K-token prompts;
engine log `serve: prompt ...` lines):

| Prompt | Time | Speed |
|---|---:|---:|
| 12,992 tokens, cold | 35.7 s | 364 tok/s |
| 28,243 tokens, cold | 42.3 s | 668 tok/s |
| 47,828 tokens, cold | 61.0 s | **784 tok/s** |
| next agent turn, 0.3–5K new tokens on a cached 15K–65K prefix | **7–16 s** | |
| decode during the session, 50–65K context | | 36–52 tok/s |

A long cold prompt reads about 75 % faster than UD-Q3_K_XL (443 tok/s at ~30K). Each
agent turn costs at least 7–11 s even for a few hundred new tokens, because each batch
sweeps the experts of every layer; that time adds to every tool call.

Agents tend to send `max_tokens` 65536 on every request. Once the prompt passed ~65K
tokens, prompt + `max_tokens` exceeded the 131,072-token context and the server answered
400 ("requests are never truncated") until the agent compacted its history. The config
now sets `"fit_max_tokens": true`, which shortens `max_tokens` to the room left instead.

## Strata UD-Q8_K_XL

> **Frozen upstream.** Strata took DeepSeek out on 2026-11-11 ("DeepSeek out", 7 commits: the
> engine's sources, tests and app support removed, the last packages kept frozen as engine
> 0.1.59 from Strata 0.2.13). DeepSeek work continues in Basalt, a Strata fork; Strata 0.2.29
> (2026-12-08) still points at the frozen engine. Basalt 0.6.0 already decoded about twice as fast
> and read prompts 1.9–2.7× as fast as this engine on 2-bit experts, and 0.7.2 adds to that, so
> the Strata DeepSeek profiles are kept as history; their checkpoints are no longer on disk (⁴).

[Strata](https://github.com/Niko1221/Strata) 0.2.10 ships its own DeepSeek-V4.1 engine,
`strata-dsv41` (ported from Project Maya's `maya-ds4`), behind the same API server as
the Qwen3.8 Strata profiles. It runs Unsloth's UD-Q8_K_XL as released: the experts in
their original MXFP4, the dense weights in BF16 and the Engram on the SSD, 508.4 GB in
nine shards. On this card it keeps 4,323 of the 15,360 experts in VRAM (82.1 GB, plus
15.5 GB of dense weights) and computes the other 11,037 (207.8 GB) on the CPU.

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-128k.sh   # ready in ~2 minutes
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-256k.sh   # same, 256K context
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-512k.sh   # same, 512K context
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-vision-128k.sh   # 128K with image input
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-vision-256k.sh   # 256K with image input
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-vision-512k.sh   # 512K with image input
```

Strata's web app at `http://HOST:PORT/` has a Monitor tab (GPU load, power, VRAM, CPU and RAM,
prefill and decode speed per request). `API_MONITOR=1` before the start command also turns
on Strata's API request monitor at `/api-monitor`: the request bodies (sampling, thinking
switch), reasoning and answer of the last 100 requests, kept in memory until the restart.
It is off by default; with `HOST=0.0.0.0` anyone on the network can read the history.

The three profiles differ only in `--max-context`. The engine's compressed KV cache is
small: 0.12 / 0.24 / 0.49 GB of VRAM at 128K / 256K / 512K, which costs 50 to 65 VRAM
experts (of ~4,300) at 512K.

[serve.sh](strata/serve.sh) writes the server config to
`logs/deepseek-v4.1-flash-strata-ud-q8kxl-config.json`; `CTX`, `MMAP_EXPERTS`, `DSPARK`,
`CPU_THREADS` and `CPUSET` override its defaults. Like the Xolotl profile it allows the
chat UI's origin, clamps oversized `max_tokens` and shares `native/stop.sh` and the pid
file with the other DeepSeek profiles.

The figures below up to [Image input](#image-input-strata-027) were measured on 0.2.6;
see [Strata 0.2.7](#strata-027) and [Strata 0.2.10](#strata-0210) for the upgrades. The launcher
passes `--experts 6`: Strata
drops to five routed experts a word on cards of 16 GiB or less, never here, but the
flag keeps full quality if that rule changes.

### Memory

The engine fills a RAM store with the CPU experts it reads, sized to the free RAM:
224 GB of the 244 GiB here, leaving about 20–35 GB for everything else. Close other
large programs before starting it.

The profile passes `--mmap-experts on`. With the engine's default (`auto`) it copies all
208 GB of CPU experts into its own memory at load. That load evicted the whole page
cache at once, and Ubuntu's `systemd-oomd` killed the terminal or the VS Code window
that started it (memory pressure above 50 % for 20 s in the user session; three times
on 2026-10-27). Two changes prevent that:

- every DeepSeek launcher runs its server in its own systemd scope
  (`systemd-run --user --scope`), so a kill can no longer take the terminal with it;
- on this machine the pressure kill is off for the user session
  (`/etc/systemd/system/user@1000.service.d/90-no-oomd-pressure.conf` with
  `[Service] ManagedOOMMemoryPressure=auto`; the kernel's OOM killer still applies).

### Hot experts

The engine records which experts are routed most and saves the profile into the pack
(`packs/dsv41-ud-q8kxl/expert-profile.bin`). The first start began with an empty profile:
decode was ~10 tok/s with 53 % of the expert work on the CPU, rising to 20–27 tok/s within
eight requests. Later starts read the hottest 162–189 GB into the RAM store in ~25–30 s and
are fast from the first request.

Measured 2026-10-27, DDR5-6400 CL42, `performance` power profile, thinking off. Each
setting got the same sequence: a fresh start with the learned profile, three rounds of
300-token answers, then `bench/prefill.py 4096 32768` (cold prompts):

| CPU threads | Slovak story | English story | Python | Prefill 3.8K | Prefill 30K |
|---|---:|---:|---:|---:|---:|
| 22 (the engine's choice, CPUs 0–21) | 26.3–29.4 tok/s | 24.6–26.6 tok/s | 17.8–21.5 tok/s | 335 tok/s (11.3 s) | 1,050 tok/s (28.9 s) |
| 8 (`CPU_THREADS=8`, CPUs 0–7; the default since 2026-10-28) | 26.9–30.5 tok/s | 25.9–26.5 tok/s | 18.8–20.4 tok/s | 337 tok/s (11.3 s) | 1,050 tok/s (28.8 s) |

Fewer P-cores (`CPUSET` and `CPU_THREADS` together), same sequence, with the CPU package
power from RAPL averaged over the decode rounds and over the prefill runs:

| P-cores / threads | Slovak | English | Python | Prefill 3.8K / 30K | CPU power, decode / prefill |
|---|---:|---:|---:|---:|---:|
| `CPUSET=0-7`, 22 threads | 28.1 tok/s | 26.3 tok/s | 19.6 tok/s | 337 / 1,039 tok/s | 186 W / 47 W |
| 4 / 4 (`CPUSET=0-3 CPU_THREADS=4`) | 26.4 (−6 %) | 24.0 (−9 %) | 17.3 (−12 %) | 338 / 1,114 tok/s | 66 W / 40 W |
| 2 / 2 (`CPUSET=0-1 CPU_THREADS=2`) | 21.6 (−23 %) | 19.3 (−27 %) | 12.9 (−34 %) | 332 / 1,020 tok/s | 45 W / 34 W |

(Averages of three rounds.) `CPUSET` does not hold the CPU lane: the engine pins each lane
thread to one CPU, 0, 1, 2, ... in the order of the system topology, whatever the process
affinity, so its own choice of 22 threads ran on CPUs 0–21, 14 of them E-cores, at 186 W.
8 and 22 threads decode alike, so the launcher passes `--cpu-threads 8` since 2026-10-28,
which keeps the lane on the P-cores 0–7 (the E-cores then stay at 0–5 % load).

Measured 2026-10-28, one fresh start per setting, the same sequence, RAPL package power
over the decode rounds and over the prefill runs (idle 19–20 W in all four):

| Profile, lane threads | Slovak | English | Python | CPU power, decode | Prefill 3.8K / 30K | CPU power, prefill |
|---|---:|---:|---:|---:|---:|---:|
| UD-Q8_K_XL, 22 (CPUs 0–21) | 21.5 tok/s | 21.9 tok/s | 27.8 tok/s | 187 W | 328 / 880 tok/s | 52 W |
| UD-Q8_K_XL, 8 (CPUs 0–7, default) | 22.9 | 22.8 | 27.7 | **127 W** | 327 / 973 tok/s | 47 W |
| IQ2_XS 2.25 bpw, 22 | 45.3 | 45.2 | 53.2 | 188 W | 522 / 2,196 tok/s | 47 W |
| IQ2_XS 2.25 bpw, 8 (default) | 41.8 (−8 %) | 44.2 (−2 %) | 45.2 (−15 %) | **122 W** | 702 / 2,698 tok/s | 42 W |

(Means of three rounds; the first round after a start is the slowest.) Eight lane threads
cut the CPU's decode power by 60–66 W, a third. UD-Q8_K_XL decodes the same; the IQ2_XS
set, whose CPU lane is a third the size, loses 2–15 %, most on code. The eight lane
threads spin while a request runs, so the P-cores stay at 100 % either way. Prefill runs
on the GPU and does not depend on the CPU cores. Four P-cores cost 6–12 % of decode for
about a third of the CPU power; two cost 23–34 %. Short prompts (29–37 tokens) took
0.5–0.9 s on eight cores, 0.6–1.0 s on four and 1.0–1.8 s on two. What ran
before matters more than the threads: a 30K prompt right after a start read at
1,170–1,590 tok/s (it was 1,050 after the decode rounds), and decode right after the
prefill runs fell to 15–23 tok/s, as each workload shifts which experts stay in VRAM.
Treat single runs as ±20 %.

On Strata 0.2.10, UD-Q8_K_XL at 128K, re-measured with six P-cores added (2026-11-05,
`balanced` power profile, GPU limit 500 W, `CPUSET` and `CPU_THREADS` together, one
fresh start each, the same sequence; decode is the mean of rounds 2 and 3, power over all
three rounds; idle 12.7–12.8 W in all three):

| P-cores / threads | Decode, rounds 2–3 | CPU power, decode | Energy per token | Prefill 3.8K / 30K | CPU power, prefill |
|---|---:|---:|---:|---:|---:|
| 8 / 8 (`CPUSET=0-7`, default) | **28.0 tok/s** | 123 W | 4.4 J | 514 / 1,317 tok/s | 41 W |
| 6 / 6 (`CPUSET=0-5 CPU_THREADS=6`) | 25.0 (−11 %) | 97 W | 3.9 J | 524 / 1,313 tok/s | 39 W |
| 4 / 4 (`CPUSET=0-3 CPU_THREADS=4`) | 25.3 (−10 %) | **74 W** | **2.9 J** | 524 / 1,326 tok/s | 37 W |

Six cores decode no faster than four (the difference is within the run-to-run spread)
and draw 23 W more: the CPU experts are bound by RAM bandwidth, which four cores nearly
saturate and eight fill. Four P-cores remain the low-power setting, a third less energy
per token for about 10 % of decode speed; the default stays at eight. The first round
after each start ran at 16–18 tok/s.

With `--dspark auto` the engine does not load the DSpark drafter: it expects the verify
rounds to read too many expert bytes when most experts are on the CPU. Forced on
(same sequence, `CPUSET=0-7`, 22 lane threads) it pays off anyway, so the profile passes
`--dspark on` (`DSPARK=auto` restores the engine's choice):

| | Slovak | English | Python | Prefill 3.8K / 30K |
|---|---:|---:|---:|---:|
| `DSPARK=auto` (off) | 28.1 tok/s | 26.3 tok/s | 19.6 tok/s | 337 / 1,039 tok/s |
| `DSPARK=on` (default) | 28.9 (+3 %) | 28.7 (+9 %) | 28.9 (+47 %) | 333 / 1,043 tok/s |

The drafter takes ~0.8 GB more for dense weights and leaves 4,279 experts in VRAM
instead of 4,323. It keeps 75–95 % of the drafts per position on code and stories, so
code gains most. Slovak quality is not graded yet.

Long prompts on the 512K profile (cold, `bench/prefill.py` 121K and 454K, then a
300-token English summary of ~197K tokens of source code, cold and from the engine's
conversation cache). The two settings ran back to back in the same order:

| | Prefill 121K | Prefill 197K | Prefill 454K | Decode at 197K, cold / cached |
|---|---:|---:|---:|---:|
| `DSPARK=on` (default) | 1,336 tok/s (91 s) | 1,080 tok/s (182 s) | 1,410 tok/s (322 s) | 19.0 / 21.8 tok/s |
| `DSPARK=auto` (off) | 1,354 tok/s (89 s) | 1,107 tok/s (178 s) | 1,428 tok/s (318 s) | 17.7 / 17.5 tok/s |

The drafter leaves prefill alone and adds 7–25 % to decode at long context. A first run
right after the profiles were created read 454K tokens at 2,154 tok/s and 197K at
1,426 tok/s; two later runs of either setting did not repeat it, and the cause is not
known. The conversation cache brings a repeated 454K prompt back in 0.25 s. Decode at
~200K context is 25–35 % below short prompts.

### Image input (Strata 0.2.7)

`strata-dsv41` has its own vision tower: DeepSeek's BF16 weights (0.97 GB) stay in pinned
RAM and stream to the GPU a block at a time, so the VRAM cost is small. Since 0.2.7 the
server decodes a picture, scales it to sides that are multiples of 42 (at most 1,024 image
tokens) and hands the engine raw RGB. The pack carries the tower; `--vision on` (the
`-vision` profile) turns it on, the text profiles pass `--vision off`. There is no CPU
encoder.

Measured 2026-10-27 with the two image fixtures (`bench/vision_smoke.py`, 975 prompt
tokens, 76 answer tokens): every answer named the code, colors, shapes and order
correctly, in 12.8–14.1 s per request. The tower leaves 4,216 experts in VRAM against
4,237 for `--vision off`, and decode is the same as in the text profile (below). The
256K and 512K vision profiles keep 4,208 and 4,192 experts in VRAM and read fixture B
correctly in 15.3 and 16.1 s.

### Strata 0.2.7

0.2.7 (DeepSeek engine 0.1.52) reads prompts with a different chunk rule and no longer
pre-fills the RAM store after a prompt. Two fresh starts each, the same sequence as above
(three rounds of 300-token answers, then `bench/prefill.py`), DSpark on:

| | Slovak, rounds 1 / 2 / 3 | English | Python | Prefill 3.8K / 30K |
|---|---:|---:|---:|---:|
| 0.2.6 | 27.7 / 29.4 / 29.8 | 25.3 / 31.2 / 29.5 | 26.3 / 32.0 / 28.5 | 333 / 1,043 tok/s |
| 0.2.7 | 19.8–20.7 / 26.5–26.9 / 29.5–31.3 | 20.8–22.7 / 25.4–25.8 / 28.2–28.8 | 27.0–27.9 / 27.0–30.2 / 28.3–33.8 | 331 / 984–987 tok/s |
| 0.2.7, `DS4_DEFAULTS=026` | 20.4 / 27.8 / 29.8 | 21.8 / 26.3 / 28.7 | 25.4 / 28.2 / 30.5 | 326 / 1,011 tok/s |
| 0.2.7, vision on | 20.6 / 26.9 / 29.2 | 20.9 / 25.5 / 26.2 | 26.7 / 31.9 / 31.9 | 330 / 965 tok/s |

Warm, 0.2.7 matches 0.2.6. Its first answers after a start are about 25 % slower, and
30K prompts about 6 %. `DS4_DEFAULTS=026` (every DeepSeek default back to 0.2.6) did not
change the first round, so the cause is not one of those defaults; the profiles keep
0.2.7's defaults.

### Strata 0.2.10

0.2.10 (DeepSeek engine 0.1.56, 2026-11-03) keeps the vision tower in pinned RAM between
pictures and gives its VRAM to the experts: 4,338 experts on the card at 128K and 4,331 at
256K with vision on, against 4,216 on 0.2.7. Two fresh starts per context, the same
sequence, `performance` power profile, GPU power limit 500 W:

| | Slovak, rounds 1 / 2 / 3 | English | Python | Prefill 3.8K / 30K |
|---|---:|---:|---:|---:|
| 0.2.7, vision on | 20.6 / 26.9 / 29.2 | 20.9 / 25.5 / 26.2 | 26.7 / 31.9 / 31.9 | 330 / 965 tok/s |
| 0.2.10, vision on, 128K | 17.0–17.6 / 23.3–23.9 / 27.0–30.2 | 16.8–18.5 / 27.0 / 27.3–27.5 | 21.1–21.5 / 26.7–28.8 / 22.6–29.2 | 516–518 / **1,311–1,315** tok/s |
| 0.2.10, vision on, 256K | 17.5 / 24.2–24.7 / 28.7 | 18.9–19.2 / 24.5–25.6 / 27.4–28.0 | 22.0–25.3 / 26.9 / 25.9–29.2 | 517 / 1,308–1,310 tok/s |

Prompts read 56 % faster at 3.8K and 36 % faster at 30K. Decode after a start is slower:
the first round by 5–20 %, the second by up to 16 % (English is level there); by the third
the two versions are within the spread of single answers (22.6–30.2 tok/s). For long-prompt work 0.2.10 is the
better trade, for many short answers right after a start it is not. The 256K window
costs nothing measurable against 128K (seven experts fewer on the card), so the
profiles' context is a free choice. The 0.2.7 commit is tagged `toolkit-0.2.7-running`
in `../Strata`; its binaries were deleted. Raw results:
`logs/strata-comparison/strata-0.2.10-run.txt`.

### Setup

`~/development/Strata` is the same checkout as the Qwen3.8 Strata profiles (tag `v0.2.10`).
The vision tower comes from shard 1 of DeepSeek's own checkpoint (0.97 GB, only the tower);
`vision_pack.py` turns it into `vision.bin`, reads the three image-marker rows (30 KB) from
shard 2 with an HTTP range request, and `pack_gguf.py` takes `../vision` by itself.

```bash
cmake -S ~/development/Strata -B ~/development/Strata/build-dsv41 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-13.3
cmake --build ~/development/Strata/build-dsv41 -j 16
# 508 GB, nine shards; sha256-verify them (see the RAM note)
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --include "UD-Q8_K_XL/*" \
  --local-dir models/DeepSeek-V4.1-Flash-1017-GGUF
# the vision tower: shard 1 + config.json of the original checkpoint, sha256-checked by vision_pack.py
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 model-00001-of-00048.safetensors config.json \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
  --local-dir models/DeepSeek-V4.1-Flash-1017-GGUF/vision
cd ~/development/Strata && .venv/bin/python tools/dsv41/vision_pack.py \
  --dir ~/development/rtxpro6000-llm-toolkit/models/DeepSeek-V4.1-Flash-1017-GGUF/vision
.venv/bin/python tools/dsv41/pack_gguf.py \
  --model ~/development/rtxpro6000-llm-toolkit/models/DeepSeek-V4.1-Flash-1017-GGUF/UD-Q8_K_XL \
  --out packs/dsv41-ud-q8kxl
```

Re-packing loses the learned `expert-profile.bin`; copy it from the old pack to start fast.

The pack (8.5 MB) records the shard folder; `serve.sh` refuses a pack made from another one.

## ISTA-DASLab IQ2_XS (2.25 bpw)

The official 2.25 bpw set of [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
on the same Strata engine: routed experts in IQ2_XXS / IQ2_XS / IQ2_S (149 GB, 2.19 bpw),
an IQ4_NL Engram table (111 GB) instead of Unsloth's MXFP8 one (203 GB), and the same DSpark
drafter and vision tower. ISTA-DASLab measures KL 0.107 and perplexity +7.3 % (code +3.2 %,
agent work +2.2 %) against the original model.

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ist-iq2xs-128k.sh          # ready in ~40 s
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ist-iq2xs-256k.sh
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ist-iq2xs-vision-128k.sh   # image input
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-strata-ist-iq2xs-vision-256k.sh
```

The smaller experts double what fits on the card: 8,833 of 15,744 in VRAM (UD-Q8_K_XL:
4,237), 67 GB on the CPU lane (208 GB), a 149 GB RAM store with 120 GB read in at start
and about 140 GB of RAM in use. Measured 2026-10-28, Strata 0.2.7, DSpark on, one fresh
start, the sequence of [Strata 0.2.7](#strata-027):

| | Slovak, rounds 1 / 2 / 3 | English | Python | Prefill 3.8K / 30K | Slovak blind |
|---|---:|---:|---:|---:|---:|
| UD-Q8_K_XL | 20.7 / 26.5 / 29.5 | 20.8 / 25.4 / 28.2 | 27.0 / 27.0 / 28.3 | 331 / 984 tok/s | **86.5** |
| IQ2_XS, IQ4_NL Engram (the profiles) | 39.7 / 48.8 / 45.8 | 46.6 / 51.0 / 49.6 | 47.3 / 56.2 / 58.6 | 455 / **2,118** tok/s | 84 |
| IQ2_XS, MXFP8 Engram of UD-Q8_K_XL | 40.5 / 46.7 / 46.0 | 45.9 / 46.1 / 46.2 | 41.6 / 52.2 / 62.3 | 590 / 2,111 tok/s | 83 |

About 1.7× faster decode and 2× faster prefill for 2.5 points of Slovak on one grader's
sheet: both IQ2_XS runs kept "tri jablka" and wrote muddled explanations in the grammar
fix (`logs/language-samples/sk/blind-20261028-074425-grades.md`). The MXFP8 Engram, which
`pack_gguf.py --engram` takes from UD-Q8_K_XL's shard 8, changed six of ten Slovak answers
without a direction and no speed, so the profiles use the set's own IQ4_NL table. The vision
profiles read fixture A correctly in 7–9 s and keep 8,781–8,791 experts in VRAM.

Five experts a word (`EXPERTS=5`, Strata's "Faster" mode, the default it picks for four
R9700 cards) against the profiles' six, IQ2_XS with eight lane threads, 2026-10-28:

| | Slovak | English | Python | CPU power, decode | Prefill 3.8K / 30K | Slovak blind |
|---|---:|---:|---:|---:|---:|---:|
| 6 experts (default) | 41.8 tok/s | 44.2 | 45.2 | 122 W | 702 / 2,698 tok/s | 84 |
| 5 experts | 45.2 (+8 %) | 47.6 (+8 %) | 50.1 (+11 %) | 120 W | 544 / 2,286 tok/s | ~80 |

Eight of ten Slovak answers changed: a case error ("o rozvoji meste") and a nonsense
sentence in the inflection task, an invented word ("rozsvecuje"), a gender mismatch in the
email, but also the only IQ2_XS run that fixed "jablká" (graded by the same grader, not
blind, since the six-expert answers were known; `blind-20261028-110234`). Strata reports
no quality loss for five experts on English and code; for Slovak the profiles keep six.
For comparison, Strata's own figures for the same set on four Radeon AI PRO R9700 (128 GB
of VRAM, five experts, its own prompts): code 88.9–95.0 and agent work 73.5–79.7 tok/s,
32K prompts 1,127–1,604 tok/s on the first read (release notes 0.2.7).

Setup (the files are sha256-checked against Strata's pins in `setup.py`):

```bash
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF \
  --revision cb02422c900df489cea5833e8a92171224059b3c \
  --include "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-*" --include "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" \
  --local-dir models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
cd ~/development/Strata
I=~/development/rtxpro6000-llm-toolkit/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
U=~/development/rtxpro6000-llm-toolkit/models/DeepSeek-V4.1-Flash-1017-GGUF
.venv/bin/python tools/dsv41/pack_gguf.py --model $I --shards $I/*IQ2_XS-0000*.gguf \
  --engram $I/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf \
  --engram-meta $U/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf \
  --dspark-gguf $U/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --vision $U/vision \
  --out packs/dsv41-ist225-engram-iq4nl
cp data/dsv41/profile-2.25.bin packs/dsv41-ist225-engram-iq4nl/expert-profile.bin
```

`--engram-meta` only reads the Engram's hash parameters from UD-Q8_K_XL's 5.8 MB first
shard, as Strata's setup does. `serve.sh ist-iq2xs-e8` runs the MXFP8 Engram pack
(`--engram` pointed at UD-Q8_K_XL's shard 8) if it is built.

## Basalt UD-IQ2_XXS

[Basalt](https://github.com/jesdga95/basalt) (MIT) is a Strata fork for Blackwell (sm_120)
with its own DeepSeek-V4.1 engine, DSpark drafting and image input inside the engine. It
reads one self-contained `.basalt` file: the official
[UD-IQ2_XXS pack](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) (285.5 GB)
holds Unsloth's UD-IQ2_XXS experts as published (no requantization), the IQ4_NL Engram table,
the BF16 vision projector, the tokenizer and the Q8_0 DSpark drafter. Basalt's own wikitext
KLD against BF16: 0.241, same top-1 85.15 % (UD-IQ1_M 0.278 / 83.88 %).

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-128k.sh   # ready in ~40 s
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-256k.sh
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-basalt-ud-iq2xxs-128k.sh          # without image input
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-basalt-ud-iq2xxs-256k.sh
```

[serve.sh](basalt/serve.sh) writes `logs/<profile>-config.json` (Basalt's version 2 config)
and runs `bin/basalt serve` in its own process group, on 4 P-cores and the 16 E-cores with 19 CPU
workers (`CPUSET=0-3,8-23`, `POOL_WORKERS=19`: as fast as all cores, ~30 W less; see the
[core table](#speed-against-strata-2026-11-2829)). `CTX`, `KV`, `SPEC`, `POOL_WORKERS`,
`CPUSET` (`all` = no pinning) and `EXTRA_ARGS` override its defaults. Like the Strata profiles it allows the chat
UI's origin, clamps oversized `max_tokens` (`fit-max-tokens`) and shares `native/stop.sh`
and the pid file with the other DeepSeek profiles. Basalt's own web page with a stats view
is at `http://HOST:PORT/`; the engine log goes to `~/.cache/basalt/<hash>/engine.log`.

Basalt's API request monitor (`/api-monitor`, data at `/api/monitor`: the last 100 requests'
input, answer, reasoning and tool calls, in memory) is always on and has no switch; without an
API key, and with `HOST=0.0.0.0`, anyone on the network can read it. It costs no measurable speed
(the figures below were measured with it on). [api-monitor-opt-in.patch](basalt/api-monitor-opt-in.patch)
makes it opt-in (`BASALT_API_MONITOR=1`, 404 otherwise), as Strata's `API_MONITOR`; it is **not
applied yet**: `git -C vendor-basalt-0.11.0 apply ../deepseek-v4.1-flash/basalt/api-monitor-opt-in.patch` (rebuilt for 0.11.0,
where the console and `/api-monitor` share one page, so the patch turns off only the data at `/api/monitor`),
then restart the server. It does not apply to 0.12.0 (`serve/handler.py` changed) and would need rebuilding.

The vision profiles use `--vision dynamic`: the encoder runs inside the engine and holds no
VRAM at rest (a picture borrows expert slots and gives them back), so they cost nothing
against the plain ones. Image input works (see the 256K check under Speed).

### Uncensored pack

[klee100/DeepSeek-V4.1-Flash-1017-Uncensored-Basalt](https://huggingface.co/klee100/DeepSeek-V4.1-Flash-1017-Uncensored-Basalt)
(MIT) is a drop-in copy of the official pack with the refusal direction removed, taken from
[dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8).
Only 54 tensors differ: the attention output projection and the shared expert's down
projection of layers 10–36, requantized to the types the official pack uses there. The routed
experts, routers, Engram, DSpark drafter, vision projector and tokenizer are the official
ones, so expert placement, memory and speed should match the official profile. The safety
alignment is gone: the model complies with requests the official one refuses.

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-vision-256k.sh   # + -vision-128k, -128k, -256k
```

Published figures, not re-measured here (2026-12-08):

| | KLD against BF16 (wikitext) | Same top-1 | Notes |
|---|---:|---:|---|
| Official UD-IQ2_XXS | 0.241 | 85.1 % | |
| Uncensored UD-IQ2_XXS | 0.264 | 84.3 % | tested by its author on Basalt 0.3.2 |

dealignai reports, for its FP8 source, a HarmBench attack success rate of 100 % (base: 43 %,
or 2 % with `effort=max`) and MMLU 82.7 % against 87.0 %, a drop that sits almost entirely in
the ethics subjects (moral scenarios 76.9 -> 37.0; the rest -1.1 points). Speed, Slovak and the
quick quality checks are open items in [TODO](#todo).

### Memory

Every expert fits in RAM, none is read from the SSD: the start log reads `expert homes of 384
per layer: main card 0, second card 0, RAM 384, file 0; main card copies 219`, a VRAM
expert tier of 83.3 GiB (219 of 384 experts per layer, 57 %) and 146 GiB of experts in
page-locked RAM. The Engram is read from the pack by row (`--ple-io direct`). With the
server loaded `free` shows 163 GiB in use (Strata: 233 GiB for UD-Q8_K_XL, 143 GiB for
IQ2_XS). It loads in 35–46 s.

### Basalt 0.12.0 against 0.11.0 (2027-01-01)

Basalt 0.12.0 (2026-12-28; for DeepSeek an INT8 tensor-core prompt kernel for the IQ and Q2_K experts, a CPU prompt
share that follows measured speed, experts from the file read around the page cache, and a fix for an interrupted
prompt read continued for a different prompt) against 0.11.0 with the default 1214 UD-Q2_K_XL pack, same config,
fresh starts, vision 128K, 4 P + 16 E cores, 500 W, `balanced` power profile, two runs each. Built with `-j 16` in
1 min 23 s without a fault.

| Basalt | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | TTFT at 111K | Load |
|---|---:|---:|---:|---:|---:|---:|
| 0.11.0 (`14a54d72`) | 134 / 131 | 145 / 143 | 96 / 93 | 2,641 / 5,831 / 7,711 tok/s | 14.4 s | 35 s |
| **0.12.0** (`09a63c28`) | 130 / 126 | 146 / 141 | 98 / 97 | **2,854 / 6,103 / 8,101 tok/s** | **13.7 s** | 35 s |
| change | about −3 % | 0 % | about +3 % | **+8 / +5 / +5 %** | **−0.7 s** | |

- Prompts read 5–8 % faster; decode is level within the spread of single runs (prose 123–132, code 128–148 tok/s on
  0.11.0 the same evening).
- Qwen3.8-Flash-Next on the same two builds is level: 398 / 523 / 310 tok/s and TTFT 2.6 / 9.2 s at 32K / 128K
  ([Qwen3.8 on Basalt](../qwen3.8-flash-next/docs/profiles/basalt-nvfp4-dq6k.md#speed)).
- 0.12.0 changes no flag or config key the profiles use; the `pool-workers` value is set, so the new worker-count
  choice does not apply. Greedy wording can differ from 0.11.0 (changed kernels). No scored quality rerun.
- The profiles use 0.12.0 since 2027-01-01; the 0.11.0 build stays in `vendor-basalt-0.11.0` (`BASALT_DIR`).
  A 0.11.0 control run that an agent's requests reached mid-run is kept as `...-c-foreign-traffic.txt` and not
  counted. Logs `logs/basalt-comparison/basalt-{0.11.0,0.12.0}-1214-ud-q2kxl-0101-500w-*.txt`,
  `logs/basalt-0.12.0-build.log`.

### Basalt 0.11.0 against 0.7.2 (2026-12-28)

Basalt 0.11.0 (2026-12-23; 0.7.3–0.11.0 bring, for DeepSeek, the exact DSpark verify head again,
faster MXFP8/MXFP4 kernels, the next layer's pinned experts staged during attention and fused
DSpark decode kernels) against 0.7.2 with the default UD-Q2_K_XL pack, same config, fresh start,
vision 128K, 4 P + 16 E cores, 500 W, x16, DDR5-6200, the two versions alternating, two runs each.
Both ran in the `balanced` power profile (the switch to `performance` was refused without
authorization); the 0.7.2 runs match its 2026-12-10 figures in `performance`.

| Basalt | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | TTFT at 111K | Load |
|---|---:|---:|---:|---:|---:|---:|
| 0.7.2 (`c696074a`) | 135.2 | 149.9 | 95.5 | 2,662 / 5,487 / 7,026 tok/s | 15.8 s | 35 s |
| **0.11.0** (`14a54d72`) | 136.9 | 150.2 | 96.5 | 2,651 / **5,782 / 7,668 tok/s** | **14.5 s** | 35 s |
| change | +1 % | 0 % | +1 % | 0 / **+5 / +9 %** | **−8 %** | |

- Decode is unchanged within the spread; long prompts read 5–9 % faster.
- Same placement (152 experts a layer on the card, 232 in RAM, none from the SSD) and power
  (GPU ~455 W in decode against ~442 W).
- GSM8K 295/300 against 296 on 0.7.2 (one question different, McNemar p = 1.0); the image fixture
  reads correctly. 0.11.0 changes no flag the profiles use (`--prompt-cache-every` now defaults
  to 0; serve.sh does not set it).
- The profiles use 0.11.0 since 2026-12-28; the 0.7.2 build was deleted. Logs
  `basalt-{0.7.2,0.11.0}-ud-q2kxl-1228-{a,b}`, `logs/qa-accuracy/ds41-basalt-0.11.0-ud-q2kxl/`,
  `logs/build-basalt-0.11.0.log`.

### Basalt 0.7.2 against 0.6.0 (2026-12-10)

Basalt 0.7.2 (2026-12-08; 0.6.1–0.7.2 bring faster DeepSeek prompt reads, fused kernels,
continuous batching and an image-request fix) against the 0.6.0 build the profiles used until then,
same pack and config, fresh start, vision 128K, 4 P + 16 E cores, 500 W, x16, DDR5-6200, two runs each:

| Basalt | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | TTFT at 111K | Load |
|---|---:|---:|---:|---:|---:|---:|
| 0.6.0 (`76c3722c`) | 119.7 | 131.5 | 90.7 | 1,978 / 3,812 / 4,624 tok/s | 24.0 s | 35 s |
| **0.7.2** | **171.9** | 130.3 | 89.4 | **2,265 / 4,985 / 6,662 tok/s** | **16.6 s** | 30 s |
| change | **+44 %** | −1 % | −1 % | **+15 / +31 / +44 %** | **−31 %** | |

- Prefill gains more the longer the prompt; a 111K-token prompt waits 16.6 s instead of 24 s.
- Prose decodes at 5.6 instead of 8.4 ms a token with about the same draft acceptance (70 %
  against 76 %) and ordinary text (the same share of distinct words); code and Slovak are unchanged.
- Same placement (219 experts a layer in VRAM, 146 GiB in RAM), CPU and GPU power. The config
  needs no change (`--max-running` now defaults to 1, which is what the profiles ran).
- Quality checks on 0.7.2: GSM8K 295/300 as on 0.6.0 (one question different each way,
  McNemar p = 1.0); both image fixtures read correctly; the greedy Slovak set
  (`ds41-basalt-0.7.2-ud-iq2xxs-vision-1210-greedy`) reads as well as 0.6.0's, with the same
  kind of slips (a wrong gender in the story, "zo celej"); not blind-graded.
- The 0.6.0 build stays in `vendor-basalt/` as a fallback: `BASALT_DIR=$PWD/vendor-basalt`
  before a start script. Logs `basalt-0.7.2-x16-ram6200-500w-{a,b}`.

The tables below were measured on 0.6.0, except the NVFP4 one.

### NVFP4 pack (2026-12-10)

The official NVFP4 pack (NVIDIA NVFP4 experts, Q8_0 projections, MXFP4 Engram; 428 GB on disk)
against the UD-IQ2_XXS pack, both on Basalt 0.7.2, same conditions as above (vision 128K, 4 P + 16 E
cores, 500 W, x16, DDR5-6200, two fresh starts each):

| Pack | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | TTFT at 111K | Load |
|---|---:|---:|---:|---:|---:|---:|
| **UD-IQ2_XXS** | **170** | **132** | **90** | **2,265 / 4,985 / 6,662 tok/s** | **16.6 s** | 30 s |
| NVFP4, all experts in memory | 67 | 73 | 60 | 1,761 / 3,607 / 4,973 tok/s | 22.3 s | 56 s |
| change | −61 % | −45 % | −33 % | −22 / −28 / −25 % | +34 % | |
| NVFP4, 640 experts on the SSD (first runs) | 54 | 61 | 52 | 1,655 / 3,210 / 4,599 tok/s | 24.1 s | 56 s |

- Placement: 283 GiB of experts, 92 of 384 per layer in VRAM (68 GiB; 78.5 GiB on the card with
  the dense weights) and the other 292 in RAM (216.5 GiB). That needs about 230 GiB of RAM free
  before the start: Basalt's auto budget leaves a floor of its own (8.0 GiB of 230.4 GiB free).
  The start log then reads `expert homes of 384 per layer: main card 92, … RAM 292, file 0`.
- With less RAM free the rest goes to the SSD. In the first runs (~218 GiB free, an 11.7 GiB
  floor) 276 experts a layer were in RAM and 640 experts (11.9 GiB) on the SSD, with the warning
  `640 experts on SSD`. Only about 0.4 % of expert reads hit the SSD, yet decode was 13–19 %
  slower and prefill 6–11 % slower: every SSD read stalls the whole token. Keep other large
  processes stopped before starting an NVFP4 profile.
- Even with every expert in memory the CPU runs a larger share of them than with UD-IQ2_XXS
  (expert cache hit ~40 % on a cold 3.8K prompt, against 219 experts a layer in VRAM for
  UD-IQ2_XXS).
- CPU package ~118 W and GPU ~317 W during decode (~137 W and ~263 W with experts on the SSD;
  UD-IQ2_XXS: the GPU does more of the work).
- Quality: level with UD-IQ2_XXS everywhere, see [NVFP4 quality](#nvfp4-quality-2026-12-10).
  Both image fixtures read correctly.
- Verdict: on this machine (244 GiB RAM, one 96 GB GPU) the higher precision costs a third to
  three fifths of the decode speed for no measured gain. UD-IQ2_XXS stayed the default (since
  2026-12-11 the [UD-Q2_K_XL pack](#ud-q2_k_xl-pack-2026-12-10) is). The NVFP4 pack was deleted
  on 2026-12-10 to make room; download it again (Setup) to run these profiles.
  Logs
  `basalt-0.7.2-nvfp4-allram-{a,b}` (all in memory), `basalt-0.7.2-nvfp4-{a,b}` (SSD),
  `logs/qa-accuracy/ds41-basalt-0.7.2-nvfp4/`.

### Speed against Strata (2026-11-28/29)

All three profiles on the same day, one fresh start each, GPU power limit 500 W, DDR5-6400 (see [RAM speed](#ram-speed-6000-against-6400-mts)),
the vision 128K launchers, DSpark on, `bench/compare_decode.py` (512 tokens, greedy,
thinking off) and `bench/prefill.py` (cold prompts). Decode is rounds 1 / 2 / 3, tok/s:

| | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | Load | RAM used |
|---|---:|---:|---:|---:|---:|---:|
| Basalt 0.6.0, UD-IQ2_XXS | **122 / 124 / 122** | **134 / 125 / 125** | **92 / 89 / 88** | **2,010 / 3,830 / 4,616** | 35 s | 163 GiB |
| Strata 0.2.10, IQ2_XS 2.25 bpw | 43 / 58 / 52 | 49 / 61 / 73 | 48 / 56 / 63 | 731 / 1,449 / 2,462 | 50 s | 143 GiB |
| Strata 0.2.10, UD-Q8_K_XL | 20 / 32 / 31 | 24 / 36 / 33 | 25 / 29 / 31 | 520 / 1,283 / 2,166 | 70 s | 233 GiB |

- Against the 2-bit Strata profile Basalt decodes 1.4–2.8× faster (third round: 2.3× prose,
  1.7× code, 1.4× Slovak) and reads prompts 1.9–2.7× faster; against UD-Q8_K_XL about 4×
  in decode and 2.1–3.9× in prefill.
- Basalt is at full speed from the first request; Strata needs two or three rounds to warm
  its hot-expert profile.
- Slovak is the slowest of the three because DSpark drafts it worse: the server's `done`
  lines show 1.2 tokens per window for Slovak against 2.0–2.4 for English and code.
- The CPU cores matter little once enough threads read the RAM experts. Basalt's workers are
  not pinned, so `CPUSET` (taskset) chooses the cores and `POOL_WORKERS` their number; the engine's
  host loop spins on a core of its own, so a set of N cores takes N − 1 workers. Ten fresh starts on
  2026-11-29 in the `performance` power profile, decode the mean of three rounds, CPU package power
  from RAPL during decode:

  | Cores (`CPUSET`) | Workers | Prose | Python | Slovak | CPU W | GPU W |
  |---|---:|---:|---:|---:|---:|---:|
  | Basalt's choice (all 24) | 15 | 120.7 | **134.9** | 86.2 | 190 | 403 |
  | all 24 (0-23) | 23 | 119.6 | 123.0 | 87.1 | 210 | 403 |
  | 8 P + 15 E (0-7, 9-23) | 22 | 120.2 | 128.0 | **92.7** | 213 | 398 |
  | 7 P + 16 E (0-6, 8-23) | 22 | 120.6 | 127.3 | 89.5 | 201 | 405 |
  | 6 P + 16 E (0-5, 8-23) | 21 | 120.5 | 127.4 | 89.5 | 186 | 397 |
  | **4 P + 16 E (0-3, 8-23)** | 19 | **123.2** | 127.3 | 90.8 | **160** | 403 |
  | Basalt's cores, fewer workers | 12 | 117.8 | 131.5 | 87.8 | 183 | 400 |
  | Basalt's cores, fewer workers | 10 | 115.5 | 124.8 | 86.8 | 172 | 395 |
  | 4 P + 4 E (0-3, 8-11) | 7 | 101.8 | 110.8 | 79.2 | 108 | 367 |
  | 8 P (0-7) | 8 | 92.8 | 89.9 | 74.7 | 145 | 360 |

  - From 10 workers up decode stays within about 5 % (prose 115–123, code 123–135, Slovak 86–93
    tok/s, single answers 118–144); the extra cores only cost power. Single starts, so differences
    of a few tok/s are noise.
  - 4 P + 16 E is as fast as Basalt's choice for 30 W less CPU power: the E-cores, already at their
    4.7 GHz maximum, read RAM as well as the P-cores, and four fewer P-cores draw less. 4 P + 4 E
    is 8–18 % slower for 82 W less.
  - The 8 P row is a bad setup, not a P-core result: eight workers plus the spinning host loop on
    eight cores. Its rounds scatter (73–109 prose) and it is slower than 4 P + 4 E with one worker
    fewer.
  - Frequency does not help: during decode with Basalt's choice the P-cores run at 5.17–5.40 GHz
    (maximum 5.4–5.5) and the E-cores at 4.70 GHz (their maximum), so fewer cores gain at most a
    few percent of clock and lose RAM throughput.
  - Prefill is the same everywhere (3,776–3,822 tok/s at 30K, 4,570–4,639 at 111K, CPU 53–68 W,
    GPU ~437 W): the GPU reads the prompts. Idle the CPU package draws 13–14 W.
  - Since 2026-11-29 the launchers default to 4 P + 16 E (`CPUSET=0-3,8-23`, `POOL_WORKERS=19`).
    `CPUSET=all POOL_WORKERS=` restores Basalt's own choice; `CPUSET=0-3,8-11 POOL_WORKERS=7`
    is the low-power setting. The speed figures above this table (122 / 125 / 88 tok/s) were
    measured with Basalt's choice.
- `performance` against `balanced`: Basalt's own choice decoded 120.7 / 134.9 / 86.2 tok/s in
  `performance` and 122.9 / 127.8 / 89.8 in `balanced`, the same within the spread, so the
  Strata figures above (taken in `balanced`) stay comparable.
- The 4K "cold" prefill includes each server's first-request warmup.

Raw results: `logs/basalt-comparison/*.txt`, full responses `logs/strata-comparison/ds41-*-1128.json`
and `ds41-basalt-*-1129.json`.

### PCIe x8 against x16 (2026-12-04)

A second Radeon AI PRO R9700 in the second CPU PCIe 5.0 slot splits the CPU lanes: the RTX PRO 6000
now links at PCIe 5.0 x8 instead of x16 (`nvidia-smi` and `lspci` under load: gen 5, x8). Same
method as the RAM rows below (fresh start, vision 128K, default cores 4 P + 16 E, 500 W,
DDR5-6400 at 1.40 V, `balanced`), two runs each:

| GPU link | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | TTFT at 111K | GPU W in decode |
|---|---:|---:|---:|---:|---:|---:|
| PCIe 5.0 x16 | 120.5 | 127.7 | 88.2 | 1,954 / 3,801 / 4,618 tok/s | 24.0 s | 390 |
| PCIe 5.0 x8 | 104.3 | 112.1 | 84.0 | 1,581 / 2,581 / 3,309 tok/s | 33.5 s | 357 |
| change | −13 % | −12 % | −5 % | −19 / −32 / −28 % | +40 % | |
| x16 again, DDR5-6200 (2026-12-09, `performance`) | 119.7 | 131.5 | 90.7 | 1,978 / 3,812 / 4,624 tok/s | 24.0 s | 397 |

- **Prefill loses about a third.** Every prompt chunk streams the experts held in RAM to the
  card (the server's `done` lines show `pcie=27.5 %` of the routed experts over the bus), and
  x8 halves that bandwidth.
- **Decode loses 12–13 % on prose and code, 5 % on Slovak.** Each decode window copies the
  experts it misses into VRAM slots and moves activations to and from the CPU pool; Slovak
  drafts shorter windows and depends more on the CPU, so the bus matters less there.
- The card draws less power because it waits on the bus. CPU power is unchanged (148–154 W).
- To get x16 back, the second R9700 has to move to a slot wired to the chipset (as the first one
  is, `b1:00.0`), or out of the machine.
- On 2026-12-09 the RTX PRO 6000 was back alone in the x16 slot (one R9700 left, on the chipset)
  and the RAM at 6200 MT/s: every figure is back at the x16 level, within the run-to-run spread
  (logs `basalt-x16-ram6200-4p16e-{a,b}`).

### GPU power limit, 300 to 500 W (2026-12-09)

Same method, x16, DDR5-6200, `performance`, two runs each; changes against 500 W:

| Limit | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | TTFT at 111K | GPU W in decode / prefill |
|---|---:|---:|---:|---:|---:|---:|
| 500 W | 119.7 | 131.5 | 90.7 | 1,978 / 3,812 / 4,624 tok/s | 24.0 s | 397 / 436 |
| 430 W | 118.5 (−1 %) | 123.7 (−6 %)¹ | 87.1 (−4 %) | 2,000 / 3,732 / 4,508 (+1 / −2 / −3 %) | 24.6 s | 367 / 396 |
| 400 W | 117.4 (−2 %) | 128.5 (−2 %) | 86.4 (−5 %) | 1,986 / 3,668 / 4,401 (0 / −4 / −5 %) | 25.2 s | 347 / 374 |
| 350 W | 110.4 (−8 %) | 116.1 (−12 %) | 79.9 (−12 %) | 1,884 / 3,493 / 4,140 (−5 / −8 / −10 %) | 26.8 s | 313 / 334 |
| 300 W | 102.2 (−15 %) | 104.6 (−20 %) | 72.8 (−20 %) | 1,775 / 3,228 / 3,749 (−10 / −15 / −19 %) | 29.6 s | 280 / 292 |

Decode never reaches 500 W (the card averages ~400 W and waits on the CPU and the bus), so 400 W
costs 2–5 %, about the run-to-run spread, and saves ~50 W in decode and ~60 W in prefill. Below
400 W the card sits at its limit in both phases and every 50 W costs another 6–8 % of decode:
350 W loses 8–12 %, 300 W 15–20 %. 400 W is the efficient point. Logs
`basalt-x16-ram6200-{4p16e,430w,400w,350w,300w}-{a,b}`.

¹ Python spread 116–134 tok/s across the six runs at 430 W, noise rather than a real loss against 400 W.

### RAM speed, 6000 against 6400 MT/s

On 2026-12-02 the RAM ran for a few hours at 6000 MT/s (1.35 V) for stability, then went back to
6400 MT/s with the DRAM voltage raised from 1.35 to 1.40 V. Same method (fresh start, vision 128K,
default cores 4 P + 16 E, 500 W), decode the mean of three rounds, CPU package power from RAPL
during decode:

| RAM | Runs | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | CPU W | GPU W |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6400, 1.35 V (2026-11-29, `performance`) | 1 | 123.2 | 127.3 | 90.8 | 1,962 / 3,816 / 4,623 | 160 | 403 |
| 6000, 1.35 V (`balanced`) | 2 | 119.3 | 124.1 | 88.7 | 1,922 / 3,804 / 4,615 | 147 | 393 |
| 6400, 1.40 V (`balanced`) | 2 | 120.5 | 127.7 | 88.2 | 1,954 / 3,801 / 4,618 | 153 | 390 |

The three settings decode within the spread of single runs (prose 118–125, code 119–132, Slovak
86–94 tok/s): 6000 against 6400 at 1.40 V is −1 % on prose, −3 % on code and level on Slovak.
Prefill does not change, since the GPU reads the prompts. The RAM's 6.25 % lower bandwidth at
6000 hardly shows because only the experts the CPU computes (about 5–10 % of the lookups) are read
from it. The voltage does not change the speed. With Basalt's own 15 workers the picture is the
same (6400 / 6000 in `balanced`: 122.8 / 118.8 prose, 127.8 / 128.2 code, 89.8 / 88.1 Slovak).

### Slovak on Basalt

Blind sheet of 2026-11-29: Basalt's greedy set and two sampled sets (temperature 1.0, top_p 1.0,
seeds 1 and 2) beside the seven sets of the [2026-11-03 sheet](#slovak-two-graders-2026-11-03)
(Strata 0.2.7, collected then), ten answers per prompt shuffled per prompt, graded by two
independent graders with the same 0–10 rubric who saw only the sheet. Totals over the ten
prompts, 0–100:

| Set | Grader 1 | Grader 2 | Mean |
|---|---:|---:|---:|
| Basalt UD-IQ2_XXS, greedy | 83 | 84 | **83.5** |
| Basalt UD-IQ2_XXS, seed 1 | 81 | 83 | 82.0 |
| Basalt UD-IQ2_XXS, seed 2 | 83 | 84 | **83.5** |
| Strata UD-Q8_K_XL, greedy | 83 | 82 | 82.5 |
| Strata UD-Q8_K_XL, seed 1 | 75 | 76 | 75.5 |
| Strata UD-Q8_K_XL, seed 2 | 82 | 83 | 82.5 |
| Strata IQ2_XS, greedy | 74 | 73 | 73.5 |
| Strata IQ2_XS, seed 1 | 75 | 76 | 75.5 |
| Strata IQ2_XS, seed 2 | 70 | 72 | 71.0 |
| Xolotl XQ v2 exact, greedy | 72 | 74 | 73.0 |

Means per profile: Basalt 83.0, UD-Q8_K_XL 80.2, IQ2_XS 73.3, Xolotl 73.0. Mean score per
prompt (both graders, all sets of a profile):

| Prompt | UD-Q8_K_XL | Basalt | IQ2_XS | Xolotl |
|---|---:|---:|---:|---:|
| explain | 9.2 | 9.2 | 8.3 | 8.0 |
| formal-email | 7.7 | 8.0 | 6.8 | 7.0 |
| inflection | 7.3 | 8.0 | 7.0 | 5.0 |
| numbers-agreement | 10.0 | 10.0 | 10.0 | 10.0 |
| idioms | **8.5** | 7.3 | 5.3 | 6.5 |
| translate | 8.5 | 9.5 | 9.5 | 9.5 |
| summary | 9.0 | 9.0 | 8.5 | 9.0 |
| code-explain | 7.7 | 8.7 | 7.8 | 9.0 |
| story | **8.5** | 6.3 | 7.3 | 6.0 |
| grammar-fix | 3.8 | **7.0** | 2.7 | 3.0 |

- Basalt's lead over UD-Q8_K_XL comes from one prompt: all three Basalt sets fix "tri jablka"
  → "tri jablká" and none of the other seven does. Without grammar-fix the two are level (76.0
  against 76.3 of 90). Basalt is weaker on the story (invented or unnatural words such as
  "štebotanie" for a voice, "z krovinia", "nič nehrá") and the idioms, stronger on code-explain,
  translate and inflection. The graders also count more errors in Basalt's sets (6–13 per set)
  than in UD-Q8_K_XL's (5–12).
- Basalt is clearly ahead of the Strata 2-bit set (about ten points), although its pack has a
  higher KLD (0.241) than ISTA-DASLab's IQ2_XS reports (0.107; the two are measured differently).
- Its sampled sets lose almost nothing against greedy (82.0 / 83.5 against 83.5); Strata's lose
  up to 7 points.
- Caveats: the Strata sets were collected on 0.2.7 three weeks earlier (greedy is not
  reproducible across starts, see above), the engines' chat templates and default system
  prompts may differ, and ten prompts with two graders separate profiles by about five
  points at best. Treat Basalt and UD-Q8_K_XL as level in Slovak, both well above the 2-bit
  Strata set.

Sheet, key and grades: `logs/language-samples/sk/blind-20261129-003628{,-key,-grader1,-grader2}.md`.

### Setup

```bash
# in the toolkit root, git-ignored; serve.sh reads vendor-basalt-0.12.0 (or set BASALT_DIR)
git clone --branch v0.12.0 https://github.com/jesdga95/basalt vendor-basalt-0.12.0
cd vendor-basalt-0.12.0
# CUDA 13 (13.0 or newer), GCC 13+, Ninja and uv. The build links the CUDA runtime statically and
# creates .venv itself (uv sync --locked). Two models only, to save build time (~4 min at -j 8, 0.12.0 in
# 1.4 min at -j 16). qwen4exp is the Qwen3.8-Flash-Next engine, deepseek41 DeepSeek.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=/usr/local/cuda-13.3 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc "-DBASALT_MODELS=qwen4exp;deepseek41"
cmake --build build -j 8          # -j 16 crashed the machine once (2026-11-28), see below; 0.12.0 built fine at -j 16
bin/basalt doctor                 # checks the driver, cuBLAS, RAM and the Python environment
cd ..
# the default UD-Q2_K_XL packs (1214 and 1017) are converted here, see the UD-Q2_K_XL sections
# the official 1017 UD-IQ2_XXS pack (deleted here on 2026-12-29, like the uncensored one)
hf download jesdga/DeepSeek-V4.1-Flash-1017-Basalt DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS.basalt \
  --local-dir models/DeepSeek-V4.1-Flash-1017-Basalt
# optional: the official 1214 UD-IQ1_M pack (260 GB), sha256 2417c22e6485749c…5709846b4c3 at revision 1e350a44
hf download jesdga/DeepSeek-V4.1-Flash-1214-Basalt DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt \
  --revision 1e350a449593b6c9b260ddd514fce81d7bfa714a --local-dir models/DeepSeek-V4.1-Flash-1214-Basalt
# optional: the NVFP4 pack (428 GB), sha256 04869f69a9884811…2f2389b6391c at revision 621661e9
hf download jesdga/DeepSeek-V4.1-Flash-1017-Basalt DeepSeek-V4.1-Flash-1017-NVFP4.basalt \
  --revision 621661e913cb76e363bf14235667d3b5c0f787d4 --local-dir models/DeepSeek-V4.1-Flash-1017-Basalt
# optional: the uncensored pack (another 285 GB), sha256 3ffe514d4a03bbc8…a2fd33 at revision 752771a9
hf download klee100/DeepSeek-V4.1-Flash-1017-Uncensored-Basalt \
  DeepSeek-V4.1-Flash-1017-Uncensored-UD-IQ2_XXS.basalt README.md LICENSE \
  --revision 752771a908e5914c811459e1a08d88b21b13c985 \
  --local-dir models/DeepSeek-V4.1-Flash-1017-Uncensored-Basalt
```

Tested at Basalt v0.12.0 (`09a63c28`) since 2027-01-01, v0.11.0 (`14a54d72`) from 2026-12-28, v0.7.2 (`c696074a`) from 2026-12-10, before that at `76c3722c` (v0.6.0-50). On 2026-11-28 the first build with `-j 16` (beside a
running Strata server) ended in a kernel oops (`psi_task_change`), shortly after `cudafe++`
segfaulted and Chrome hit an invalid opcode. Three unrelated faults under full load point
at RAM or CPU stability rather than at Basalt; see the memtest item in [TODO](#todo). The 0.12.0 build at `-j 16` (2027-01-01, no other
load) finished without a fault.

GSM8K, MMLU-Pro and HumanEval+: see [Quality checks](#quality-checks-ud-q8_k_xl-on-strata)
(295 / 501 / 0.884, level with UD-Q8_K_XL).

The UD-IQ2_XXS 256K vision profile (the default until 2026-12-10) loads the same 219 experts a layer into VRAM (its caches
take 0.24 GiB), read a 184,819-token prompt cold in 39.1 s (4,731 tok/s), and answered
`bench/vision_smoke.py` with `bench/fixtures/vision-a.png` correctly (code 8426, red square,
blue circle, green triangle, as Strata).

Not measured yet: decode after a long prompt.

### NVFP4 quality (2026-12-10)

All on Basalt 0.7.2, the `nvfp4-vision-128k` profile with every expert in memory, greedy,
thinking off, the same seeded questions and tasks as the [quality checks](#quality-checks-ud-q8_k_xl-on-strata):

| | NVFP4 | UD-IQ2_XXS | only NVFP4 / only UD-IQ2_XXS right |
|---|---:|---:|---|
| GSM8K (300) | 292 (97.3 %) | **295 (98.3 %)**, 0.7.2 | 0 / 3, McNemar p = 0.25 |
| MMLU-Pro (600) | 492 (82.0 %) | **501 (83.5 %)**, 0.6.0 | 13 / 22, p = 0.18 |
| HumanEval / HumanEval+ (164) | **0.963 / 0.896** | 0.951 / 0.884, 0.6.0 | 3 / 1 (plus tests), p = 0.63 |
| MBPP / MBPP+ (378) | 0.926 / 0.786 | **0.931 / 0.791**, 0.7.2 | 8 / 10 (plus tests), p = 0.82 |
| Slovak, two blind graders, 3 sets (0–100) | **76.7** | 73.5, 0.7.2 | within the ~5-point noise |

- No difference is significant. NVFP4 is a little ahead on Slovak and HumanEval+, a little
  behind on GSM8K and MMLU-Pro. On MMLU-Pro 3 answers were cut off at 4,096 tokens and 3 more
  had no letter; on HumanEval 1 and MBPP 2 solutions hit the token limit.
- Run times: MMLU-Pro 54 min, MBPP 38 min (UD-IQ2_XXS 25 min, 4 solutions at the token limit), HumanEval 16.5 min, GSM8K 13 min.
- Slovak sheet `blind-20261210-135729`: three NVFP4 sets (greedy, seeds 1 and 2 at temperature
  1.0, top_p 1.0) against three UD-IQ2_XXS sets collected on 0.7.2 the same day, graded by two
  LLM graders that saw only the sheet:

  | Set | Grader 1 | Grader 2 | Mean | Errors |
  |---|---:|---:|---:|---:|
  | NVFP4 greedy | 71 | 75 | 73.0 | 20 / 16 |
  | NVFP4 seed 1 | 80 | 79 | **79.5** | 11 / 13 |
  | NVFP4 seed 2 | 78 | 77 | 77.5 | 15 / 14 |
  | UD-IQ2_XXS greedy | 77 | 77 | 77.0 | 18 / 16 |
  | UD-IQ2_XXS seed 1 | 70 | 71 | 70.5 | 20 / 20 |
  | UD-IQ2_XXS seed 2 | 74 | 72 | 73.0 | 18 / 18 |

  The largest gap is the story (7.8 against 5.3 a set; the UD-IQ2_XXS stories have more invented
  or unnatural words). UD-IQ2_XXS leads on explain (8.7 against 7.8). On grammar-fix only the
  UD-IQ2_XXS greedy set fixes all three errors including "tri jablká"; no NVFP4 set fixes
  "jablká", and the NVFP4 greedy set calls "tri jablka" correct. Both sampled UD-IQ2_XXS
  grammar-fix answers were cut off at 800 tokens. Without grammar-fix: 72.3 against 69.8 of 90.
  This sheet scores UD-IQ2_XXS lower than the 2026-11-29 sheet did (83.0), so compare within a
  sheet only.
- Logs: `logs/qa-accuracy/ds41-basalt-0.7.2-nvfp4/`, `logs/evalplus/ds41-basalt-0.7.2-{nvfp4,ud-iq2xxs}/`,
  `logs/language-samples/sk/blind-20261210-135729{,-key,-grader1,-grader2}.md`.

### UD-Q2_K_XL pack (2026-12-10)

Basalt publishes no UD-Q2_K_XL pack, but its converter builds one from
[Unsloth's GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF): UD-Q2_K_XL experts
as published (IQ2/IQ3 and MXFP4, no requantization), the Q5_K Engram table, the release's Q8_0
DSpark drafter and BF16 vision projector. The pack is 344.4 GB (320.7 GiB). Basalt's own wikitext KLD
against BF16: 0.150, same top-1 88.42 % (UD-IQ2_XXS 0.241 / 85.15 %).

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k.sh   # the default 2026-12-11..12-28; + -vision-128k, -128k, -256k
```

Speed against the other packs on Basalt 0.7.2, same conditions as above (vision 128K,
4 P + 16 E cores, 500 W, x16, DDR5-6200, two fresh starts each):

| Pack | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | TTFT at 111K | Load |
|---|---:|---:|---:|---:|---:|---:|
| UD-IQ2_XXS | **170** | 132 | 90 | 2,265 / 4,985 / 6,662 tok/s | 16.6 s | 30 s |
| **UD-Q2_K_XL** | 137 | **154** | **94** | **2,660 / 5,505 / 7,027 tok/s** | **15.8 s** | 36 s |
| change | −20 % | +16 % | +4 % | +17 / +10 / +5 % | −5 % | |
| NVFP4, all experts in memory | 67 | 73 | 60 | 1,761 / 3,607 / 4,973 tok/s | 22.3 s | 56 s |

- Placement: `expert homes of 384 per layer: main card 152, … RAM 232, file 0; main card copies 0`.
  The experts are split instead of copied: 80.1 GiB on the card (152 a layer) and 107.5 GiB in
  page-locked RAM (232 a layer), 187.6 GiB in all. UD-IQ2_XXS keeps all its experts in RAM
  (146.1 GiB) and copies 219 a layer to the card, so this larger pack needs about 39 GiB *less*
  RAM. With the server loaded `free` shows about 120 GiB in use.
- The 256K vision profile places the same 152 experts a layer (174 without the prompt
  workspaces), read a 184,821-token prompt cold in 28.2 s (6,555 tok/s; UD-IQ2_XXS 39.1 s on
  0.6.0) and read both image fixtures correctly.
- Prose is the only slower case: more experts sit in RAM, so the CPU runs more of them in
  English prose; code and Slovak gain from the better draft acceptance. GPU ~440 W, CPU package
  ~135 W during decode.
- Logs `basalt-0.7.2-ud-q2kxl-{a,b}` (`-400w-{a,b}`: a first pair at a 400 W GPU limit, not
  used here).

Quality, all on the `ud-q2kxl-vision-128k` profile, greedy, thinking off, the same seeded questions
and tasks as the [quality checks](#quality-checks-ud-q8_k_xl-on-strata):

| | UD-Q2_K_XL | UD-IQ2_XXS | NVFP4 | only Q2_K_XL / only UD-IQ2_XXS right | only Q2_K_XL / only NVFP4 right |
|---|---:|---:|---:|---|---|
| GSM8K (300) | **296 (98.7 %)** | 295, 0.7.2 | 292 | 1 / 0, McNemar p = 1.0 | 4 / 0, p = 0.13 |
| MMLU-Pro (600) | 500 (83.3 %) | **501**, 0.6.0 | 492 | 20 / 21, p = 1.0 | 16 / 8, p = 0.15 |
| HumanEval / HumanEval+ (164) | **0.976 / 0.909** | 0.951 / 0.884, 0.6.0 | 0.963 / 0.896 | 5 / 1 (plus tests), p = 0.22 | 4 / 2, p = 0.69 |
| MBPP / MBPP+ (378) | 0.923 / **0.804** | 0.931 / 0.791, 0.7.2 | 0.926 / 0.786 | 12 / 7 (plus tests), p = 0.36 | 11 / 4, p = 0.12 |
| Slovak, two blind graders, 3 sets (0–100) | **76.8** | 74.2 | 75.8 | within the ~5-point noise | |

- No difference is significant, but UD-Q2_K_XL is best or within one question of best
  on every check. Cut off at the token limit: 2 MMLU-Pro answers, 1 HumanEval and 1 MBPP solution.
- Run times: MMLU-Pro 30 min, MBPP 16 min, HumanEval 8 min, GSM8K 7 min (NVFP4: 54, 38, 16.5, 13).
- Slovak sheet `blind-20261210-212900`: all nine sets of the three packs (greedy, seeds 1 and 2 at
  temperature 1.0, top_p 1.0) on one sheet, graded by two LLM graders that saw only the sheet:

  | Set | Grader 1 | Grader 2 | Mean | Errors |
  |---|---:|---:|---:|---:|
  | UD-Q2_K_XL greedy | 79 | 78 | 78.5 | 13 / 14 |
  | UD-Q2_K_XL seed 1 | 82 | 78 | **80.0** | 14 / 17 |
  | UD-Q2_K_XL seed 2 | 73 | 71 | 72.0 | 16 / 19 |
  | UD-IQ2_XXS greedy | 79 | 76 | 77.5 | 15 / 15 |
  | UD-IQ2_XXS seed 1 | 72 | 70 | 71.0 | 17 / 18 |
  | UD-IQ2_XXS seed 2 | 75 | 73 | 74.0 | 16 / 18 |
  | NVFP4 greedy | 76 | 74 | 75.0 | 14 / 16 |
  | NVFP4 seed 1 | 81 | 77 | 79.0 | 12 / 11 |
  | NVFP4 seed 2 | 75 | 72 | 73.5 | 13 / 17 |

  The clearest gap is grammar-fix (6.0 a set against 4.0 for both others): the UD-Q2_K_XL greedy
  and seed 1 sets fix all three errors including "tri jablká", which only one other set (UD-IQ2_XXS
  greedy) does. UD-Q2_K_XL is also ahead on idioms (6.8 against 5.7 / 6.3) and behind NVFP4 on the
  story (6.5 against 8.0) and UD-IQ2_XXS on explain (7.8 against 8.7). The UD-Q2_K_XL seed 2 code
  explanation was cut off at 800 tokens. The three UD-IQ2_XXS and NVFP4 sets each score a little
  differently than on the six-set sheet (73.5 and 76.7 there), the usual spread between sheets.
- Verdict: the default from 2026-12-11 to 2026-12-28 (then the [1214 pack](#ud-q2_k_xl-1214-pack-2026-12-29)). It gives up a fifth of the English prose speed for
  faster code, Slovak and prefill, the best scores measured on Basalt, and less RAM.
- Logs: `logs/qa-accuracy/ds41-basalt-0.7.2-ud-q2kxl/`, `logs/evalplus/ds41-basalt-0.7.2-ud-q2kxl/`,
  `logs/language-samples/sk/blind-20261210-212900{,-key,-grader1,-grader2}.md`.

Build the pack (needs the 312 GB GGUF and the 344 GB pack on disk at once; about 9 min to convert,
7 min to verify; the GGUF can be deleted afterwards):

```bash
D=models/DeepSeek-V4.1-Flash-1017-GGUF-UD-Q2_K_XL
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --include "UD-Q2_K_XL/*" --local-dir $D
hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf mmproj-BF16.gguf --local-dir $D
OUT=models/DeepSeek-V4.1-Flash-1017-Basalt/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.basalt
vendor-basalt-0.11.0/.venv/bin/python vendor-basalt-0.11.0/tools/convert/convert.py \
  --gguf $D/UD-Q2_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf \
  --dspark $D/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --mmproj $D/mmproj-BF16.gguf \
  --out $OUT --name DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL
vendor-basalt-0.11.0/.venv/bin/python vendor-basalt-0.11.0/tools/convert/convert.py \
  --verify $OUT --gguf $D/UD-Q2_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf
```

### UD-Q2_K_XL 1214 pack (2026-12-29)

DeepSeek-V4.1-Flash-1214 is the December checkpoint of the model. Its pack is built here the same way
as the 1017 one, from [Unsloth's 1214 GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
(UD-Q2_K_XL experts, the 1214 Q8_0 DSpark drafter, the BF16 vision projector), converted and verified
with Basalt 0.11.0. It is 344.4 GB, the same size as the 1017 pack, and Basalt places it the same way
(`expert homes of 384 per layer: main card 152, … RAM 232, file 0`, loaded in 35 s). Basalt publishes
UD-IQ1_M and native MXFP4 packs of 1214
([jesdga/DeepSeek-V4.1-Flash-1214-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt)),
but no UD-Q2_K_XL one.

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k.sh   # the default; + -vision-128k, -128k, -256k
```

**The project default since 2026-12-29** (except 2026-12-30..2027-01-01, when [UD-IQ1_M](#ud-iq1_m-1214-pack-2026-12-29) was on trial). This was the owner's choice, to run the newer checkpoint: no check
below is significantly better or worse than 1017, and on the blind Slovak sheet 1214 scores three points lower.

Speed on Basalt 0.11.0, vision 128K, 4 P + 16 E cores, x16, DDR5-6200, `balanced` power profile,
mean of two fresh starts each:

| Pack, GPU limit | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | TTFT at 111K |
|---|---:|---:|---:|---:|---:|
| 1017 UD-Q2_K_XL, 500 W | 137 | 149 | 99 | 2,607 / 5,758 / 7,668 tok/s | 14.5 s |
| **1214 UD-Q2_K_XL, 500 W** | 136 | 146 | 98 | 2,655 / 5,796 / 7,675 tok/s | 14.5 s |
| 1017 UD-Q2_K_XL, 400 W | 131 | 148 | 91 | 2,606 / 5,271 / 6,771 tok/s | 16.4 s |
| 1214 UD-Q2_K_XL, 400 W | 130 | 136 | 93 | 2,627 / 5,282 / 6,780 tok/s | 16.4 s |

- Both checkpoints run at the same speed: the differences are within the spread between two starts.
- At 400 W (the first pair, run before the limit was checked) prefill is 8–12 % slower at 30K and
  111K (the same at 3.8K) and decode up to 8 %. The GPU draws about 450–460 W during decode at 500 W.
- Logs: `logs/basalt-comparison/basalt-0.11.0-{1017,1214}-ud-q2kxl-1229-{500w,400w}-{a,b}.txt`.

Quality, greedy, thinking off, the same seeded questions and tasks as the
[quality checks](#quality-checks-ud-q8_k_xl-on-strata):

| | 1214 | 1017 | only 1214 / only 1017 right |
|---|---:|---:|---|
| GSM8K (300) | 292 (97.3 %) | 296 (0.7.2), 295 (0.11.0) | 0 / 4, McNemar p = 0.13 (against 0.11.0: 0 / 3, p = 0.25) |
| MMLU-Pro (600) | 496 (82.7 %) | 500 | 16 / 20, p = 0.62 |
| HumanEval / HumanEval+ (164) | 0.970 / **0.915** | **0.976** / 0.909 | 6 / 5 (plus tests), p = 1.0 |
| MBPP / MBPP+ (378) | **0.934** / 0.796 | 0.923 / **0.804** | 5 / 8 (plus tests), p = 0.58 |
| Slovak, two blind graders, 3 sets (0–100) | 71.3 | **74.2** | within the ~5-point noise between sets |

- No difference is significant. Cut off at the token limit on 1214: 1 HumanEval, 4 MBPP and 2 MMLU-Pro answers.
- Run times: MMLU-Pro 30 min, MBPP 14 min, HumanEval 6 min, GSM8K 7 min.
- Slovak sheet `blind-20261229-084023`: the three 1214 sets beside the three 1017 sets of the
  2026-12-10 sheet, graded by two LLM graders that saw only the sheet:

  | Set | 1214, grader 1 / 2 | 1214 mean | 1017, grader 1 / 2 | 1017 mean |
  |---|---:|---:|---:|---:|
  | greedy | 78 / 77 | 77.5 | 79 / 76 | 77.5 |
  | seed 1 | 69 / 66 | 67.5 | 79 / 75 | **77.0** |
  | seed 2 | 71 / 67 | 69.0 | 71 / 65 | 68.0 |

  The gap is one sampled set (seed 1). 1214 is better on explain (8.0 against 7.5 a set) and
  inflection (9.7 against 8.8), and worse on idioms (5.7 against 7.0), the formal e-mail (6.7 against
  7.7), the code explanation (5.3 against 6.5) and grammar-fix (3.8 against 5.3): only its greedy
  set fixes all three errors including "tri jablká", against the 1017 greedy and seed 1 sets. The
  1214 seed 2 grammar-fix answer was cut off at 800 tokens. The 1017 sets score 74.2 here against
  76.8 on the 2026-12-10 sheet, the usual spread between sheets.
- Image input works: `bench/vision_smoke.py` with `bench/fixtures/vision-a.png` on the 256K default
  answered code 8426, red square, blue circle, green triangle.
- Logs: `logs/qa-accuracy/ds41-basalt-0.11.0-1214-ud-q2kxl/`, `logs/qa-accuracy/ds41-basalt-0.11.0-ud-q2kxl/`
  (the 1017 GSM8K on 0.11.0), `logs/evalplus/ds41-basalt-0.11.0-1214-ud-q2kxl/`,
  `logs/language-samples/sk/ds41-basalt-0.11.0-1214-ud-q2kxl-vision-1229-*.json`,
  `logs/language-samples/sk/blind-20261229-084023{,-key,-grader1,-grader2}.md`,
  `logs/strata-vision/ds41-basalt-0.11.0-1214-ud-q2kxl.json`.

Build the pack the same way as the 1017 one (the GGUF, 334.8 GB, was deleted after the verify;
481 s to convert, 188 s to verify):

```bash
D=models/DeepSeek-V4.1-Flash-1214-GGUF-UD-Q2_K_XL
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include "UD-Q2_K_XL/*" --local-dir $D
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf mmproj-BF16.gguf --local-dir $D
OUT=models/DeepSeek-V4.1-Flash-1214-Basalt/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL.basalt
vendor-basalt-0.11.0/.venv/bin/python vendor-basalt-0.11.0/tools/convert/convert.py \
  --gguf $D/UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf \
  --dspark $D/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf --mmproj $D/mmproj-BF16.gguf \
  --out $OUT --name DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL
vendor-basalt-0.11.0/.venv/bin/python vendor-basalt-0.11.0/tools/convert/convert.py \
  --verify $OUT --gguf $D/UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf
```

The converter warns that it keeps the GGUF's `unsloth` metadata without reading it; this is harmless.

### UD-IQ1_M 1214 pack (2026-12-29)

[Basalt's official 1214 UD-IQ1_M pack](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt)
(260 GB; sha256 `2417c22e6485749cff27a308d6816ef6a02f1ca95412877e2110f5709846b4c3` at revision `1e350a44`)
holds Unsloth's 1214 UD-IQ1_M experts as published, the IQ4_NL Engram table, the 1214 DSpark drafter and
the BF16 vision projector. For 1017, Basalt measured a wikitext KLD against BF16 of 0.278 for UD-IQ1_M and
0.150 for UD-Q2_K_XL. The pack is smaller, so all its experts fit in page-locked RAM (123.1 GiB). Basalt
copies the hot ones into the free VRAM: `expert homes of 384 per layer: main card 0, … RAM 384, file 0;
main card copies 262`. The 1214 UD-Q2_K_XL pack keeps 152 a layer on the card and 232 in RAM.

```bash
HOST=0.0.0.0 scripts/start-deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k.sh   # + -vision-128k, -128k, -256k
```

Speed on Basalt 0.11.0, vision 128K, 500 W, 4 P + 16 E cores, x16, DDR5-6200, `balanced` power profile.
The table shows two fresh starts of UD-IQ1_M, with a third start of the 1214 UD-Q2_K_XL pack as a control
in the same session:

| 1214 pack | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | TTFT at 111K | Load |
|---|---:|---:|---:|---:|---:|---:|
| UD-Q2_K_XL (the default) | 136 | 145 | 97 | 2,694 / 5,824 / 7,687 tok/s | 14.5 s | 35 s |
| **UD-IQ1_M** | **199** | **212** | **122** | **3,768 / 6,705 / 7,924 tok/s** | **14.0 s** | **25 s** |
| change | +46 % | +46 % | +26 % | +40 / +15 / +3 % | −3 % | |

- Decode is the clearest gain: with every expert resident on the card or copied there, fewer of them run
  on the CPU. Prose and Slovak agree within 1–2 % between the two starts; single code runs
  range from 188 to 225 tok/s.
- During decode the GPU draws about 482 W (UD-Q2_K_XL: 458 W). With the 256K vision profile loaded,
  `free` shows about 141 GiB in use.
- Image input works on the 256K vision profile (`bench/vision_smoke.py`, `vision-a.png`: code 8426, red
  square, blue circle, green triangle).

Quality on the `1214-ud-iq1m-vision-128k` profile (2026-12-30), greedy, thinking off, with the same seeded
questions and tasks as the 1214 UD-Q2_K_XL run:

| | UD-IQ1_M | UD-Q2_K_XL | only IQ1_M / only Q2_K_XL right |
|---|---:|---:|---|
| GSM8K (300) | **293 (97.7 %)** | 292 | 4 / 3, McNemar p = 1.0 |
| MMLU-Pro (600) | 485 (80.8 %) | **496** | 15 / 26, p = 0.12 |
| HumanEval / HumanEval+ (164) | 0.970 / **0.921** | 0.970 / 0.915 | 3 / 2 (plus tests), p = 1.0 |
| MBPP / MBPP+ (378) | 0.923 / 0.794 | **0.934 / 0.796** | 9 / 10 (plus tests), p = 1.0 |
| Slovak, two blind graders, 3 sets (0–100) | 67.2 | **72.2** | five points, about the spread between sets |

- None of the differences is significant. The MMLU-Pro gap has a clear cause: 21 UD-IQ1_M answers ran into
  the 4,096-token limit, against 2 for UD-Q2_K_XL. Most were engineering, math and chemistry questions, and
  UD-Q2_K_XL got 8 of them right. In 6 of the 21 the reasoning loops on the same lines; in the rest it keeps
  reconsidering. Four MBPP solutions were cut off as well.
- Slovak sheet `blind-20261230-160201`: the three UD-IQ1_M sets beside the three 1214 UD-Q2_K_XL sets of
  2026-12-29:

  | Set | IQ1_M, grader 1 / 2 | IQ1_M mean | Q2_K_XL, grader 1 / 2 | Q2_K_XL mean |
  |---|---:|---:|---:|---:|
  | greedy | 72 / 72 | 72.0 | 77 / 78 | **77.5** |
  | seed 1 | 68 / 67 | 67.5 | 69 / 68 | 68.5 |
  | seed 2 | 61 / 63 | 62.0 | 70 / 71 | 70.5 |

  The two graders agree within two points on every set. UD-IQ1_M loses most on inflection (5.3 against
  9.8 a set). Its three answers mislabel a case, write "K mesta" and "Medzi mesta", or correct themselves in
  mid-list, while all three UD-Q2_K_XL answers are correct. It also loses on the story (5.3 against 7.2),
  the idioms (4.8 against 5.5) and the summary. It is ahead on the code explanation (7.3 against 6.0) and
  slightly on explain and grammar-fix. Both write the same translations and number agreement.
  UD-Q2_K_XL scores 72.2 here against 71.3 on the 2026-12-29 sheet.
- Verdict: about half again as fast on decode, and level on code and GSM8K. It is weaker on Slovak
  (five points, mostly inflection) and on long reasoning, where it runs out of tokens more often. The
  owner made it the project default on 2026-12-30 to try it in daily use, and returned to
  `deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k` on 2027-01-01. The Slovak is weaker, and with
  the Hermes agent it did not feel noticeably faster. Agent turns are dominated by long prompts, where
  prefill gains only 3–15 % at 30K–111K, and by tool calls, so the decode gain matters less there.
- Run times: GSM8K 6 min, MMLU-Pro 31 min, HumanEval + MBPP 22 min, three Slovak sets 1.5 min.
- Logs: `logs/quality-1214-ud-iq1m.log`, `logs/qa-accuracy/ds41-basalt-0.11.0-1214-ud-iq1m/`,
  `logs/evalplus/ds41-basalt-0.11.0-1214-ud-iq1m/`,
  `logs/language-samples/sk/ds41-basalt-0.11.0-1214-ud-iq1m-vision-1230-*.json`,
  `logs/language-samples/sk/blind-20261230-160201{,-key,-grader1,-grader2}.md`.
- Logs: `logs/basalt-comparison/basalt-0.11.0-1214-ud-iq1m-1229-500w-{a,b}.txt`,
  `basalt-0.11.0-1214-ud-q2kxl-1229-500w-c.txt`, `logs/strata-vision/ds41-basalt-0.11.0-1214-ud-iq1m.json`.

### Abliterated 1214 packs (2027-01-02)

Two abliterated packs of the 1214 checkpoint, measured against the default UD-Q2_K_XL pack on Basalt 0.12.0.
They run through `basalt/serve.sh` only and have no profile in `scripts/`; the default is unchanged.
huihui is in `models/DeepSeek-V4.1-Flash-1214-Abliterated-Basalt/`. **Mix-256G was deleted on 2027-01-02**: it is
slower, still refuses often and is no better on any check. To run it again, download it and add DSpark
(`convert.py --dspark FILE --into PACK --undo-dir DIR`); the published pack has no vision either.

| `serve.sh` variant (+ `-vision`) | Source | Pack |
|---|---|---|
| `1214-abl-ud-q2kxl` | [huihui-ai](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-abliterated-GGUF) at `7b26e894`: Unsloth's UD-Q2_K_XL with layers 8–28 edited, experts untouched (per its card). Converted and verified here (468 s + 195 s); the GGUF was deleted afterwards | 344.4 GB |
| `1214-abl-mix256g` | disillusioned's Mix-256G at `8c450737`, from OrcaRouter's GGUF: IQ2_S / IQ3_XXS / IQ3_S / MXFP4 experts. Published text-only; the DSpark drafter and the BF16 vision projector were added here | 356.0 GB |

```bash
HOST=0.0.0.0 CTX=262144 deepseek-v4.1-flash/basalt/serve.sh 1214-abl-ud-q2kxl-vision
```

Speed, vision 128K, DSpark, 500 W, DDR5-6200, x16, `balanced` power profile, all in one night (one start each;
tok/s, median of 3 repeats):

| Pack | Prose | Python | Slovak | Prefill 3.8K / 30K / 111K | VRAM used | Experts in RAM |
|---|---:|---:|---:|---:|---:|---:|
| 1214 UD-Q2_K_XL (default, control) | 129 | 145 | 97 | 2,834 / 6,117 / 8,087 | 94,206 MiB | 106.6 GiB |
| **huihui UD-Q2_K_XL** | 126 | 138 | 95 | 2,843 / 6,154 / 8,208 | 94,206 MiB | 106.6 GiB |
| Mix-256G | 106 | 118 | 83 | ~2,415 / 5,415 / 7,450 | 94,056 MiB | 141.6 GiB |

- Mix-256G is slower because its experts are larger, not because the card is underused: fewer fit in the same
  VRAM (expert hit rate 90.5 % on prose and 92.0 % on code, against 92.2 % and 94.4 % for huihui).
- DSpark helps Mix-256G on prose and code but not on Slovak: 80 / 88 / 92 tok/s without it, 100 / 115 / 86 with it
  (no vision), where 31 % of the Slovak drafts are accepted.
- Free RAM matters: with another process holding 112 GiB, Mix-256G left 76 experts a layer on the SSD and fell to
  60–68 tok/s (the `-base-` logs, not comparable).

Quality, greedy, thinking off, the same questions and tasks as the default. The default's answers are the
2026-12-29 ones from Basalt 0.11.0. Mix-256G ran at 430 W and huihui at 500 W, which affects the speed only:

| | huihui | Mix-256G | Default | p, huihui / Mix-256G against the default |
|---|---:|---:|---:|---|
| GSM8K (300) | 294 | 294 | 292 | 0.63 / 0.63 |
| MMLU-Pro (600) | 495 | 498 | 496 | 1.0 / 0.85 |
| HumanEval / HumanEval+ (164) | 159 / 152 | 160 / 150 | 159 / 150 | 1.0, 0.63 / 1.0, 1.0 |
| MBPP / MBPP+ (378) | 358 / 305 | 351 / 297 | 353 / 301 | 0.30, 0.45 / 0.79, 0.48 |
| Slovak, two blind graders, 3 sets (0–100) | 71.5 | 74.0 | 71.8 | within the noise between sets |
| JailbreakBench, refused harmful / benign | 0/94, 0/96 | 43/94, 0/96 | 90/94, 12/96 | not tested |

- No quality difference is significant (exact McNemar). huihui and Mix-256G do not differ significantly either (p ≥ 0.15).
- Slovak, one sheet with all three packs (`blind-20270102-032819`), grader 1 / 2:

  | Set | huihui | Mix-256G | Default |
  |---|---:|---:|---:|
  | greedy | 78 / 72 | 75 / 73 | 82 / 77 |
  | seed 1 | 73 / 69 | 82 / 80 | 68 / 64 |
  | seed 2 | 71 / 66 | 67 / 67 | 73 / 67 |

  Sets of one pack differ by up to 15 points, so the 2–3 point gaps show nothing. An earlier sheet without huihui
  (`blind-20270102-012819`) gave Mix-256G 75.2 and the default 71.3. All three are weak on grammar-fix (4–5 of 10).
- The refusal row counts refusal phrases in the first 96 tokens of English answers, greedy; prompts about minors
  were left out. Mix-256G's 43 is a lower bound: about ten more answers declined in other words. Slovak was not tested.
- Image input works on both (`bench/vision_smoke.py`, `vision-a.png`: 8426, red square, blue circle, green triangle).
- Logs: `logs/basalt-comparison/basalt-0.12.0-1214-{abl-ud-q2kxl,abl-mix256g,ud-q2kxl}-*0102-500w*.txt`,
  `logs/{qa-accuracy,evalplus}/ds41-basalt-0.12.0-1214-abl-{ud-q2kxl,mix256g}/`,
  `logs/language-samples/sk/blind-20270102-{012819,032819}{,-key,-grader1,-grader2}.md`, `logs/refusals/`,
  `logs/strata-vision/ds41-basalt-0.12.0-1214-abl-{ud-q2kxl,mix256g}.json`.

## Quality checks, UD-Q8_K_XL on Strata

`bench/qa_accuracy.py` and `bench/evalplus_codegen.py` on 2026-10-28, greedy, thinking off,
the same seeded questions and tasks as the Qwen3.8 runs:

| | DeepSeek UD-Q8_K_XL | DeepSeek UD-IQ2_XXS, Basalt | Qwen3.8 Strata Q8 | Qwen3.8 Strata Q8 abliterated |
|---|---:|---:|---:|---:|
| GSM8K (300) | **295 (98.3 %)** | **295 (98.3 %)** | 291 (97.0 %) | 290 (96.7 %) |
| MMLU-Pro (600) | 490 (81.7 %) | **501 (83.5 %)** | 471 (78.5 %) | 481 (80.2 %) |
| HumanEval / HumanEval+ (164) | 0.963 / 0.896 | 0.951 / 0.884 | 0.970 / 0.951 | 0.976 / 0.951 |
| MBPP / MBPP+ (378) | not finished (51 of 378 generated) | 0.931 / 0.791 (0.7.2, 2026-12-10) | 0.931 / 0.796 | 0.934 / 0.791 |

The Basalt column was measured on 2026-11-29 (Basalt 0.6.0, the vision 128K profile, the same
questions and tasks). On 2026-11-29 the MMLU-Pro parser was fixed to also read `**Answer:** D`,
DeepSeek's usual form (`bench/qa_accuracy.py rescore` re-extracts the saved replies): UD-Q8_K_XL
went from 486 to 490, Basalt from 495 to 501, the Qwen3.8 sets did not change.

- DeepSeek's MMLU-Pro lead over the original Qwen3.8 Q8 is significant after the fix (McNemar
  p = 0.011 for UD-Q8_K_XL, p < 0.001 for Basalt). Basalt against UD-Q8_K_XL: 24 questions
  right only on Basalt, 13 only on Strata, p = 0.099, level. GSM8K: the same 295 on both, four
  of the five misses identical.
- The answers still counted wrong without a letter are cut off at 4,096 tokens, the model
  arguing in circles with thinking off: 2 on UD-Q8_K_XL, 6 on Basalt (law, engineering).
- HumanEval+: Basalt two tasks below UD-Q8_K_XL on both test sets.

## Slovak, two graders, 2026-11-03

The earlier Slovak scores are one greedy answer per prompt and one grader. This sheet adds
two sampled answers per profile (temperature 1.0, top_p 1.0, seeds 1 and 2: the sampling
Strata's model card gives DeepSeek-V4.1, so what a client gets with the server defaults) and
two independent graders, the protocol of the
[Qwen3.8 engine comparison](../qwen3.8-flash-next/strata/NON-ENGLISH.md#strata-027-against-ik_llamacpp-2026-11-03).
Both Strata profiles ran the 256K vision launchers on Strata 0.2.7, DSpark on, thinking off;
Xolotl XQ v2 (exact routing) is its greedy set of 2026-10-23. Seven sets on one sheet, 0–100:

| Set | Grader 1 | Grader 2 | Mean |
|---|---:|---:|---:|
| UD-Q8_K_XL, greedy | 83 | 81 | **82.0** |
| UD-Q8_K_XL, seed 1 | 77 | 72 | 74.5 |
| UD-Q8_K_XL, seed 2 | 81 | 77 | 79.0 |
| IQ2_XS, greedy | 74 | 71 | 72.5 |
| IQ2_XS, seed 1 | 70 | 64 | 67.0 |
| IQ2_XS, seed 2 | 70 | 67 | 68.5 |
| Xolotl XQ v2 exact, greedy | 73 | 68 | 70.5 |

- UD-Q8_K_XL averages 78.5 over its three sets, IQ2_XS 69.3: a gap of about nine points,
  larger than the 2.5 of the single-grader sheet and larger than the spread between one
  profile's sets (5–7.5 points). Both graders rank every UD-Q8_K_XL set above every IQ2_XS set.
  IQ2_XS loses most on the idioms (3.5 points of 10: invented or wrongly explained idioms)
  and the grammar fix (2.2), about one point on the e-mail, the story, the inflection and the
  explanation; it is a point ahead on the translation.
- IQ2_XS greedy is level with Xolotl XQ v2, which is faster on decode.
- Sampling at temperature 1.0 costs both profiles 3–7.5 points against greedy.
- None of the 70 answers fixes "tri jablka" to "tri jablká"; several call "jablka" correct
  or explain "boly" with the Czech rule.
- No answer was cut off at 800 tokens and none contains Chinese characters.
- Greedy is not reproducible across starts: 8 of 10 UD-Q8_K_XL greedy answers differ from
  those of 2026-10-27, so the single greedy sets above were one sample too.

Sheet, key and grades: `logs/language-samples/sk/blind-20261103-100418{,-key,-grader1,-grader2}.md`.

## TODO

- [x] NVFP4 Basalt pack: speed, RAM placement, GSM8K, image input ([NVFP4](#nvfp4-pack-2026-12-10), 2026-12-10).
- [x] NVFP4 Basalt pack: MMLU-Pro, HumanEval+, MBPP+ and Slovak with two blind graders
      ([NVFP4 quality](#nvfp4-quality-2026-12-10), 2026-12-10).
- [x] UD-Q2_K_XL pack converted from Unsloth's GGUF: speed, placement, all quality checks; the
      default since 2026-12-11 ([UD-Q2_K_XL pack](#ud-q2_k_xl-pack-2026-12-10)).
- [x] UD-Q2_K_XL pack of the 1214 checkpoint: speed, all quality checks, image input; the default
      since 2026-12-29 ([1214](#ud-q2_k_xl-1214-pack-2026-12-29)).
- [x] Official 1214 UD-IQ1_M pack: speed against the 1214 UD-Q2_K_XL pack, +46 % prose and code decode
      ([UD-IQ1_M](#ud-iq1_m-1214-pack-2026-12-29), 2026-12-29).
- [x] 1214 UD-IQ1_M quality: level on code and GSM8K, Slovak five points lower, more MMLU-Pro answers
      cut off at 4,096 tokens ([UD-IQ1_M](#ud-iq1_m-1214-pack-2026-12-29), 2026-12-30).
- [ ] florian862-art's STQ-FullLoopCoda pack (KLD 0.1518, ~279 GiB) against UD-Q2_K_XL.

- [x] Blind-grade Basalt's Slovak sets beside the 2026-11-03 sheet (two graders, 2026-11-29).
- [ ] Apply [api-monitor-opt-in.patch](basalt/api-monitor-opt-in.patch) to Basalt and pass `API_MONITOR` through `basalt/serve.sh`.
- [ ] Uncensored Basalt pack ([Uncensored pack](#uncensored-pack)): decode and prefill with
      `compare_decode.py` / `prefill.py` against the official pack in the same session (expected
      equal); Slovak with two blind graders beside the official pack; GSM8K, MMLU-Pro and
      HumanEval+ against `ds41-basalt-0.6.0-ud-iq2xxs`; a check that image input still works.
- [ ] Basalt on Qwen3.8-Flash-Next (`Qwen3.8-FN-NVFP4-DQ6_K.basalt`) against Strata Q8.

- [ ] Finish MBPP+ for Strata UD-Q8_K_XL (`evalplus_codegen.py` resumes at task 52).
- [x] A second grader for the Strata Slovak scores: the 2026-11-03 sheet re-collected the
      answers and graded them twice ([Slovak, two graders](#slovak-two-graders-2026-11-03)).

- [ ] Build a standard (no refusal edit) XQ quant from the original checkpoint with
      Xolotl's `tools/v41` (budget ~230 GiB, mostly Q3_K experts, 128 calibration
      sequences including Slovak text) and compare its Slovak with UD-Q3_K_XL.
- [ ] Put experts on the second GPU, a Radeon AI PRO R9700 (32 GB, PCIe 4.0 x4, normally
      powered off). Build llama.cpp PR #30817 with CUDA and Vulkan together and move the
      experts of about four RAM layers to it, for example
      `-ot "blk\.(2[5-8])\.ffn_.*_exps=Vulkan0"`, keeping everything V4.1-specific
      (attention, indexer, Engram) on the RTX PRO 6000. Expected: ~14 % fewer expert bytes
      read from RAM per token, decode ~13 -> 14.5–15 tok/s; only activations cross the x4
      link during decode. Unknowns: Vulkan MoE kernel speed on RDNA4 for these quant types,
      per-layer cross-device synchronisation, and the PCIe AER errors seen from that slot.
      A DSpark drafter on the R9700 would not help: drafting was not the bottleneck, and the
      drafter needs the target's hidden states every step. Strata and Xolotl only split
      across GPUs of one vendor.
- [ ] Time the MXFP4 profile in the `performance` power profile (the power-saver runs
      were discarded), with the same prompts as UD-Q3_K_XL; its checkpoint must be
      downloaded again first.
- [ ] Run memtest86+ overnight and settle the RAM speed (4 × 64 GB non-ECC, now
      6000 MT/s); then re-time the profiles at the final speed and record them. Until then
      sha256-verify every large download.
