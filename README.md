# rtxpro6000-llm-toolkit

Launch profiles, scripts and measurements for running large language models on a
**single NVIDIA RTX PRO 6000 Blackwell 96 GB**, with SGLang, vLLM, ExLlamaV3 or
Strata — and llama.cpp, ik_llama.cpp, Xolotl, Strata's DeepSeek engine and Basalt for DeepSeek-V4.1-Flash.

> **Host RAM matters as much as the GPU.** This machine has 256 GB of RAM
> (4 × 64 GB DDR5-6200, 244 GiB usable). The Qwen3.8-Flash-Next profiles use from
> almost none to ~131 GB of it (Strata 16–38 GiB of pinned experts plus file cache,
> SGLang ~65 GB, vLLM 115–131 GB; per profile in [RESULTS.md](RESULTS.md)). The
> DeepSeek-V4.1-Flash profiles at 3–8-bit quality need nearly all of it: the model is
> 485–508 GB, the 96 GB card holds only a fraction of its experts, and 195–225 GB of
> experts live in RAM (Strata's UD-Q8_K_XL leaves about 20–35 GB for everything else).
> An RTX PRO 6000 with a typical 64 GB of RAM cannot run them: they either fail to start
> or read the experts from the SSD for every token, which is far too slow to use. The
> ~2-bit sets are smaller: Xolotl XQ v2 (152 GB) pins a 72 GiB RAM arena, and Strata with
> ISTA-DASLab's 2.25 bpw set keeps about 140 GB of RAM busy, Basalt's 285 GB UD-IQ2_XXS pack
> about 160 GiB and its 344 GB UD-Q2_K_XL pack about 120 GiB. None was tried with less RAM. See [Hardware](#hardware).

The default profile, since 2026-12-29, is **DeepSeek-V4.1-Flash-1214 on Basalt with a UD-Q2_K_XL pack**
(`deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k`), launched by `scripts/start.sh`. It runs the
December checkpoint with Unsloth's UD-Q2_K_XL experts, converted to a Basalt pack here. On Basalt 0.12.0
it does 136 prose / 146 code / 98 Slovak tok/s and ~6,100 tok/s cold prefill at 30K (8,100 at 111K),
with image input, a 262,144-token context and about 120 GiB of RAM. Speed and quality are level with
the 1017 pack within the noise: GSM8K 97.3 %, HumanEval+ 0.915, MBPP+ 0.796, and Slovak three points
lower on one blind sheet ([details](deepseek-v4.1-flash/README.md#ud-q2_k_xl-1214-pack-2026-12-29)).
The `rtx-llm.service` boot unit starts it.

Earlier defaults:
- 2026-12-30 to 2027-01-01, on trial: the official 1214 UD-IQ1_M pack (`deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k`),
  about half again as fast on decode and five points lower in Slovak. It was dropped because its Slovak
  is weaker and it did not feel noticeably faster with the Hermes agent.
- 2026-12-11 to 2026-12-28: the 1017 UD-Q2_K_XL pack (`deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k`).
- 2026-11-29 to 2026-12-10: the official UD-IQ2_XXS pack (`deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-256k`,
  24 % faster on English prose).
- Before that: Qwen3.8-Flash-Next on Strata (`qwen3.8-flash-next-strata-q8-vision-256k`).

By default every profile serves an OpenAI-compatible API on
`http://127.0.0.1:8090/v1`. Only one profile can hold the GPU at a time. The scripts in `scripts/` manage the
registered profiles, including Strata Q8/Q6 at 128K and 256K. Strata runs in
the foreground; Ctrl+C or `scripts/stop.sh` stops it. See [Strata setup](qwen3.8-flash-next/strata/README.md).

## Models

| Model | Profiles | Engines | Details |
|---|---|---|---|
| **Qwen3.8-Flash-Next** — 180B MoE, ~6B active, 262K native context | 27 | SGLang, vLLM, ExLlamaV3, ik_llama.cpp, Strata, Basalt (native) | [qwen3.8-flash-next/README.md](qwen3.8-flash-next/README.md) |
| **Qwen3.6-27B** — dense 27B, 262K context, BF16 reference | 1 | SGLang | [qwen3.6-27b/README.md](qwen3.6-27b/README.md) |
| **Qwen3.8-27B** — dense 27B, 262K context, BF16 reference | 1 | SGLang | [qwen3.8-27b/README.md](qwen3.8-27b/README.md) |
| **DeepSeek-V4.1-Flash** (1017 and 1214) — 552B MoE, 16B active for output, Engram on SSD | 38 | llama.cpp PR, ik_llama.cpp, Xolotl, Strata (native), Basalt (native) | [deepseek-v4.1-flash/README.md](deepseek-v4.1-flash/README.md) |

Each model directory has a README with its checkpoints and profiles, and one
document per profile in `docs/profiles/<profile>.md`; the Flash-Next one also has
setup, troubleshooting, the model's architecture and open TODOs. The ten Strata
Qwen3.8 profiles share [their setup and comparison](qwen3.8-flash-next/strata/README.md);
the DeepSeek ones are in [deepseek-v4.1-flash/README.md](deepseek-v4.1-flash/README.md#strata-ud-q8_k_xl).

## Results

**[RESULTS.md](RESULTS.md)** compares the models on one page: recommendations, one table
per model (speed, memory, code, Slovak) and the quality checks that ran across models. The
details are with each model: [Qwen3.8-Flash-Next](qwen3.8-flash-next/docs/results.md),
[DeepSeek-V4.1-Flash](deepseek-v4.1-flash/README.md), [Qwen3.6-27B](qwen3.6-27b/README.md),
[Qwen3.8-27B](qwen3.8-27b/README.md). In short:

- **The default: DeepSeek-V4.1-Flash-1214 on Basalt, UD-Q2_K_XL** (`deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k`,
  started by `scripts/start.sh`; also at 128K and without images): 136 prose / 146 code / 98 Slovak
  tok/s, 5,800 tok/s cold prefill at 30K, about 120 GiB of RAM. Level with the 1017 pack within the
  noise on every check ([details](deepseek-v4.1-flash/README.md#ud-q2_k_xl-1214-pack-2026-12-29)).
- **DeepSeek-V4.1-Flash-1017 on Basalt, UD-Q2_K_XL** (`deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k`, the
  default from 2026-12-11 to 2026-12-28): 137 prose / 149 code / 99 Slovak tok/s on 0.11.0. It is best or
  level on every quality check against the UD-IQ2_XXS pack, and three points ahead of 1214 on the blind
  Slovak sheet ([details](deepseek-v4.1-flash/README.md#ud-q2_k_xl-pack-2026-12-10)).
- **The fastest DeepSeek: 1214 UD-IQ1_M on Basalt** (`deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k`,
  the default on trial 2026-12-30 to 2027-01-01; also at 128K and without images): Basalt's official 260 GB pack, 199 prose / 212 code / 122 Slovak tok/s
  (+46 / +46 / +26 % against the 1214 UD-Q2_K_XL pack) and 6,700 tok/s cold prefill at 30K. All experts are
  in RAM, with hot copies on the card; about 141 GiB of RAM. It is level with UD-Q2_K_XL on code and
  GSM8K (HumanEval+ 0.921, GSM8K 97.7 %). It is weaker in Slovak (67.2 against 72.2 on one blind sheet, mostly
  inflection) and on MMLU-Pro (80.8 %), where more answers run out of tokens; none of the differences is significant
  ([details](deepseek-v4.1-flash/README.md#ud-iq1_m-1214-pack-2026-12-29)).
- **DeepSeek-V4.1-Flash on Basalt, UD-IQ2_XXS** (`deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-256k`, the
  default from 2026-11-29 to 2026-12-10; also at 128K and without images). Basalt's official UD-IQ2_XXS pack keeps
  every expert in VRAM or RAM: on Basalt 0.7.2 172 tok/s on prose, 130 on code, 89 in Slovak with
  DSpark, from the first request; 5,000 tok/s cold prefill at 30K, 6,700 at 111K. Quality level with
  Strata UD-Q8_K_XL: Slovak 83.0 against 80.2 on one sheet with two graders, GSM8K 98.3 %,
  MMLU-Pro 83.5 %, HumanEval+ 0.884. About 163 GiB of RAM; CPU on 4 P- + 16 E-cores. Its API
  request monitor is always on (see [Basalt](#basalt)). The pack was deleted on 2026-12-29 to make room;
  download it again to run this profile ([Setup](deepseek-v4.1-flash/README.md#setup-2)).
- **The fastest: Qwen3.8-Flash-Next on Basalt** (`qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-256k`, since
  2027-01-01; also at 128K and text-only). The official NVFP4-DQ6_K pack (NVIDIA's NVFP4 experts, Q6_K dense) on
  the same Basalt 0.12.0 build as DeepSeek: 397 tok/s on prose, 522 on code and 308 in Slovak with MTP, 2.5 s to
  the first token at 32K and 9.3 s at 128K, images, 256K context; every expert fits on the card, ~23 GiB of RAM,
  loads in 15 s. No scored quality run yet ([details](qwen3.8-flash-next/docs/profiles/basalt-nvfp4-dq6k.md)).
- **Qwen3.8-Flash-Next on Strata**
  (`qwen3.8-flash-next-strata-q8-vision-256k`, the default until 2026-11-29; also at 128K). Q8_0 weights,
  so close to full quality, and still fast: 151 tok/s on prose, 169 on code and 121 in
  Slovak with MTP, about 6,400 tok/s cold prefill at 32–120K and a full ~233K prompt in
  38 s, image input, 256K context. GSM8K 97.0 %, MMLU-Pro 78.5 %, HumanEval+ 0.951 (measured on Strata
  0.1.41). It needs about 37 GiB of RAM beside the card and suits agents that make
  many calls. Its Q8_0 GGUF was deleted on 2027-01-01 (download it again to run it).
- **DeepSeek-V4.1-Flash on Strata** (history: Strata froze its DeepSeek engine on 2026-11-11 and
  both checkpoints are off the disk), two profiles. `deepseek-v4.1-flash-strata-ud-q8kxl-128k`
  runs the experts as DeepSeek released them (MXFP4) and writes the best Slovak measured
  here (86.5 against 63–70 for the best Qwen3.8 setups, one grader); GSM8K 98.3 %,
  MMLU-Pro 81.7 %; ~29 tok/s, ~1,000 tok/s prefill at 30K, ~224 GB of RAM.
  `deepseek-v4.1-flash-strata-ist-iq2xs-128k` uses ISTA-DASLab's official 2.25 bpw set:
  40–59 tok/s, 2,118 tok/s prefill at 30K, Slovak 84, ~140 GB of RAM. Both decode three
  to six times slower than Qwen3.8, so they are not the everyday agent model, but suit
  coding sessions and complex, demanding tasks where the answer matters more than the
  wait. Both take images and up to 256K tokens (UD-Q8_K_XL also 512K). Published
  results favour DeepSeek on agentic coding: DeepSWE 1.1 77.0 for V4.1-Flash-1017
  ([DeepSeek, self-reported](https://kingy.ai/blog/deepseek-v4-1-flash-1017-specs-benchmarks-pricing/))
  against 58.7 for Qwen3.8-Flash-Next ([model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)),
  and [BenchLM](https://benchlm.ai/compare/deepseek-v4-1-flash-vs-qwen3-8-flash-next)'s
  coding score 61.1 against 51.8; Qwen3.8 leads there on agentic tasks overall (64.7 against
  61.7). Those runs use full-precision weights, thinking and agent harnesses; the local
  checks here use these quantizations with thinking off, and on short single-function
  HumanEval+ tasks DeepSeek scored lower (0.896 against 0.951; MBPP+ pending).
- **Slovak stands in for non-English languages.** It is a hard case: six cases, three
  genders, numeral agreement that changes the noun's case ("dve ženy", "päť žien"), verb
  aspect, and only about five million speakers, so little training data, with Czech close
  enough that weak setups drift into it. Quantization damage shows here first (wrong case
  endings, invented idioms, Czech words), so the blind Slovak check is a sensitive test
  for smaller, morphologically rich languages, European ones in particular. It says less
  about non-Latin scripts (tokenization) or agglutinative languages such as Finnish or
  Turkish, and it is small: ten prompts, a greedy answer (lately also two sampled ones)
  per setup, and LLM graders.
- **Fastest prefill and the largest Qwen3.8 context:** `qwen3.8-flash-next-sglang-nvfp4-ram-pennyroyal-512k`
  (2.6 s at 32K, 9.7 s at 128K; 524K window, 831K-token KV pool, NVFP4 weights);
  `-sglang-nvfp4-ram` for plain Docker.
- **No refusals:** `qwen3.8-flash-next-vllm-awq-w4a16-g32-uncensored-256k` — no measurable
  loss on code, a few points below g32 in Slovak; dealignai's abliterated NVFP4 lost
  code ability. `strata-q8-abliterated-vision` is the 8-bit option on Strata.
- **Dense Qwen3.6-27B and Qwen3.8-27B at BF16** trail Flash-Next on code and
  clearly in Slovak (57 and 52 of 100 against 71 for the default Strata Q8 and 80 for
  DeepSeek UD-Q8, one sheet, two graders, 2026-11-04); 3.8 is at most a small step over 3.6.

### Strata

[Strata](https://github.com/Niko1221/Strata) serves both main models from one checkout
(0.2.10): Qwen3.8-Flash-Next with its Qwen engine and DeepSeek-V4.1-Flash with its own
DeepSeek engine (`strata-dsv41`). Strata dropped DeepSeek on 2026-11-11 (its engine stays frozen
at 0.1.59; DeepSeek moved on in Basalt), while the Qwen side is at 0.2.29 (2026-12-08) with new
engines, DFlash2 drafting and Qwen4; updating the Qwen3.8 profiles is a TODO. Both take images: Qwen3.8 through a GPU encoder with the
BF16 mmproj (up to 4,096 image tokens), DeepSeek through the engine's own BF16 vision
tower. Setup, profiles and measurements: [Qwen3.8 on Strata](qwen3.8-flash-next/strata/README.md),
[DeepSeek on Strata](deepseek-v4.1-flash/README.md#strata-ud-q8_k_xl).

### Basalt

[Basalt](https://github.com/jesdga95/basalt) is a Strata fork for Blackwell cards with its own
DeepSeek-V4.1 engine; it reads one `.basalt` file per model. It serves the default profile with a
UD-Q2_K_XL pack of the 1214 checkpoint converted here from Unsloth's GGUF (0.11.0: 136 prose / 146 code / 98 Slovak tok/s,
[1214 pack](deepseek-v4.1-flash/README.md#ud-q2_k_xl-1214-pack-2026-12-29); the 1017 pack runs at the same speed); the official UD-IQ2_XXS
pack is the fastest on English prose (172 prose / 130 code / 89 Slovak tok/s; 0.6.0 was already
about twice the 2-bit Strata profile and four times UD-Q8_K_XL).
Its web page at `http://HOST:8090/` shows decode and prefill rates, expert placement, the GPU,
CPU and RAM; it has no chat (use the toolkit's chat UI). Its API request monitor
(`/api-monitor`, the last 100 prompts and answers) is always on and readable from the LAN;
[a patch](deepseek-v4.1-flash/basalt/api-monitor-opt-in.patch) makes it opt-in but is not applied yet. It is built in `vendor-basalt-0.12.0/` (git-ignored; since 2027-01-01, DeepSeek prompts 5–8 % faster than 0.11.0, [measured](deepseek-v4.1-flash/README.md#basalt-0120-against-0110-2027-01-01); 0.11.0 stays in `vendor-basalt-0.11.0/` and 0.6.0 in `vendor-basalt/`). Setup and
measurements: [DeepSeek on Basalt](deepseek-v4.1-flash/README.md#basalt-ud-iq2_xxs). An
uncensored copy of the pack (refusal direction removed, not yet measured here; deleted here on 2026-12-29
together with the official UD-IQ2_XXS pack, so both need downloading again) has its own four
profiles, `deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-*`
([uncensored pack](deepseek-v4.1-flash/README.md#uncensored-pack)). The official NVFP4 pack
(`deepseek-v4.1-flash-basalt-nvfp4-*`, 428 GB) runs too, but at 60–73 tok/s: its 283 GiB of
experts fit beside the GPU only with ~230 GiB of RAM free, and GSM8K, MMLU-Pro, HumanEval+ and
blind-graded Slovak showed no significant gain
([NVFP4 pack](deepseek-v4.1-flash/README.md#nvfp4-pack-2026-12-10); the pack is deleted here).

## Scripts

| Script | Does |
|---|---|
| `scripts/start.sh` | Start the default profile: DeepSeek-V4.1-Flash on Basalt, 1214 UD-Q2_K_XL vision 256K (`deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k`) |
| `scripts/start-<model>-<engine>-<variant>-<context>k.sh` | Start one profile with its labelled default context (listed below) |
| `scripts/stop.sh` | Stop the running registered profile (`--rm` also removes a Docker container) |
| `scripts/status.sh` | Which registered profile is running, from which directory, with which checkpoint, context and KV cache |
| `scripts/start-ui.sh` / `scripts/stop-ui.sh` | Chat UI in the background on http://127.0.0.1:5173/ |

Current profiles:

Context suffixes use 1K = 1,024 tokens: `-128k` = 131,072, `-256k` = 262,144,
and `-512k` = 524,288 tokens. They describe the launch defaults; explicit
`CTX`, `CONTEXT_LENGTH` or Strata `--context` overrides still apply.

| Launch script or command | Profile |
|---|---|
| `start-qwen3.8-flash-next-sglang-nvfp4-nvme-256k.sh` | SGLang, local Docker image, NVFP4, PLE table streamed from NVMe |
| `start-qwen3.8-flash-next-sglang-nvfp4-ram-256k.sh` | SGLang, local Docker image, NVFP4, PLE table in RAM |
| `start-qwen3.8-flash-next-sglang-nvfp4-ram-official-256k.sh` | SGLang, official lmsysorg image, NVFP4, PLE table in RAM |
| `start-qwen3.8-flash-next-sglang-nvfp4-ram-official-abliterated-256k.sh` | the same launcher with dealignai's abliterated NVFP4 |
| `start-qwen3.8-flash-next-sglang-nvfp4-ram-pennyroyal-512k.sh` | SGLang pennyroyal fork (native), NVFP4, PLE table in RAM, 524K context |
| `start-qwen3.8-flash-next-sglang-nvfp4-ram-pennyroyal-hicache-512k.sh` | the same with HiCache/NIXL prefix persistence |
| `start-qwen3.8-flash-next-vllm-awq-w4a16-256k.sh` | vLLM, official image, AWQ W4A16, PLE table in RAM |
| `start-qwen3.8-flash-next-vllm-awq-w4a16-g32-256k.sh` | vLLM, official image, AWQ W4A16 group 32, PLE table in RAM |
| `start-qwen3.8-flash-next-vllm-awq-w4a16-g32-uncensored-256k.sh` | vLLM, official image + FP8 PLE patch, leoncca's uncensored AWQ W4A16 group 32 |
| `start-qwen3.8-flash-next-exllamav3-exl3-5.05bpw-256k.sh` | ExLlamaV3 via TabbyAPI, EXL3 5.05 bpw, n-gram table in RAM, MTP |
| `start-qwen3.8-flash-next-vllm-fp8-offload-256k.sh` | vLLM, official image, official FP8, 50 GiB of experts and the PLE table in RAM |
| [start-qwen3.8-flash-next-basalt-nvfp4-dq6k-128k.sh](scripts/start-qwen3.8-flash-next-basalt-nvfp4-dq6k-128k.sh) | Basalt 0.12.0, official NVFP4-DQ6_K pack, MTP, 128K context |
| [start-qwen3.8-flash-next-basalt-nvfp4-dq6k-256k.sh](scripts/start-qwen3.8-flash-next-basalt-nvfp4-dq6k-256k.sh) | Basalt 0.12.0, official NVFP4-DQ6_K pack, MTP, 256K context |
| [start-qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-128k.sh](scripts/start-qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-128k.sh) | Basalt 0.12.0, official NVFP4-DQ6_K pack, MTP, image input, 128K context |
| [start-qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-256k.sh](scripts/start-qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-256k.sh) | Basalt 0.12.0, official NVFP4-DQ6_K pack, MTP, image input, 256K context |
| [start-qwen3.8-flash-next-strata-q8-128k.sh](scripts/start-qwen3.8-flash-next-strata-q8-128k.sh) | Strata Q8_0, native engine, MTP, 128K context; foreground |
| [start-qwen3.8-flash-next-strata-q6-128k.sh](scripts/start-qwen3.8-flash-next-strata-q6-128k.sh) | Strata Q6_K/Q8_0, MTP, 128K context; foreground |
| [start-qwen3.8-flash-next-strata-q8-256k.sh](scripts/start-qwen3.8-flash-next-strata-q8-256k.sh) | Strata Q8_0, MTP, 256K context; foreground |
| [start-qwen3.8-flash-next-strata-q6-256k.sh](scripts/start-qwen3.8-flash-next-strata-q6-256k.sh) | Strata Q6_K/Q8_0, MTP, 256K context; foreground |
| [start-qwen3.8-flash-next-strata-q8-vision-128k.sh](scripts/start-qwen3.8-flash-next-strata-q8-vision-128k.sh) | Strata Q8, BF16 GPU vision, MTP, 128K context; foreground |
| [start-qwen3.8-flash-next-strata-q8-vision-256k.sh](scripts/start-qwen3.8-flash-next-strata-q8-vision-256k.sh) | Strata Q8, BF16 GPU vision, MTP, 256K context; foreground |
| [start-qwen3.8-flash-next-strata-q6-vision-128k.sh](scripts/start-qwen3.8-flash-next-strata-q6-vision-128k.sh) | Strata Q6, BF16 GPU vision, MTP, 128K context; foreground |
| [start-qwen3.8-flash-next-strata-q6-vision-256k.sh](scripts/start-qwen3.8-flash-next-strata-q6-vision-256k.sh) | Strata Q6, BF16 GPU vision, MTP, 256K context; foreground |
| [start-qwen3.8-flash-next-strata-q8-abliterated-128k.sh](scripts/start-qwen3.8-flash-next-strata-q8-abliterated-128k.sh) | Strata, abliterated Q8_0 (windowsxp811203), MTP, 128K context; foreground |
| [start-qwen3.8-flash-next-strata-q8-abliterated-vision-128k.sh](scripts/start-qwen3.8-flash-next-strata-q8-abliterated-vision-128k.sh) | Strata, abliterated Q8_0, BF16 GPU vision, MTP, 128K context; foreground |
| `start-qwen3.6-27b-sglang-bf16-256k.sh` | Qwen3.6-27B · SGLang, official image, BF16, NEXTN speculation |
| `start-qwen3.8-27b-sglang-bf16-256k.sh` | Qwen3.8-27B · SGLang, official image, BF16, NEXTN speculation |
| [start-deepseek-v4.1-flash-llamacpp-ud-q3kxl-128k.sh](scripts/start-deepseek-v4.1-flash-llamacpp-ud-q3kxl-128k.sh) | DeepSeek-V4.1-Flash-1017 · llama.cpp PR #30817, Unsloth UD-Q3_K_XL; background, `HOST=0.0.0.0` for LAN (**checkpoint not on disk**; download it again to run) |
| [start-deepseek-v4.1-flash-ik-mxfp4-128k.sh](scripts/start-deepseek-v4.1-flash-ik-mxfp4-128k.sh) | DeepSeek-V4.1-Flash-1017 · ik_llama.cpp, original MXFP4 experts; background, `HOST=0.0.0.0` for LAN (**checkpoint not on disk**; download it again to run) |
| [start-deepseek-v4.1-flash-xolotl-xq-v2-128k.sh](scripts/start-deepseek-v4.1-flash-xolotl-xq-v2-128k.sh) | DeepSeek-V4.1-Flash-1017 · Xolotl engine, IndrasMirror XQ v2, exact routing; background, `HOST=0.0.0.0` for LAN (**checkpoint not on disk**; download it again to run) |
| [start-deepseek-v4.1-flash-xolotl-xq-v2-vision-128k.sh](scripts/start-deepseek-v4.1-flash-xolotl-xq-v2-vision-128k.sh) | DeepSeek-V4.1-Flash-1017 · Xolotl engine, IndrasMirror XQ v2, exact routing, image input; background, `HOST=0.0.0.0` for LAN (**checkpoint not on disk**) |
| [start-deepseek-v4.1-flash-strata-ud-q8kxl-128k.sh](scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-128k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL, DSpark, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-strata-ud-q8kxl-256k.sh](scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-256k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL, DSpark, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-strata-ud-q8kxl-512k.sh](scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-512k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL, DSpark, 512K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-strata-ud-q8kxl-vision-128k.sh](scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-vision-128k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL, DSpark, image input, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-strata-ud-q8kxl-vision-256k.sh](scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-vision-256k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL, DSpark, image input, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-strata-ud-q8kxl-vision-512k.sh](scripts/start-deepseek-v4.1-flash-strata-ud-q8kxl-vision-512k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL, DSpark, image input, 512K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-strata-ist-iq2xs-128k.sh](scripts/start-deepseek-v4.1-flash-strata-ist-iq2xs-128k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, ISTA-DASLab IQ2_XS 2.25 bpw, DSpark, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-strata-ist-iq2xs-256k.sh](scripts/start-deepseek-v4.1-flash-strata-ist-iq2xs-256k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, ISTA-DASLab IQ2_XS 2.25 bpw, DSpark, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-strata-ist-iq2xs-vision-128k.sh](scripts/start-deepseek-v4.1-flash-strata-ist-iq2xs-vision-128k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, ISTA-DASLab IQ2_XS 2.25 bpw, DSpark, image input, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-strata-ist-iq2xs-vision-256k.sh](scripts/start-deepseek-v4.1-flash-strata-ist-iq2xs-vision-256k.sh) | DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, ISTA-DASLab IQ2_XS 2.25 bpw, DSpark, image input, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-ud-iq2xxs-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-ud-iq2xxs-128k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, official UD-IQ2_XXS pack, DSpark, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-ud-iq2xxs-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-ud-iq2xxs-256k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, official UD-IQ2_XXS pack, DSpark, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-128k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, official UD-IQ2_XXS pack, DSpark, image input, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-256k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, official UD-IQ2_XXS pack, DSpark, image input, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-ud-q2kxl-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-ud-q2kxl-128k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF, DSpark, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-ud-q2kxl-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-ud-q2kxl-256k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF, DSpark, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-ud-q2kxl-vision-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-ud-q2kxl-vision-128k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF, DSpark, image input, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF, DSpark, image input, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-128k.sh) | DeepSeek-V4.1-Flash-1214 · Basalt, UD-Q2_K_XL pack of the 1214 checkpoint converted from Unsloth's GGUF, DSpark, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-256k.sh) | DeepSeek-V4.1-Flash-1214 · Basalt, UD-Q2_K_XL pack of the 1214 checkpoint converted from Unsloth's GGUF, DSpark, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-128k.sh) | DeepSeek-V4.1-Flash-1214 · Basalt, UD-Q2_K_XL pack of the 1214 checkpoint converted from Unsloth's GGUF, DSpark, image input, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k.sh) | DeepSeek-V4.1-Flash-1214 · Basalt, UD-Q2_K_XL pack of the 1214 checkpoint converted from Unsloth's GGUF, DSpark, image input, 256K (the default); background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-1214-ud-iq1m-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-1214-ud-iq1m-128k.sh) | DeepSeek-V4.1-Flash-1214 · Basalt, official UD-IQ1_M pack, DSpark, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-1214-ud-iq1m-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-1214-ud-iq1m-256k.sh) | DeepSeek-V4.1-Flash-1214 · Basalt, official UD-IQ1_M pack, DSpark, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-128k.sh) | DeepSeek-V4.1-Flash-1214 · Basalt, official UD-IQ1_M pack, DSpark, image input, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k.sh) | DeepSeek-V4.1-Flash-1214 · Basalt, official UD-IQ1_M pack, DSpark, image input, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-nvfp4-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-nvfp4-128k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, official NVFP4 pack (about the release's own 4-bit experts), DSpark, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-nvfp4-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-nvfp4-256k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, official NVFP4 pack (about the release's own 4-bit experts), DSpark, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-nvfp4-vision-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-nvfp4-vision-128k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, official NVFP4 pack (about the release's own 4-bit experts), DSpark, image input, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-nvfp4-vision-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-nvfp4-vision-256k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, official NVFP4 pack (about the release's own 4-bit experts), DSpark, image input, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-128k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, uncensored UD-IQ2_XXS pack (refusal-direction edit), DSpark, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-256k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, uncensored UD-IQ2_XXS pack (refusal-direction edit), DSpark, 256K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-vision-128k.sh](scripts/start-deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-vision-128k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, uncensored UD-IQ2_XXS pack (refusal-direction edit), DSpark, image input, 128K; background, `HOST=0.0.0.0` for LAN |
| [start-deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-vision-256k.sh](scripts/start-deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-vision-256k.sh) | DeepSeek-V4.1-Flash-1017 · Basalt, uncensored UD-IQ2_XXS pack (refusal-direction edit), DSpark, image input, 256K; background, `HOST=0.0.0.0` for LAN |

```bash
scripts/start.sh                     # the default profile, on 0.0.0.0 (LAN)
scripts/start.sh --host 127.0.0.1    # the same, local only
scripts/status.sh
scripts/stop.sh
```

### Start the default model at boot

The workstation uses the user service
[rtx-llm.service](common/systemd/rtx-llm.service), which calls
`scripts/start.sh --host 0.0.0.0` (since 2026-10-21 also the script's own default). It starts the
default profile, DeepSeek-V4.1-Flash-1214 on Basalt (UD-Q2_K_XL, vision, 256K), on port 8090,
accessible locally and from the LAN. Since 2026-11-29 the unit is `Type=oneshot` with
`RemainAfterExit=yes` and `scripts/stop.sh` as `ExecStop`, because the Basalt launcher returns
once its server is loaded; `TimeoutStartSec=1800` covers a cold read of the 344 GB pack.
On this workstation the LAN API URL is `http://192.168.1.101:8090/v1`.
User lingering starts the service at boot without
requiring an interactive login. The former `ik-llama-server.service` is disabled.

To install on a checkout at `~/development/rtxpro6000-llm-toolkit`, after
preparing Strata and the vision encoder:

```bash
mkdir -p ~/.config/systemd/user
ln -s "$PWD/common/systemd/rtx-llm.service" ~/.config/systemd/user/rtx-llm.service
# renamed from strata-server.service on 2026-12-05; on an older install:
# systemctl --user disable --now strata-server.service; rm ~/.config/systemd/user/strata-server.service
systemctl --user disable --now ik-llama-server.service
scripts/stop.sh
loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now rtx-llm.service
```

If the checkout is elsewhere, adjust the unit's `WorkingDirectory` and
`ExecStart`. Manage the service and inspect startup logs with:

```bash
systemctl --user status rtx-llm.service
journalctl --user -u rtx-llm.service -f
systemctl --user restart rtx-llm.service
```

Before switching to another profile, stop the service with
`systemctl --user stop rtx-llm.service`, then run the desired launcher.
Use `systemctl --user disable --now rtx-llm.service` to turn off boot
startup. The unit restarts on failure; an explicit service stop stays stopped.

To boot another profile, set `Environment=DEFAULT_PROFILE=<profile id>` in a drop-in
(`systemctl --user edit rtx-llm.service`) instead of editing the unit. A foreground
profile (the Qwen3.8 Strata ones, e.g. the former default) also needs `Type=simple`,
`RemainAfterExit=no` and an empty `ExecStop=` in that drop-in.

The `start-*.sh` scripts call the profile launcher and refuse to start while
another registered profile is running. Docker and SGLang launchers set
`MODEL_DIR` to the checkpoint under `models/`. Apart from the Strata Qwen launchers they
take no options: `--host` and `--port` given to a `start-*.sh` script become `HOST` and
`PORT`, anything else is ignored with a warning. Launcher variables can be
overridden from the environment, e.g.
`CHUNKED=8192 scripts/start-qwen3.8-flash-next-sglang-nvfp4-ram-256k.sh`.

Run Strata after preparing the engine and model pack. Its shell wrappers pass
`--port`, `--model`, `--context`, `--prefill` and other options to the Python
launcher. Direct launches default to localhost port 8090; `--host 0.0.0.0`
enables LAN access. The boot service uses this option. Context is 131,072 tokens, or 262,144 tokens
for the `-256k` wrappers. `scripts/status.sh` and `scripts/stop.sh` also manage
Strata started directly through its Python launchers; runtime state lives in
`logs/strata-server.json`.

Docker profiles run as the container `rtxpro6000-llm` with `--restart
unless-stopped`: a server left running comes back after a reboot and takes most of
the VRAM. One stopped with `scripts/stop.sh` stays stopped.

> **Note:** reasoning models here have thinking **on by default**. With a small
> `max_tokens` the whole budget can go to `reasoning_content` and leave `content`
> empty; send `"chat_template_kwargs": {"enable_thinking": false}` for plain answers.

### Chat UI

```bash
scripts/start-ui.sh          # http://127.0.0.1:5173
```

Shows time-to-first-token, decode and prefill speed and token counts for every
turn, and works with any profile. See [ui/README.md](ui/README.md).

### Benchmarks

`bench/compare_decode.py` measures sequential decode on prose, code and Slovak
prompts. `bench/prefill.py` measures prefill (cold and prefix-cached), `bench/evalplus_*`
scores code ability (HumanEval+ / MBPP+) in a sandbox, and
`bench/language_samples.py` compares non-English output between profiles blind.
See [bench/README.md](bench/README.md).

## Layout

```
.
├── README.md
├── RESULTS.md                    the models compared: recommendations, one table per model
├── scripts/                      start-<profile>-<context>k.sh, start.sh, stop.sh, status.sh, UI scripts
│   └── _lib.sh                   the profile registry (PROFILES) shared by the scripts
├── common/                       stop-docker.sh, shared by every Docker profile
├── qwen3.8-flash-next/           one directory per model
│   ├── README.md
│   ├── docs/                     model.md, setup, troubleshooting, profiles/<profile>.md
│   ├── quant_info.py
│   ├── sglang/<variant>/         launcher + stop per profile
│   ├── vllm/<variant>/
│   ├── exllamav3/<variant>/
│   └── strata/                  Q8/Q6 Python launchers, historical 0.1.39 patches, comparison
├── qwen3.6-27b/                  README.md, docs/profiles/, sglang/bf16/
├── qwen3.8-27b/                  README.md, docs/profiles/, sglang/bf16/
├── deepseek-v4.1-flash/          README.md, native/ (launcher, stop, expert mlock helper), xolotl/ (XQ launcher, vision variant, encoder patch), strata/ (UD-Q8_K_XL launcher), basalt/ (UD-IQ2_XXS, UD-Q2_K_XL 1017 and 1214, NVFP4 and uncensored packs)
├── bench/                        decode, prefill, EvalPlus, language samples — any engine
├── ui/                           README.md, local chat UI
├── models/                       checkpoints (not tracked)
└── logs/                         build and serve logs (not tracked)
```

## Adding a model or profile

1. Put the launcher in `<model>/<engine>/<variant>/`, with a `stop.sh` — for a
   Docker profile a two-line wrapper around `common/stop-docker.sh`. Run the
   container as `rtxpro6000-llm` with the label
   `rtxpro6000-llm.profile=<model>-<engine>-<variant>` so `status.sh` and `stop.sh`
   recognise it.
2. Add a line to `PROFILES` in `scripts/_lib.sh`: id, directory, launcher,
   checkpoint directory under `models/`, description, default context in tokens.
   The id is `<model>-<engine>-<variant>-<context>k`, the context in units of 1,024
   tokens (`-128k`, `-256k`, `-512k`); the same server at another context is another
   profile.
3. Add `scripts/start-<id>.sh`: source `_lib.sh` and call `start_profile <id>`.
   `profile_field <id> script` resolves the wrapper filename.
4. Document it in `<model>/docs/profiles/<engine>-<variant>.md`, add a row to the
   model's README, its detailed measurements to the model's README or `docs/`, and a
   row to its table in `RESULTS.md`.

## Hardware

- **NVIDIA RTX PRO 6000 Blackwell Workstation**, 96 GB, SM120 (compute capability
  12.0), on PCIe 5.0 x16. From 2026-12-04 to 2026-12-09 it linked at x8 while a second Radeon
  AI PRO R9700 shared the CPU's PCIe 5.0 lanes, which cost Basalt DeepSeek about a third of its
  prefill and 5–13 % of decode ([measured](deepseek-v4.1-flash/README.md#pcie-x8-against-x16-2026-12-04)).
  Keep the CPU slots for the RTX alone. The Server and Max-Q editions have the same memory and architecture.
- 256 GB RAM: 4 × 64 GB non-ECC DDR5 (Corsair CMH128GX5M2B6400C42) at 6200 MT/s
  since 2026-12-09 (6400 MT/s at 1.40 V from 2026-12-02, 1.35 V before, raised for stability after a
  crash under full load; 6667 MT/s until 2026-10-27; 244 GiB usable). Basalt runs at the same speed
  at 6000, 6200 and 6400 within the spread ([measured](deepseek-v4.1-flash/README.md#ram-speed-6000-against-6400-mts)). The
  DeepSeek-V4.1-Flash profiles need 195–225 GB of it for experts (llama.cpp UD-Q3_K_XL
  locks 195 GB, ik_llama.cpp MXFP4 217 GB, Strata UD-Q8_K_XL sizes a 224 GB RAM store;
  Xolotl XQ v2 pins a 72 GiB arena and reads the 203 GB Engram from the SSD; Strata with the
  ISTA-DASLab 2.25 bpw set uses about 140 GB, Basalt UD-IQ2_XXS about 160 GiB, UD-Q2_K_XL about 120 GiB). With 64 GB
  of RAM none of them is usable. The Qwen3.8-Flash-Next profiles need less (see
  "Host RAM" in [RESULTS.md](RESULTS.md); several run with 64 GB).
- Checkpoints on NVMe; DeepSeek reads its Engram table from the SSD for every token
- An AMD Radeon AI PRO R9700 32 GB in the same machine. It is not used: CUDA and
  ROCm cannot share one tensor-parallel group. Its ROCm install does affect native
  (non-Docker) builds — see the Qwen3.8-Flash-Next troubleshooting notes.
- Driver 610.57.04, kernel 7.0.0-31, Docker 29.5.3, CUDA 13.3 and 13.4 toolkits

## License

Apache License 2.0 — see [LICENSE](LICENSE).

`qwen3.8-flash-next/sglang/build-local-image/` is a vendored copy of the
yepapa-nest recipe, also Apache-2.0, with its own `LICENSE` and the changes listed
in its `UPSTREAM.md`. Software fetched at build time — SGLang and vLLM images, the
pennyroyal fork, NIXL, Strata — and the model checkpoints are not part of this repository
and keep their own licenses.
