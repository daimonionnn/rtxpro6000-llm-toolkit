# Results

An overview of every model in the toolkit on the same machine: one RTX PRO 6000
Blackwell 96 GB and 256 GB of RAM ([hardware](README.md#hardware)). Each row links to
the details; this page only compares. How the benchmarks work: [bench/README.md](bench/README.md).

| Model | Details |
|---|---|
| Qwen3.8-Flash-Next | [qwen3.8-flash-next/docs/results.md](qwen3.8-flash-next/docs/results.md) (all profiles: speed, memory, code, Slovak), [Strata](qwen3.8-flash-next/strata/README.md) |
| DeepSeek-V4.1-Flash-1017 | [deepseek-v4.1-flash/README.md](deepseek-v4.1-flash/README.md) |
| Qwen3.6-27B, Qwen3.8-27B (dense references) | [qwen3.6-27b](qwen3.6-27b/README.md), [qwen3.8-27b](qwen3.8-27b/README.md) |

Single stream, thinking off, greedy where quality is measured. Results from different
dates used different engine versions and RAM speeds (DDR5-6667 until 2026-10-25, 6400 from 2026-10-25, 6200 since 2026-12-09,
6000 for a few hours on 2026-12-02); compare within a table.

## Recommendations

| If you want | Use | Why |
|---|---|---|
| The default (since 2026-12-29): DeepSeek quality at Qwen-like speed | [`deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k`](deepseek-v4.1-flash/README.md#ud-q2_k_xl-1214-pack-2026-12-29) | DeepSeek-V4.1-Flash-1214 (the December checkpoint) on Basalt 0.12.0, UD-Q2_K_XL pack converted from Unsloth's GGUF: 136 prose / 146 code / 98 Slovak tok/s, ~6,100 tok/s prefill at 30K and 8,100 at 111K ([0.12.0](deepseek-v4.1-flash/README.md#basalt-0120-against-0110-2027-01-01)), images, 256K (also 128K). Level with the 1017 pack within the noise (none significant): GSM8K 97.3 %, MMLU-Pro 82.7 %, HumanEval+ 0.915, MBPP+ 0.796, Slovak 71.3 against 74.2 on one sheet. Chosen to run the newer checkpoint. ~120 GiB of RAM. API request monitor always on. |
| The fastest DeepSeek (the default on trial 2026-12-30 to 2027-01-01; dropped for weaker Slovak and no felt speed-up with an agent) | [`deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k`](deepseek-v4.1-flash/README.md#ud-iq1_m-1214-pack-2026-12-29) | DeepSeek-V4.1-Flash-1214 on Basalt 0.11.0, official UD-IQ1_M pack: 199 prose / 212 code / 122 Slovak tok/s, ~6,700 tok/s prefill at 30K, images, 256K (also 128K). Level with the 1214 UD-Q2_K_XL pack on code and GSM8K (HumanEval+ 0.921, GSM8K 97.7 %), weaker in Slovak (67.2 against 72.2 on one sheet) and on MMLU-Pro (80.8 %); none significant. ~141 GiB of RAM. |
| DeepSeek-V4.1-Flash-1017, the best measured Basalt scores (the default 2026-12-11 to 12-28) | [`deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k`](deepseek-v4.1-flash/README.md#ud-q2_k_xl-pack-2026-12-10) | The same pack built from the 1017 GGUF, the same speed (137 / 149 / 99 tok/s at 500 W): best or level on every check against UD-IQ2_XXS (none significant): GSM8K 98.7 %, MMLU-Pro 83.3 %, HumanEval+ 0.909, MBPP+ 0.804, Slovak 76.8 against 74.2 on one sheet. |
| DeepSeek, fastest on English prose (the default 2026-11-29 to 12-10) | [`deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-256k`](deepseek-v4.1-flash/README.md#basalt-ud-iq2_xxs) | DeepSeek-V4.1-Flash on Basalt, official UD-IQ2_XXS pack on Basalt 0.7.2: 172 prose / 130 code / 89 Slovak tok/s from the first request, ~5,000 tok/s prefill at 30K and 6,700 at 111K, images, 256K (also 128K); Slovak level with UD-Q8_K_XL on two graders (83.0 vs 80.2), GSM8K 98.3 %, MMLU-Pro 83.5 %, HumanEval+ 0.884. ~163 GiB of RAM. API request monitor always on. |
| The fastest Qwen3.8 (since 2027-01-01) | [`qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-256k`](qwen3.8-flash-next/docs/profiles/basalt-nvfp4-dq6k.md) | Basalt 0.12.0 (level with 0.11.0), official NVFP4-DQ6_K pack (NVIDIA's NVFP4 experts, Q6_K dense) with MTP: 397 prose / 522 code / 308 Slovak tok/s, TTFT 2.5 s at 32K and 9.3 s at 128K, images, 256K (also 128K); every expert on the card, ~23 GiB of RAM, loads in 15 s. About 1.5–2× the SGLang NVFP4 decode at the same prefill. No scored quality run yet. |
| The fastest, near-full quality (the default until 2026-11-29) | [`qwen3.8-flash-next-strata-q8-vision-256k`](qwen3.8-flash-next/strata/README.md#upgrade-to-0210-2026-11-03) | Q8_0 on Strata 0.2.10 with MTP: 161 prose / 188 code / 133 Slovak tok/s, ~7,100 tok/s cold prefill up to 120K and 6,700 at 233K, image input, 256K (also 128K); GSM8K 97.0 %, MMLU-Pro 78.5 %, 457 of 542 code tests. ~37 GiB of pinned RAM. Weights deleted 2027-01-01. |
| The best answers, at a lower speed | [`deepseek-v4.1-flash-strata-ud-q8kxl-128k`](deepseek-v4.1-flash/README.md#strata-ud-q8_k_xl) | DeepSeek's own MXFP4 experts: the best Slovak measured, GSM8K 98.3 %, MMLU-Pro 81.7 %; ~29 tok/s warm, ~1,300 tok/s prefill at 30K (Strata 0.2.10), up to 512K, images. Needs ~224 GB of RAM. For coding sessions and complex tasks, not for an agent making many quick calls. |
| DeepSeek, faster and smaller | [`deepseek-v4.1-flash-strata-ist-iq2xs-128k`](deepseek-v4.1-flash/README.md#ista-daslab-iq2_xs-225-bpw) | ISTA-DASLab's official 2.25 bpw set: 40–59 tok/s, 2,118 tok/s prefill at 30K, Slovak 84 on one sheet, about nine points below UD-Q8_K_XL with two graders, up to 256K, images; ~140 GB of RAM. |
| The fastest prefill, the largest Qwen3.8 context | `qwen3.8-flash-next-sglang-nvfp4-ram-pennyroyal-512k` | 2.6 s at 32K, 9.7 s at 128K; 524K window, 831K-token KV pool, 235–254 tok/s; prefix cache survives restarts with HiCache. Depends on one person's fork and applies YaRN to every prompt. |
| Fast and conservative | `qwen3.8-flash-next-sglang-nvfp4-ram-256k` (or `-official` for no local build) | 236–260 tok/s, 262K window, plain Docker |
| Little free host RAM | `qwen3.8-flash-next-sglang-nvfp4-nvme-256k` | reads the PLE table from NVMe instead of holding ~65 GB in RAM; 214–222 tok/s, but the smallest KV pool and the slowest prefill of the SGLang profiles |
| The best Slovak among the Qwen3.8 profiles | `qwen3.8-flash-next-vllm-awq-w4a16-g32-256k` | first in three blind Slovak checks of the Qwen3.8 profiles; ~110 tok/s, 262K window |
| The fastest decode with 16-bit activations | `qwen3.8-flash-next-exllamav3-exl3-5.05bpw-256k` | 119 tok/s on prose, 216 on code; loads in under a minute. Prefill ~1.6× slower than vLLM, lower half in every Slovak check. |
| No refusals | `qwen3.8-flash-next-vllm-awq-w4a16-g32-uncensored-256k` | leoncca's uncensored AWQ g32 with a small vLLM patch; 461 of 542 code tests, the best measured, no loss against the original. One unexplained crash under the first concurrent load. |
| No refusals, 8-bit weights | [`strata-q8-abliterated-vision-128k`](qwen3.8-flash-next/strata/README.md#abliterated-q8_0) | windowsxp811203's abliterated Q8_0 on Strata: no measured loss against the original Q8_0 (code 455 vs 457 of 542, GSM8K 96.7 vs 97.0 %, MMLU-Pro 80.2 vs 78.5 %), vision works. Weights deleted 2027-01-01. |
| Qwen3.8 at 8 bits outside Strata | [`qwen3.8-flash-next-ik-q8-vision-128k`](qwen3.8-flash-next/ikllama/README.md) (ik_llama.cpp through ik-llama-toolkit, also `-mtp-` and 256K) | first of four in its blind Slovak check of Qwen3.8 setups (73 against 70 for AWQ g32), but no better on code (454 of 542); 38 tok/s, 131K window, ~105 GiB host RAM. `vllm-fp8-offload-256k` also keeps experts in RAM and decodes at ~16 tok/s. Weights deleted 2027-01-01. |
| Qwen3.8 with fewer bits on Strata | [`strata-q6-128k`](qwen3.8-flash-next/strata/README.md#strata-q6_kq8_0) | Q6_K/Q8_0 experts, 7.21 bpw; less pinned expert RAM (16 against 35 GiB) and faster generation than Q8 in the 2026-10-06 runs, but a slower first prefill; no scored quality run. |
| A dense model | `qwen3.8-27b-sglang-bf16-256k` or `qwen3.6-27b-sglang-bf16-256k` | full BF16 precision, but both solved fewer code tasks than every measured Flash-Next quantization except the abliterated NVFP4, scored 14–19 points below the default Strata Q8 and 23–28 below DeepSeek UD-Q8 in the [four-model Slovak sheet](#slovak), and decode slower (57–87 tok/s) |
| — not this one | `qwen3.8-flash-next-sglang-nvfp4-ram-official-abliterated-256k` | dealignai's abliterated NVFP4 lost 16 code tasks net against the same profile without abliteration (p = 0.02) |
| — superseded | `qwen3.8-flash-next-vllm-awq-w4a16-256k` | INT4 group 128: the largest vLLM KV pool (605K), but in the bottom two of every Slovak check; group 32 is slightly faster |

## Qwen3.8-Flash-Next

180B MoE, ~6B active, 262K native context. TTFT is cold, decode the median of
512-token answers; host RAM excludes the OS file cache. Code: EvalPlus plus tests
passed, of 542. Slovak: the nine-profile blind sheet of 2026-09-15 (one grader, sum of
ten prompts). [All columns, footnotes and the 2026-10-06 Strata Q8 / Q6 rows](qwen3.8-flash-next/docs/results.md#speed-and-capacity).

| Profile | Engine, weights | Context | TTFT 32K / 128K | Decode, tok/s | Host RAM | Code | Slovak |
|---|---|---:|---|---|---:|---:|---:|
| `strata-q8-vision-256k` (default) | Strata 0.2.10, Q8_0, MTP | 262,144 | 4.47 / 17.1 s¹ ⁵ | 161 prose, 188 code, 133 Slovak⁵ | ~38 GiB | same weights as 128K | |
| `basalt-nvfp4-dq6k-vision-256k` | Basalt 0.11.0 / 0.12.0, NVFP4 experts, Q6_K dense, MTP | 262,144 | 2.52 / 9.21 s⁶ | **397 prose, 522 code, 308 Slovak**⁶ | ~23 GiB | — | |
| `strata-q8-vision-128k` | Strata 0.2.7, Q8_0, MTP | 131,072 | 4.79 / 18.0 s¹ | 159 prose, 176 code, 122 Slovak | ~37 GiB | 457² | 64 / 66⁴ |
| `strata-q8-abliterated-vision-128k` | Strata, abliterated Q8_0 | 131,072 | — | 101 / 125 / 81² | — | 455² | 62 / 64⁴ |
| `sglang-nvfp4-ram-pennyroyal-512k` | SGLang fork, NVFP4 | **524,288** | **2.62 / 9.68 s** | 235–254 | ~65 GB | 456 | 68 |
| `sglang-nvfp4-ram-256k` | SGLang, NVFP4 | 262,144 | 2.90 / 10.7 s | 236–249 | ~65 GB | 457 | 69 |
| `sglang-nvfp4-ram-official-256k` | SGLang official image, NVFP4 | 262,144 | 2.45 / 10.4 s | 258–260 | ~65 GB | 458 | 72 |
| `sglang-nvfp4-nvme-256k` | SGLang, NVFP4, PLE from NVMe | 262,144 | 4.37 / 18.0 s | 214–222 | ~0 | 457 | 66 |
| `vllm-awq-w4a16-g32-256k` | vLLM, INT4 g32 | 262,144 | 3.36 / 12.1 s | 110 | ~115 GB | 457 | **75** |
| `vllm-awq-w4a16-g32-uncensored-256k` | vLLM, INT4 g32, uncensored | 262,144 | — | 110 | ~50 GB | **461** | 70 |
| `vllm-awq-w4a16-256k` | vLLM, INT4 g128 | 262,144 | 3.28 / 12.1 s | 102–103 | ~115 GB | 454 | 65 |
| `exllamav3-exl3-5.05bpw-256k` | ExLlamaV3, EXL3 5.05 bpw | 262,144 | 4.83 / 19.4 s | 119 prose, **216 code** | ~43 GB | 460 | 67 |
| `vllm-fp8-offload-256k` | vLLM, FP8, experts in RAM | 262,144 | 69K: 86.3 s | 15.6–16.6 | ~131 GB | — | 71³ |
| `sglang-nvfp4-ram-official-abliterated-256k` | SGLang, NVFP4, abliterated | 262,144 | — | 200–216 code, 133 prose | ~65 GB | 442 | 71 |

¹ 120K. ² Strata 0.1.41 (2026-10-14). ³ In an earlier four-profile sheet with a different
grader (AWQ g32 70 there). ⁴ Two graders on a 2026-10-14 sheet with ik_llama.cpp Q8_0
(74 / 72) and AWQ g32 (69 / 76); both Strata runs placed last there
([details](qwen3.8-flash-next/strata/README.md#full-test-against-the-original-q8_0-2026-10-14)). ⁵ 2026-11-03, Strata 0.2.10, desktop power profile `balanced`; a ~233K cold prompt read at
6,726 tok/s (34.7 s), cached in 1.3 s ([details](qwen3.8-flash-next/strata/README.md#upgrade-to-0210-2026-11-03)).
On 0.2.7 (2026-10-30): 4.96 / 18.7 s, 151 / 169 / 121 tok/s. ⁶ 2027-01-01, 500 W, two fresh starts within 1 %; decode from `bench/compare_decode.py`
(greedy, 512 tokens), so compare it with the SGLang rows loosely ([details](qwen3.8-flash-next/docs/profiles/basalt-nvfp4-dq6k.md#speed)).

## DeepSeek-V4.1-Flash-1017

552B MoE (16B active for output) with a ~190B-parameter Engram table; 128K context,
DSpark on for Strata and Basalt, warm decode means. [Details](deepseek-v4.1-flash/README.md).

| Profile | Engine, experts | Decode | Prefill, cold ~30K | Host RAM | Slovak |
|---|---|---|---:|---:|---:|
| `strata-ud-q8kxl-128k` | Strata 0.2.10, UD-Q8_K_XL (original MXFP4) | ~27–29 tok/s | ~1,310 tok/s | ~224 GB | **86.5**¹ |
| `strata-ist-iq2xs-128k` | Strata 0.2.7, ISTA-DASLab IQ2_XS 2.25 bpw | 40–59 tok/s | 2,118 tok/s | ~140 GB | 84¹ |
| `basalt-1214-ud-q2kxl-128k` (default at 256K) | Basalt 0.11.0 (0.12.0), 1214 checkpoint, Unsloth UD-Q2_K_XL (pack converted here) | **136–146 tok/s** (Slovak ~98) | **5,796 tok/s** (0.12.0: 6,103) | ~120 GiB | 71.3⁵ |
| `basalt-1214-ud-iq1m-128k` | Basalt 0.11.0, 1214 checkpoint, Unsloth UD-IQ1_M (official pack) | **199–212 tok/s** (Slovak ~122) | **6,705 tok/s** | ~141 GiB | 67.2⁶ |
| `basalt/serve.sh 1214-abl-ud-q2kxl`⁷ | Basalt 0.12.0, 1214 checkpoint, huihui-ai's abliterated UD-Q2_K_XL (pack converted here) | 126–138 tok/s (Slovak ~95) | 6,154 tok/s | ~107 GiB | 71.5⁷ |
| `basalt/serve.sh 1214-abl-mix256g`⁷ | Basalt 0.12.0, 1214 checkpoint, disillusioned's abliterated Mix-256G (DSpark and vision added here; deleted 2027-01-02) | 106–118 tok/s (Slovak ~83) | 5,415 tok/s | ~142 GiB | 74.0⁷ |
| `basalt-ud-q2kxl-128k` | Basalt 0.11.0, 1017, Unsloth UD-Q2_K_XL (pack converted here) | **137–149 tok/s** (Slovak ~99) | **5,758 tok/s** (0.7.2: 5,505) | ~120 GiB | 76.8⁴ |
| `basalt-ud-iq2xxs-128k`² | Basalt 0.7.2, Unsloth UD-IQ2_XXS | **130–172 tok/s** (Slovak ~89) | 4,985 tok/s (0.6.0: 3,830) | ~163 GiB | 83.0³ |
| `xolotl-xq-v2-128k`² | Xolotl, XQ v2 (PTQ1_0 / Q2_0 / Q3_K) | 60–68 tok/s (Slovak ~40) | 668 tok/s | 72 GiB arena | 77¹ |
| `llamacpp-ud-q3kxl-128k`² | llama.cpp PR, UD-Q3_K_XL | 12.9–13.0 tok/s | 443 tok/s | ~195 GB | 86¹ |
| `ik-mxfp4-128k`² | ik_llama.cpp, original MXFP4 | not measured | not measured | ~217 GB | 81¹ |

Profile ids drop the `deepseek-v4.1-flash-` prefix. Strata also has 256K, 512K (UD-Q8_K_XL)
and vision variants of both. ¹ One grader on the 2026-10-27/28 sheets (the 2.25 bpw set on
a second sheet with the same rubric). ² Checkpoint no longer on disk; figures as measured.
On 2026-11-28/29 Basalt and the two Strata profiles were re-timed side by side
(500 W, Strata 0.2.10): Basalt 122 / 125 / 88 tok/s prose / code / Slovak against 52 / 73 / 63
for IQ2_XS and 31 / 33 / 31 for UD-Q8_K_XL, prefill at 111K 4,616 against 2,462 and 2,166 tok/s
([Basalt UD-IQ2_XXS](deepseek-v4.1-flash/README.md#basalt-ud-iq2_xxs)). Basalt 0.7.2 (2026-12-10) adds
+44 % on prose decode and +15 to +44 % on prefill; code and Slovak decode are unchanged.
Basalt 0.11.0 (2026-12-28) reads long prompts 5–9 % faster than 0.7.2 with the same decode
([measured](deepseek-v4.1-flash/README.md#basalt-0110-against-072-2026-12-28)).
Basalt 0.12.0 (in use since 2027-01-01) reads them another 5–8 % faster, decode level ([measured](deepseek-v4.1-flash/README.md#basalt-0120-against-0110-2027-01-01)).
³ Two graders, three sets, on a 2026-11-29 sheet where UD-Q8_K_XL scores 80.2 and IQ2_XS 73.3
(different scale from ¹); the lead over UD-Q8_K_XL is one prompt, so treat the two as level
([Slovak on Basalt](deepseek-v4.1-flash/README.md#slovak-on-basalt)).
⁴ Two graders, three sets, on the nine-set 2026-12-10 sheet where UD-IQ2_XXS scores 74.2 and
NVFP4 75.8 (a different sheet from ³)
([UD-Q2_K_XL pack](deepseek-v4.1-flash/README.md#ud-q2_k_xl-pack-2026-12-10)).
⁵ Two graders, three sets, on the 2026-12-29 sheet where the 1017 UD-Q2_K_XL pack scores 74.2; the gap is
one sampled set ([1214 pack](deepseek-v4.1-flash/README.md#ud-q2_k_xl-1214-pack-2026-12-29)).
The 1017 and 1214 UD-Q2_K_XL decode and prefill figures are from one session at 500 W (2026-12-29).
The official UD-IQ2_XXS pack and its uncensored copy were deleted on 2026-12-29 (²).
The 1214 UD-IQ1_M figures come from a later session the same day (500 W), with a 1214 UD-Q2_K_XL control
run of 136 / 145 / 97 tok/s and 5,824 tok/s ([UD-IQ1_M](deepseek-v4.1-flash/README.md#ud-iq1_m-1214-pack-2026-12-29)).
⁶ Two graders, three sets, on the 2026-12-30 sheet where the 1214 UD-Q2_K_XL pack scores 72.2; it loses most on
inflection ([UD-IQ1_M](deepseek-v4.1-flash/README.md#ud-iq1_m-1214-pack-2026-12-29)).
⁷ 2027-01-02, 500 W, no profile in `scripts/`. Slovak from two graders and three sets on one sheet where the default
scores 71.8, so all three are level. GSM8K, MMLU-Pro, HumanEval and MBPP show no significant difference from the default
([abliterated 1214 packs](deepseek-v4.1-flash/README.md#abliterated-1214-packs-2027-01-02)).

On llama.cpp DeepSeek decodes about 11× slower than Qwen3.8 on Strata, bounded by reading
~5 GB of experts from dual-channel DDR5 per token; on Strata about 5× (UD-Q8_K_XL) and 3×
(2.25 bpw), which keep more experts on the GPU.

## Across models

### Slovak

Ten Slovak prompts aimed at what quantization breaks first (inflection, numeral agreement,
idioms, a grammar fix, …), greedy, scored blind by an LLM grader; a stand-in for smaller,
morphologically rich languages ([why Slovak](README.md#results)). Scores are comparable
within one sheet only.

**The one sheet with both families, two graders** (2026-10-23, `logs/language-samples/sk/blind-20261023-051943*`):

| Setup | Score /100, graders 1 / 2 |
|---|---:|
| DeepSeek-V4.1 UD-Q3_K_XL (llama.cpp) | **83 / 84.5** |
| DeepSeek-V4.1 original MXFP4 (ik_llama.cpp) | 75 / 79.5 |
| Qwen3.8-Flash-Next Q8_0 (ik_llama.cpp) | 67 / 70.5 |
| Qwen3.8-Flash-Next AWQ g32 (vLLM) | 67 / 68 |
| Qwen3.8-Flash-Next abliterated Q8_0 (Strata 0.1.44.1) | 63 / 65 |

The DeepSeek answers had about half the weighted errors. Later DeepSeek-only sheets
(one grader) placed Strata UD-Q8_K_XL level with UD-Q3_K_XL (86.5 / 86) and the
2.25 bpw set at 84; a sheet with two graders and sampled answers (2026-11-03) widened
that to 78.5 against 69.3
([DeepSeek, Slovak with two graders](deepseek-v4.1-flash/README.md#slovak-two-graders-2026-11-03)).
**The four main models on one sheet, two graders** (2026-11-04,
`logs/language-samples/sk/blind-20261104-003446*`): every model answered once greedily and
twice sampled (seeds 1 and 2) with its recommended settings, temperature 0.7 / top_p 0.8 /
top_k 20 for the Qwen models and 1.0 / 1.0 for DeepSeek, so 12 answers per prompt.
Scores are the mean of the two graders; errors are the mean count over all three answer sets.

| Setup | Greedy | Sampled, seed 1 / 2 | Mean of 3 | Errors |
|---|---:|---:|---:|---:|
| DeepSeek-V4.1 UD-Q8_K_XL (Strata) | **81.5** | 76.8 / 81.3 | **79.8** | 15 |
| Qwen3.8-Flash-Next Q8_0 (Strata, the default) | 72.5 | 67.5 / 72.5 | 70.8 | 44 |
| Qwen3.8-27B BF16 (SGLang) | 60.0 | 58.3 / 53.0 | 57.1 | 72 |
| Qwen3.6-27B BF16 (SGLang) | 54.8 | 48.0 / 54.3 | 52.3 | 75 |

Both graders put the models in the same order, and the setups do not overlap between the
first three rows; the two dense 27B models do (their sampled answers interleave), so 3.8-27B
is only slightly ahead of 3.6-27B. The dense models lose most on inflection, idioms and the
story (wrong case endings, non-words, Czech words). No setup corrects "jablka" → "jablká" in
the grammar fix reliably. The Strata answers come from 0.2.7, which gives byte-identical
logits to 0.2.10 on Qwen3.8; the 27B answers were collected for this sheet. The two graders
are the same LLM run independently, so they are not as independent as two people. A sheet
without Qwen3.6-27B the day before (`blind-20261103-223121*`) gave the same order (82.5,
71.8 and 60.8 greedy).

The Qwen3.8-only sheets are in
[qwen3.8-flash-next/docs/results.md](qwen3.8-flash-next/docs/results.md#non-english-slovak-blind-check).

### Knowledge, math and code

The same seeded questions and EvalPlus tasks for every setup, thinking off.

| | GSM8K (300) | MMLU-Pro (600) | HumanEval / + (164) | MBPP / + (378) |
|---|---:|---:|---:|---:|
| DeepSeek-V4.1 UD-Q8_K_XL, Strata 0.2.7 | 98.3 % | 81.7 % | 0.963 / 0.896 | not finished |
| DeepSeek-V4.1-1214 UD-Q2_K_XL, Basalt 0.11.0 | 97.3 % | 82.7 % | 0.970 / 0.915 | 0.934 / 0.796 |
| DeepSeek-V4.1-1214 UD-IQ1_M, Basalt 0.11.0 | 97.7 % | 80.8 % | 0.970 / 0.921 | 0.923 / 0.794 |
| DeepSeek-V4.1 UD-Q2_K_XL, Basalt 0.7.2 | **98.7 %** | 83.3 % | 0.976 / 0.909 | 0.923 / **0.804** |
| DeepSeek-V4.1 UD-IQ2_XXS, Basalt 0.6.0 | 98.3 % | **83.5 %** | 0.951 / 0.884 | 0.931 / 0.791 (0.7.2) |
| DeepSeek-V4.1 NVFP4, Basalt 0.7.2 | 97.3 % | 82.0 % | 0.963 / 0.896 | 0.926 / 0.786 |
| Qwen3.8 Q8_0, Strata 0.1.41 | 97.0 % | 78.5 % | 0.970 / 0.951 | 0.931 / 0.796 |
| Qwen3.8 abliterated Q8_0, Strata | 96.7 % | 80.2 % | 0.976 / 0.951 | 0.934 / 0.791 |
| Qwen3.8 uncensored AWQ g32, vLLM | — | — | **0.988 / 0.970** | **0.942** / 0.799 |
| Qwen3.6-27B BF16, SGLang | — | — | 0.976 / 0.927 | 0.931 / 0.778 |
| Qwen3.8-27B BF16, SGLang | — | — | 0.970 / 0.933 | 0.910 / 0.780 |

DeepSeek's MMLU-Pro lead over the original Qwen3.8 Q8_0 is significant (McNemar p = 0.011
for UD-Q8_K_XL, p < 0.001 for Basalt; MMLU-Pro re-scored on 2026-11-29 after a parser fix, see
[quality checks](deepseek-v4.1-flash/README.md#quality-checks-ud-q8_k_xl-on-strata)); Basalt and
UD-Q8_K_XL are level (p = 0.099). These short, single-function code tasks with thinking off do not
reflect published agentic coding results, where DeepSeek-V4.1-Flash-1017 leads
([README](README.md#results)). Code details and the per-task tests:
[Qwen3.8](qwen3.8-flash-next/docs/results.md#code-humaneval-and-mbpp),
[DeepSeek](deepseek-v4.1-flash/README.md#quality-checks-ud-q8_k_xl-on-strata).

## Not measured yet

- DeepSeek: MBPP+ for UD-Q8_K_XL and Basalt; GSM8K / MMLU-Pro / EvalPlus for the 2.25 bpw set;
  Qwen3.8-Flash-Next on Basalt: GSM8K / MMLU-Pro / EvalPlus / Slovak (speed measured 2027-01-01).
- Qwen3.8 Strata 0.2.7: GSM8K / MMLU-Pro / EvalPlus (the last scored runs used
  0.1.41–0.1.44.1). Its Slovak was re-checked on 2026-11-03: level with ik_llama.cpp on the
  same Q8_0 weights ([NON-ENGLISH.md](qwen3.8-flash-next/strata/NON-ENGLISH.md#strata-027-against-ik_llamacpp-2026-11-03)).
- Anything with thinking on, agentic tool use, long-context retrieval.
- [Qwen3.8-Flash-Next open items](qwen3.8-flash-next/docs/results.md#not-measured-yet).
