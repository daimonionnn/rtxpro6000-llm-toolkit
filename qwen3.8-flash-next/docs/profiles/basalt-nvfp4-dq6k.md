# Basalt, official NVFP4-DQ6_K pack

Profiles `basalt-nvfp4-dq6k-{128k,256k}` and `basalt-nvfp4-dq6k-vision-{128k,256k}`, directory
`qwen3.8-flash-next/basalt/`, started with
`scripts/start-qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-256k.sh` (or the 128K / text-only wrappers).
The server advertises the full profile id, e.g. `qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-256k`, and answers
requests that name another model. Measured 2027-01-01.

[Basalt](https://github.com/jesdga95/basalt) 0.12.0 (since 2027-01-01; first measured on 0.11.0) is the engine the
DeepSeek-V4.1-Flash default already runs on (`vendor-basalt-0.12.0`, built as in the [DeepSeek README](../../../deepseek-v4.1-flash/README.md)); no separate build.

## Pack

[`jesdga/Qwen3.8-Flash-Next-Basalt`](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) @ `b6a69448`,
file `Qwen3.8-FN-NVFP4-DQ6_K.basalt`, 131,681,979,197 bytes, sha256
`177f9b70c63ecd7efd17fc705ad85a8c8253d59e4f04dd10a001b556d15fad33`, in `models/Qwen3.8-Flash-Next-Basalt/`:

```sh
mkdir -p models/Qwen3.8-Flash-Next-Basalt && cd models/Qwen3.8-Flash-Next-Basalt
curl -L -C - -o Qwen3.8-FN-NVFP4-DQ6_K.basalt \
  https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/b6a694483e1b7b5608b573830874ebaac1134359/Qwen3.8-FN-NVFP4-DQ6_K.basalt
```

| Part | This pack | SGLang NVFP4 profiles (RadixArk checkpoint) |
|---|---|---|
| Routed experts | NVIDIA's NVFP4 codes and scales, bit for bit, 4.5 bits | NVFP4, 4.5 bits |
| Expert activations in decode | 8-bit (q8_1) | FP4 (W4A4) |
| Dense projections (attention, GDN) | Q6_K, quantized once from BF16 | BF16 |
| Head and embedding | Q8_0 | BF16 |
| KV cache | fp16 (the launcher's default) | FP8 or BF16 |
| Drafter | self-distilled MTP layer | native MTP |

Basalt's own gate against a llama.cpp BF16 reference (wikitext, 100 chunks): KLD 0.0624, same top-1 91.65 %. The
Q6_K dense projections are its one measurable rounding (about 0.006 KLD). The `NVFP4-DQ8` pack (132.4 GB, Q8_0 dense)
removes most of it and is about 7 % slower on prose per the pack's README; not downloaded. No scored quality run
(GSM8K, MMLU-Pro, EvalPlus, Slovak) here yet.

## Where it lives

| | Size | Where |
|---|---:|---|
| Dense weights and experts | 67.8 GiB | VRAM (every expert fits) |
| Rest of the pack (PLE rows, RAM expert copy) | 23.0 GiB | pinned RAM |
| KV at start, 256K, fp16 | 0.3 GiB, elastic up to 6.9 GiB | VRAM |
| VRAM in use after load | ~70.9 GB, ~74 GB after the runs | |

Loads in 15 s from a warm page cache.

## Speed

RTX PRO 6000 at 500 W, desktop power profile `balanced`, vision 256K, two fresh starts (a and b).
`bench/compare_decode.py` (greedy, 512 tokens, three repeats, median) and `bench/prefill.py 4096 32768 131072`.
Logs: `logs/basalt-comparison/basalt-0.11.0-qwen38-nvfp4-dq6k-vision-256k-0101-500w-{a,b}.txt`.

| | Run a | Run b |
|---|---:|---:|
| Prose, tok/s | 398 | 397 |
| Code, tok/s | 523 | 522 |
| Slovak, tok/s | 309 | 308 |
| Cold prefill 4K / 32K / 128K, tok/s | 10,317 / 12,653 / 13,835 | 10,283 / 12,486 / 13,680 |
| TTFT 4K / 32K / 128K | 0.39 / 2.52 / 9.21 s | 0.39 / 2.55 / 9.32 s |
| Cached prefix, 128K | 0.04 s | 0.04 s |
| GPU mean in decode | 464 W | 475 W |

Basalt 0.12.0 on the same evening, same settings (logs `basalt-0.12.0-qwen38-nvfp4-dq6k-vision-256k-0101-500w-{a,b}.txt`):
level with 0.11.0.

| | 0.12.0 run a | 0.12.0 run b |
|---|---:|---:|
| Prose / code / Slovak, tok/s | 399 / 523 / 311 | 397 / 522 / 310 |
| Cold prefill 4K / 32K / 128K, tok/s | 9,884 / 12,544 / 13,884 | 9,614 / 12,347 / 13,715 |
| TTFT 4K / 32K / 128K | 0.41 / 2.54 / 9.18 s | 0.42 / 2.58 / 9.29 s |
| Load | 16 s | 15 s |

MTP acceptance in the server log: 78 % on code, 67 % on prose, 59 % on Slovak. The SGLang NVFP4 profiles measured
200–260 tok/s and TTFT 2.45–2.9 / 9.7–10.7 s at 32K / 128K in 2026-09 (their checkpoint is no longer on disk, so no
same-day rerun); that decode figure came from each profile's own warm runs, not from `compare_decode.py`, so compare
the decode columns loosely. Against the DeepSeek default (136 / 146 / 98 tok/s) it is about 3× faster.

Vision smoke (`bench/vision_smoke.py`, `bench/fixtures/vision-a.png`): code 8426, red square, blue circle, green
triangle; correct.

## Settings

`serve.sh` writes a Basalt config (`logs/<profile>-config.json`) and starts `bin/basalt serve` in its own systemd
scope, pinned to CPUs 0-3,8-23 with 19 pool workers as on DeepSeek. Environment: `CTX` (131072 / 262144), `KV`
(`fp16` default, `int8`, `k8v4`, `nvfp4`), `SPEC` (MTP window, default 8, `0` off), `CPUSET`, `POOL_WORKERS`,
`EXTRA_ARGS`, `HOST`, `PORT`, `MODEL_DIR`, `BASALT_DIR`. `stop.sh` (or `scripts/stop.sh`) stops it.
