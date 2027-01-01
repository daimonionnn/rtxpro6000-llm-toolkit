# Shared by the scripts in this directory; source it, do not run it.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER=rtxpro6000-llm   # every Docker profile runs as this one container
NATIVE_PIDFILE="$ROOT/qwen3.8-flash-next/sglang/nvfp4-ram-pennyroyal/server.pid"
DEEPSEEK_DIR="$ROOT/deepseek-v4.1-flash/native"
IKLLAMA_DIR="$ROOT/qwen3.8-flash-next/ikllama"
QWEN_BASALT_DIR="$ROOT/qwen3.8-flash-next/basalt"
STRATA_LIFECYCLE="$ROOT/qwen3.8-flash-next/strata/lifecycle.py"

# Registry: id | directory | launcher | checkpoint (under models/) | description | default context.
# Profile ids are <model>-<engine>-<checkpoint/placement>-<context>k (1K = 1,024 tokens, the
# default context below); the directory is <model>/<engine>/<checkpoint/placement> (Strata
# variants share one directory). A new profile needs a line here and a scripts/start-<id>.sh
# wrapper.
PROFILES=(
  "qwen3.8-flash-next-strata-q8-128k|qwen3.8-flash-next/strata|run_q8_128k.py|Qwen3.8-Flash-Next-Q8_0-GGUF|Qwen3.8-Flash-Next · Strata, Q8_0, MTP, 128K context|131072"
  "qwen3.8-flash-next-strata-q6-128k|qwen3.8-flash-next/strata|run_q6_128k.py|Qwen3.8-Flash-Next-Q6_K-GGUF|Qwen3.8-Flash-Next · Strata, Q6_K GU / Q8_0 down, MTP, 128K context|131072"
  "qwen3.8-flash-next-strata-q8-256k|qwen3.8-flash-next/strata|run_q8_256k.py|Qwen3.8-Flash-Next-Q8_0-GGUF|Qwen3.8-Flash-Next · Strata, Q8_0, MTP, 256K context|262144"
  "qwen3.8-flash-next-strata-q6-256k|qwen3.8-flash-next/strata|run_q6_256k.py|Qwen3.8-Flash-Next-Q6_K-GGUF|Qwen3.8-Flash-Next · Strata, Q6_K GU / Q8_0 down, MTP, 256K context|262144"
  "qwen3.8-flash-next-strata-q8-vision-128k|qwen3.8-flash-next/strata|run_q8_vision_128k.py|Qwen3.8-Flash-Next-Q8_0-GGUF|Qwen3.8-Flash-Next · Strata, Q8, BF16 GPU vision, MTP, 128K context|131072"
  "qwen3.8-flash-next-strata-q8-vision-256k|qwen3.8-flash-next/strata|run_q8_vision_256k.py|Qwen3.8-Flash-Next-Q8_0-GGUF|Qwen3.8-Flash-Next · Strata, Q8, BF16 GPU vision, MTP, 256K context|262144"
  "qwen3.8-flash-next-strata-q6-vision-128k|qwen3.8-flash-next/strata|run_q6_vision_128k.py|Qwen3.8-Flash-Next-Q6_K-GGUF|Qwen3.8-Flash-Next · Strata, Q6, BF16 GPU vision, MTP, 128K context|131072"
  "qwen3.8-flash-next-strata-q6-vision-256k|qwen3.8-flash-next/strata|run_q6_vision_256k.py|Qwen3.8-Flash-Next-Q6_K-GGUF|Qwen3.8-Flash-Next · Strata, Q6, BF16 GPU vision, MTP, 256K context|262144"
  "qwen3.8-flash-next-strata-q8-abliterated-128k|qwen3.8-flash-next/strata|run_q8_abliterated_128k.py|Qwen3.8-Flash-Next-Abliterated-Q8_0-GGUF|Qwen3.8-Flash-Next · Strata, abliterated Q8_0 (windowsxp811203), MTP, 128K context|131072"
  "qwen3.8-flash-next-strata-q8-abliterated-vision-128k|qwen3.8-flash-next/strata|run_q8_abliterated_vision_128k.py|Qwen3.8-Flash-Next-Abliterated-Q8_0-GGUF|Qwen3.8-Flash-Next · Strata, abliterated Q8_0 (windowsxp811203), BF16 GPU vision, MTP, 128K context|131072"
  "qwen3.8-flash-next-basalt-nvfp4-dq6k-128k|qwen3.8-flash-next/basalt|serve-nvfp4-dq6k-128k.sh|Qwen3.8-Flash-Next-Basalt|Qwen3.8-Flash-Next · Basalt, official NVFP4-DQ6_K pack (NVIDIA NVFP4 experts, Q6_K dense), MTP, hot experts in VRAM, the rest in RAM, 128K context|131072"
  "qwen3.8-flash-next-basalt-nvfp4-dq6k-256k|qwen3.8-flash-next/basalt|serve-nvfp4-dq6k-256k.sh|Qwen3.8-Flash-Next-Basalt|Qwen3.8-Flash-Next · Basalt, official NVFP4-DQ6_K pack (NVIDIA NVFP4 experts, Q6_K dense), MTP, hot experts in VRAM, the rest in RAM, 256K context|262144"
  "qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-128k|qwen3.8-flash-next/basalt|serve-nvfp4-dq6k-vision-128k.sh|Qwen3.8-Flash-Next-Basalt|Qwen3.8-Flash-Next · Basalt, official NVFP4-DQ6_K pack (NVIDIA NVFP4 experts, Q6_K dense), MTP, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 128K context|131072"
  "qwen3.8-flash-next-basalt-nvfp4-dq6k-vision-256k|qwen3.8-flash-next/basalt|serve-nvfp4-dq6k-vision-256k.sh|Qwen3.8-Flash-Next-Basalt|Qwen3.8-Flash-Next · Basalt, official NVFP4-DQ6_K pack (NVIDIA NVFP4 experts, Q6_K dense), MTP, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 256K context|262144"
  "qwen3.8-flash-next-ik-q8-vision-128k|qwen3.8-flash-next/ikllama|serve-q8-vision-128k.sh|Qwen3.8-Flash-Next-Q8_0-GGUF|Qwen3.8-Flash-Next · ik_llama.cpp via ik-llama-toolkit, Q8_0 (same file as Strata Q8), GPU vision, 128K context|131072"
  "qwen3.8-flash-next-ik-q8-vision-256k|qwen3.8-flash-next/ikllama|serve-q8-vision-256k.sh|Qwen3.8-Flash-Next-Q8_0-GGUF|Qwen3.8-Flash-Next · ik_llama.cpp via ik-llama-toolkit, Q8_0 (same file as Strata Q8), GPU vision, 256K context|262144"
  "qwen3.8-flash-next-ik-q8-mtp-vision-128k|qwen3.8-flash-next/ikllama|serve-q8-mtp-vision-128k.sh|Qwen3.8-Flash-Next-Q8_0-GGUF|Qwen3.8-Flash-Next · ik_llama.cpp via ik-llama-toolkit, Q8_0 (same file as Strata Q8), MTP draft head, GPU vision, 128K context|131072"
  "qwen3.8-flash-next-sglang-nvfp4-nvme-256k|qwen3.8-flash-next/sglang/nvfp4-nvme|serve-nvfp4-nvme-256k.sh|Qwen3.8-Flash-Next-NVFP4|Qwen3.8-Flash-Next · SGLang, local Docker image, NVFP4, PLE table streamed from NVMe|262144"
  "qwen3.8-flash-next-sglang-nvfp4-ram-256k|qwen3.8-flash-next/sglang/nvfp4-ram|serve-nvfp4-ram-256k.sh|Qwen3.8-Flash-Next-NVFP4|Qwen3.8-Flash-Next · SGLang, local Docker image, NVFP4, PLE table in RAM|262144"
  "qwen3.8-flash-next-sglang-nvfp4-ram-official-256k|qwen3.8-flash-next/sglang/nvfp4-ram-official|serve-nvfp4-ram-256k.sh|Qwen3.8-Flash-Next-NVFP4|Qwen3.8-Flash-Next · SGLang, official lmsysorg image, NVFP4, PLE table in RAM|262144"
  "qwen3.8-flash-next-sglang-nvfp4-ram-official-abliterated-256k|qwen3.8-flash-next/sglang/nvfp4-ram-official|serve-nvfp4-ram-256k.sh|Qwen3.8-Flash-Next-ABLITERATED-NVFP4|Qwen3.8-Flash-Next · SGLang, official image, abliterated NVFP4 (dealignai), PLE table in RAM|262144"
  "qwen3.8-flash-next-sglang-nvfp4-ram-pennyroyal-512k|qwen3.8-flash-next/sglang/nvfp4-ram-pennyroyal|serve-nvfp4-ram-512k.sh|Qwen3.8-Flash-Next-NVFP4|Qwen3.8-Flash-Next · SGLang pennyroyal fork (native), NVFP4, PLE table in RAM, 524K context|524288"
  "qwen3.8-flash-next-vllm-awq-w4a16-256k|qwen3.8-flash-next/vllm/awq-w4a16|serve-awq-w4a16-ram-256k.sh|Qwen3.8-Flash-Next-AWQ-W4A16|Qwen3.8-Flash-Next · vLLM, official image, AWQ W4A16, PLE table in RAM|262144"
  "qwen3.8-flash-next-vllm-awq-w4a16-g32-256k|qwen3.8-flash-next/vllm/awq-w4a16-g32|serve-awq-w4a16-g32-ram-256k.sh|Qwen3.8-Flash-Next-AWQ-INT4-g32|Qwen3.8-Flash-Next · vLLM, official image, AWQ W4A16 group 32 (cyankiwi), PLE table in RAM|262144"
  "qwen3.8-flash-next-vllm-awq-w4a16-g32-uncensored-256k|qwen3.8-flash-next/vllm/awq-w4a16-g32-uncensored|serve-awq-w4a16-g32-uncensored-256k.sh|Qwen3.8-Flash-Next-Uncensored-AWQ-g32|Qwen3.8-Flash-Next · vLLM, preview image + FP8 PLE patch, uncensored AWQ W4A16 g32 (leoncca), PLE table in RAM|262144"
  "qwen3.8-flash-next-exllamav3-exl3-5.05bpw-256k|qwen3.8-flash-next/exllamav3/exl3-5.05bpw|serve-exl3-5.05bpw-256k.sh|Qwen3.8-Flash-Next-EXL3-5.05bpw|Qwen3.8-Flash-Next · ExLlamaV3 + TabbyAPI, EXL3 5.05 bpw, n-gram table in RAM, MTP|262144"
  "qwen3.8-flash-next-vllm-fp8-offload-256k|qwen3.8-flash-next/vllm/fp8-offload|serve-fp8-offload-256k.sh|Qwen3.8-Flash-Next-FP8|Qwen3.8-Flash-Next · vLLM, official image, official FP8, part of the experts and PLE table in RAM|262144"
  "deepseek-v4.1-flash-llamacpp-ud-q3kxl-128k|deepseek-v4.1-flash/native|serve-ud-q3kxl-128k.sh|DeepSeek-V4.1-Flash-1017-GGUF|DeepSeek-V4.1-Flash-1017 · llama.cpp PR #30817, Unsloth UD-Q3_K_XL, experts of 29 layers locked in RAM|131072"
  "deepseek-v4.1-flash-ik-mxfp4-128k|deepseek-v4.1-flash/native|serve-mxfp4-128k.sh|DeepSeek-V4.1-Flash-1017-ik-GGUF|DeepSeek-V4.1-Flash-1017 · ik_llama.cpp, original MXFP4 experts, experts of 30 layers locked in RAM|131072"
  "deepseek-v4.1-flash-xolotl-xq-v2-128k|deepseek-v4.1-flash/xolotl|serve-xq-v2-128k.sh|V41-XQ-1017|DeepSeek-V4.1-Flash-1017 · Xolotl engine, IndrasMirror XQ v2 (PTQ1/Q2/Q3_K experts, refusal direction removed), exact routing, Engram from the original shards|131072"
  "deepseek-v4.1-flash-xolotl-xq-v2-vision-128k|deepseek-v4.1-flash/xolotl|serve-xq-v2-vision-128k.sh|V41-XQ-1017|DeepSeek-V4.1-Flash-1017 · Xolotl engine, IndrasMirror XQ v2 (PTQ1/Q2/Q3_K experts, refusal direction removed), exact routing, image input (sidecar vision tower, CPU encoder), Engram from the original shards|131072"
  "deepseek-v4.1-flash-strata-ud-q8kxl-128k|deepseek-v4.1-flash/strata|serve-ud-q8kxl-128k.sh|DeepSeek-V4.1-Flash-1017-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL (MXFP4 experts, BF16 dense), DSpark, hot experts in VRAM, the rest on the CPU, 128K context|131072"
  "deepseek-v4.1-flash-strata-ud-q8kxl-256k|deepseek-v4.1-flash/strata|serve-ud-q8kxl-256k.sh|DeepSeek-V4.1-Flash-1017-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL (MXFP4 experts, BF16 dense), DSpark, 256K context|262144"
  "deepseek-v4.1-flash-strata-ud-q8kxl-512k|deepseek-v4.1-flash/strata|serve-ud-q8kxl-512k.sh|DeepSeek-V4.1-Flash-1017-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL (MXFP4 experts, BF16 dense), DSpark, 512K context|524288"
  "deepseek-v4.1-flash-strata-ud-q8kxl-vision-128k|deepseek-v4.1-flash/strata|serve-ud-q8kxl-vision-128k.sh|DeepSeek-V4.1-Flash-1017-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL (MXFP4 experts, BF16 dense), DSpark, image input (engine's BF16 vision tower), 128K context|131072"
  "deepseek-v4.1-flash-strata-ud-q8kxl-vision-256k|deepseek-v4.1-flash/strata|serve-ud-q8kxl-vision-256k.sh|DeepSeek-V4.1-Flash-1017-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL (MXFP4 experts, BF16 dense), DSpark, image input (engine's BF16 vision tower), 256K context|262144"
  "deepseek-v4.1-flash-strata-ud-q8kxl-vision-512k|deepseek-v4.1-flash/strata|serve-ud-q8kxl-vision-512k.sh|DeepSeek-V4.1-Flash-1017-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, Unsloth UD-Q8_K_XL (MXFP4 experts, BF16 dense), DSpark, image input (engine's BF16 vision tower), 512K context|524288"
  "deepseek-v4.1-flash-strata-ist-iq2xs-128k|deepseek-v4.1-flash/strata|serve-ist-iq2xs-128k.sh|DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, ISTA-DASLab IQ2_XS 2.25 bpw (official), IQ4_NL Engram, DSpark, 128K context|131072"
  "deepseek-v4.1-flash-strata-ist-iq2xs-256k|deepseek-v4.1-flash/strata|serve-ist-iq2xs-256k.sh|DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, ISTA-DASLab IQ2_XS 2.25 bpw (official), IQ4_NL Engram, DSpark, 256K context|262144"
  "deepseek-v4.1-flash-strata-ist-iq2xs-vision-128k|deepseek-v4.1-flash/strata|serve-ist-iq2xs-vision-128k.sh|DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, ISTA-DASLab IQ2_XS 2.25 bpw (official), IQ4_NL Engram, DSpark, image input (engine's BF16 vision tower), 128K context|131072"
  "deepseek-v4.1-flash-strata-ist-iq2xs-vision-256k|deepseek-v4.1-flash/strata|serve-ist-iq2xs-vision-256k.sh|DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF|DeepSeek-V4.1-Flash-1017 · Strata DeepSeek engine, ISTA-DASLab IQ2_XS 2.25 bpw (official), IQ4_NL Engram, DSpark, image input (engine's BF16 vision tower), 256K context|262144"
  "deepseek-v4.1-flash-basalt-ud-iq2xxs-128k|deepseek-v4.1-flash/basalt|serve-ud-iq2xxs-128k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, official UD-IQ2_XXS pack (Unsloth experts, IQ4_NL Engram), DSpark, hot experts in VRAM, the rest in RAM, 128K context|131072"
  "deepseek-v4.1-flash-basalt-ud-iq2xxs-256k|deepseek-v4.1-flash/basalt|serve-ud-iq2xxs-256k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, official UD-IQ2_XXS pack (Unsloth experts, IQ4_NL Engram), DSpark, hot experts in VRAM, the rest in RAM, 256K context|262144"
  "deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-128k|deepseek-v4.1-flash/basalt|serve-ud-iq2xxs-vision-128k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, official UD-IQ2_XXS pack (Unsloth experts, IQ4_NL Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 128K context|131072"
  "deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-256k|deepseek-v4.1-flash/basalt|serve-ud-iq2xxs-vision-256k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, official UD-IQ2_XXS pack (Unsloth experts, IQ4_NL Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 256K context|262144"
  "deepseek-v4.1-flash-basalt-ud-q2kxl-128k|deepseek-v4.1-flash/basalt|serve-ud-q2kxl-128k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF (IQ2/IQ3 and MXFP4 experts, Q5_K Engram), DSpark, hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-ud-q2kxl-256k|deepseek-v4.1-flash/basalt|serve-ud-q2kxl-256k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF (IQ2/IQ3 and MXFP4 experts, Q5_K Engram), DSpark, hot experts in VRAM, the rest in RAM, 256k context|262144"
  "deepseek-v4.1-flash-basalt-ud-q2kxl-vision-128k|deepseek-v4.1-flash/basalt|serve-ud-q2kxl-vision-128k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF (IQ2/IQ3 and MXFP4 experts, Q5_K Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k|deepseek-v4.1-flash/basalt|serve-ud-q2kxl-vision-256k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF (IQ2/IQ3 and MXFP4 experts, Q5_K Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 256k context|262144"
  "deepseek-v4.1-flash-basalt-1214-ud-q2kxl-128k|deepseek-v4.1-flash/basalt|serve-1214-ud-q2kxl-128k.sh|DeepSeek-V4.1-Flash-1214-Basalt|DeepSeek-V4.1-Flash-1214 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF (IQ2/IQ3 and MXFP4 experts, Q5_K Engram), DSpark, hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-1214-ud-q2kxl-256k|deepseek-v4.1-flash/basalt|serve-1214-ud-q2kxl-256k.sh|DeepSeek-V4.1-Flash-1214-Basalt|DeepSeek-V4.1-Flash-1214 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF (IQ2/IQ3 and MXFP4 experts, Q5_K Engram), DSpark, hot experts in VRAM, the rest in RAM, 256k context|262144"
  "deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-128k|deepseek-v4.1-flash/basalt|serve-1214-ud-q2kxl-vision-128k.sh|DeepSeek-V4.1-Flash-1214-Basalt|DeepSeek-V4.1-Flash-1214 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF (IQ2/IQ3 and MXFP4 experts, Q5_K Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k|deepseek-v4.1-flash/basalt|serve-1214-ud-q2kxl-vision-256k.sh|DeepSeek-V4.1-Flash-1214-Basalt|DeepSeek-V4.1-Flash-1214 · Basalt, UD-Q2_K_XL pack converted from Unsloth's GGUF (IQ2/IQ3 and MXFP4 experts, Q5_K Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 256k context|262144"
  "deepseek-v4.1-flash-basalt-1214-ud-iq1m-128k|deepseek-v4.1-flash/basalt|serve-1214-ud-iq1m-128k.sh|DeepSeek-V4.1-Flash-1214-Basalt|DeepSeek-V4.1-Flash-1214 · Basalt, official UD-IQ1_M pack (Unsloth's IQ1/IQ2 experts, IQ4_NL Engram), DSpark, hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-1214-ud-iq1m-256k|deepseek-v4.1-flash/basalt|serve-1214-ud-iq1m-256k.sh|DeepSeek-V4.1-Flash-1214-Basalt|DeepSeek-V4.1-Flash-1214 · Basalt, official UD-IQ1_M pack (Unsloth's IQ1/IQ2 experts, IQ4_NL Engram), DSpark, hot experts in VRAM, the rest in RAM, 256k context|262144"
  "deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-128k|deepseek-v4.1-flash/basalt|serve-1214-ud-iq1m-vision-128k.sh|DeepSeek-V4.1-Flash-1214-Basalt|DeepSeek-V4.1-Flash-1214 · Basalt, official UD-IQ1_M pack (Unsloth's IQ1/IQ2 experts, IQ4_NL Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k|deepseek-v4.1-flash/basalt|serve-1214-ud-iq1m-vision-256k.sh|DeepSeek-V4.1-Flash-1214-Basalt|DeepSeek-V4.1-Flash-1214 · Basalt, official UD-IQ1_M pack (Unsloth's IQ1/IQ2 experts, IQ4_NL Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 256k context|262144"
  "deepseek-v4.1-flash-basalt-nvfp4-128k|deepseek-v4.1-flash/basalt|serve-nvfp4-128k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, official NVFP4 pack (NVIDIA NVFP4 experts, Q8_0 projections, MXFP4 Engram), DSpark, hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-nvfp4-256k|deepseek-v4.1-flash/basalt|serve-nvfp4-256k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, official NVFP4 pack (NVIDIA NVFP4 experts, Q8_0 projections, MXFP4 Engram), DSpark, hot experts in VRAM, the rest in RAM, 256k context|262144"
  "deepseek-v4.1-flash-basalt-nvfp4-vision-128k|deepseek-v4.1-flash/basalt|serve-nvfp4-vision-128k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, official NVFP4 pack (NVIDIA NVFP4 experts, Q8_0 projections, MXFP4 Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-nvfp4-vision-256k|deepseek-v4.1-flash/basalt|serve-nvfp4-vision-256k.sh|DeepSeek-V4.1-Flash-1017-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, official NVFP4 pack (NVIDIA NVFP4 experts, Q8_0 projections, MXFP4 Engram), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 256k context|262144"
  "deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-128k|deepseek-v4.1-flash/basalt|serve-uncensored-ud-iq2xxs-128k.sh|DeepSeek-V4.1-Flash-1017-Uncensored-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, uncensored UD-IQ2_XXS pack (klee100, dealignai refusal-direction edit), DSpark, hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-256k|deepseek-v4.1-flash/basalt|serve-uncensored-ud-iq2xxs-256k.sh|DeepSeek-V4.1-Flash-1017-Uncensored-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, uncensored UD-IQ2_XXS pack (klee100, dealignai refusal-direction edit), DSpark, hot experts in VRAM, the rest in RAM, 256k context|262144"
  "deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-vision-128k|deepseek-v4.1-flash/basalt|serve-uncensored-ud-iq2xxs-vision-128k.sh|DeepSeek-V4.1-Flash-1017-Uncensored-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, uncensored UD-IQ2_XXS pack (klee100, dealignai refusal-direction edit), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 128k context|131072"
  "deepseek-v4.1-flash-basalt-uncensored-ud-iq2xxs-vision-256k|deepseek-v4.1-flash/basalt|serve-uncensored-ud-iq2xxs-vision-256k.sh|DeepSeek-V4.1-Flash-1017-Uncensored-Basalt|DeepSeek-V4.1-Flash-1017 · Basalt, uncensored UD-IQ2_XXS pack (klee100, dealignai refusal-direction edit), DSpark, image input (--vision dynamic), hot experts in VRAM, the rest in RAM, 256k context|262144"
  "qwen3.6-27b-sglang-bf16-256k|qwen3.6-27b/sglang/bf16|serve-bf16-256k.sh|Qwen3.6-27B|Qwen3.6-27B · SGLang, official image, BF16, NEXTN speculation|262144"
  "qwen3.8-27b-sglang-bf16-256k|qwen3.8-27b/sglang/bf16|serve-bf16-256k.sh|Qwen3.8-27B|Qwen3.8-27B · SGLang, official image, BF16, NEXTN speculation|262144"
)

# profile_field ID FIELD — FIELD is dir, launcher, model, desc, context or script.
# Context suffixes use 1K = 1024 tokens and describe launch defaults.
profile_field() {
  local line id dir launcher model desc context suffix
  for line in "${PROFILES[@]}"; do
    IFS='|' read -r id dir launcher model desc context <<<"$line"
    [ "$id" = "$1" ] || continue
    case "$2" in
      dir) echo "$dir" ;; launcher) echo "$launcher" ;; model) echo "$model" ;; desc) echo "$desc" ;;
      context) echo "$context" ;;
      script)
        suffix="$((context / 1024))k"
        if [[ "$id" == *-"$suffix" ]]; then
          echo "start-$id.sh"
        else
          echo "start-$id-$suffix.sh"
        fi ;;
    esac
    return 0
  done
  return 1
}

# Print serving profiles: Strata from PID/start-time state, native pennyroyal,
# DeepSeek, Qwen3.8 Basalt and ik_llama.cpp from their PID files, Docker from the container's rtxpro6000-llm.profile label.
running_profiles() {
  python3 "$STRATA_LIFECYCLE" running
  if [ -f "$NATIVE_PIDFILE" ] && kill -0 "$(cat "$NATIVE_PIDFILE")" 2>/dev/null; then
    echo qwen3.8-flash-next-sglang-nvfp4-ram-pennyroyal-512k
  fi
  if [ -f "$DEEPSEEK_DIR/server.pid" ] && kill -0 "$(cat "$DEEPSEEK_DIR/server.pid")" 2>/dev/null; then
    cat "$DEEPSEEK_DIR/server.profile" 2>/dev/null || echo deepseek-v4.1-flash-unknown
  fi
  if [ -f "$QWEN_BASALT_DIR/server.pid" ] && kill -0 "$(cat "$QWEN_BASALT_DIR/server.pid")" 2>/dev/null; then
    cat "$QWEN_BASALT_DIR/server.profile" 2>/dev/null || echo qwen3.8-flash-next-basalt-unknown
  fi
  if [ -f "$IKLLAMA_DIR/server.pid" ] && kill -0 "$(cat "$IKLLAMA_DIR/server.pid")" 2>/dev/null; then
    cat "$IKLLAMA_DIR/server.profile" 2>/dev/null || echo qwen3.8-flash-next-ik-unknown
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$CONTAINER"; then
    local p
    p=$(docker inspect "$CONTAINER" --format '{{index .Config.Labels "rtxpro6000-llm.profile"}}' 2>/dev/null)
    echo "${p:-unknown-docker-profile}"
  fi
}

# Refuse to start a second profile: they all need the whole GPU and port 8090.
require_idle() {
  local running
  running=$(running_profiles | tr '\n' ' ')
  if [ -n "$running" ]; then
    echo "already running: $running— stop it first with scripts/stop.sh" >&2
    exit 2
  fi
}

# start_profile ID [ARGS] — Strata takes CLI options; other launchers use
# environment variables, with MODEL_DIR defaulting to the checkpoint under models/.
start_profile() {
  require_idle
  local dir launcher model
  dir=$(profile_field "$1" dir) || { echo "unknown profile $1" >&2; exit 2; }
  launcher=$(profile_field "$1" launcher); model=$(profile_field "$1" model)
  if [[ "$1" == qwen3.8-flash-next-strata-* ]]; then
    shift
    exec python3 "$ROOT/$dir/$launcher" "$@"
  fi
  local id=$1; shift
  # the other launchers take no options: they read the bind address and port from HOST and PORT
  while (( $# )); do
    case "$1" in
      --host) export HOST="$2"; shift 2 ;;
      --host=*) export HOST="${1#*=}"; shift ;;
      --port) export PORT="$2"; shift 2 ;;
      --port=*) export PORT="${1#*=}"; shift ;;
      *) echo "$id: ignoring $1 (this launcher reads its settings from the environment)" >&2; shift ;;
    esac
  done
  export MODEL_DIR="${MODEL_DIR:-$ROOT/models/$model}"
  export PROFILE_ID="$id"   # launchers shared by several profiles label the container with it
  exec "$ROOT/$dir/$launcher"
}
