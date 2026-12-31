#!/usr/bin/env bash
# Start the default profile: whatever DEFAULT_PROFILE below names, unless the
# environment sets DEFAULT_PROFILE (for example a systemd drop-in for the boot service).
# Shorthand for the default profile's context-labelled script; variables pass through.
# It binds to every interface (--host 0.0.0.0) so LAN clients can reach the API;
# pass --host 127.0.0.1 to keep it local.
set -euo pipefail

# since 2026-12-29 DeepSeek-V4.1-Flash-1214 on Basalt with the UD-Q2_K_XL pack, except 2026-12-30..2027-01-01, when the
# official UD-IQ1_M pack was on trial (deepseek-v4.1-flash-basalt-1214-ud-iq1m-vision-256k); 2026-12-11..12-28 the 1017
# UD-Q2_K_XL pack, deepseek-v4.1-flash-basalt-ud-q2kxl-vision-256k; 2026-11-29..12-10 the 1017 UD-IQ2_XXS pack,
# deepseek-v4.1-flash-basalt-ud-iq2xxs-vision-256k; before: qwen3.8-flash-next-strata-q8-vision-256k)
DEFAULT_PROFILE="${DEFAULT_PROFILE:-deepseek-v4.1-flash-basalt-1214-ud-q2kxl-vision-256k}"

source "$(dirname "$0")/_lib.sh"
args=("$@")
case " $* " in
  *" --host "*|*" --host="*) ;;
  *) args=(--host 0.0.0.0 "${args[@]}") ;;
esac
exec "$ROOT/scripts/$(profile_field "$DEFAULT_PROFILE" script)" "${args[@]}"
