#!/usr/bin/env bash
# Thin wrapper: see serve.sh.
CTX=131072 exec "$(dirname "$0")/serve.sh" ud-iq2xxs-vision "$@"
