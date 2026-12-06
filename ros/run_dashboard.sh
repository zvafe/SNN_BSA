#!/usr/bin/env bash
set -e

# Run Tobacco Factory AMR Swarm Dashboard (built with Rune)
cd /tmp/rune
cargo run -p dashboard
