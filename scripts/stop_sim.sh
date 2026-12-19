#!/usr/bin/env bash
# Simülasyonu durdurur
pkill -f "bin/px4 -d" 2>/dev/null
pkill -f "gz sim" 2>/dev/null
sleep 1
pkill -9 -f "gz sim" 2>/dev/null
pkill -9 -f "bin/px4 -d" 2>/dev/null
echo "[stop_sim] durduruldu"
