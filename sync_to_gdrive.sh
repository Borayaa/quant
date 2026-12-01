#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/data" && pwd)"
REMOTE="gdrive:quant-data"
LOCAL_LIMIT_BYTES=$((200 * 1024 * 1024 * 1024))   # 200 GB local cap
GDRIVE_LIMIT_BYTES=$((3 * 1024 * 1024 * 1024 * 1024)) # 3 TB Google Drive cap

LOCAL_BYTES=$(du -sb "$DATA_DIR" | awk '{print $1}')
echo "Local data size: $((LOCAL_BYTES / 1024 / 1024)) MB (limit: 200 GB)"

if [ "$LOCAL_BYTES" -gt "$LOCAL_LIMIT_BYTES" ]; then
    echo "Local data exceeded 200 GB! Offloading to $REMOTE (3 TB budget)..."
    rclone move "$DATA_DIR" "$REMOTE" \
        --min-age 1d \
        --transfers 8 \
        --progress
    echo "Offload complete."
else
    echo "Under 200 GB local limit. No offload needed."
fi
