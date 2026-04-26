#!/bin/bash
# DeepSeek-V4 vLLM 启动脚本
# 硬件：8x H20 96GB (768GB total)
#
# !! 重要提醒 !!
# V4-Pro 权重约 862GB (FP4+FP8)，超过 8x H20 的 768GB 总显存
# 如果 OOM，请切换到下方的 V4-Flash 配置（仅 158GB）
#
# 用法：
#   bash start_vllm.sh pro    # 尝试启动 V4-Pro（可能 OOM）
#   bash start_vllm.sh flash  # 启动 V4-Flash（推荐）

set -e

MODEL_TYPE="${1:-flash}"

# ============ 修改这里的路径 ============
PRO_MODEL_PATH="/path/to/DeepSeek-V4-Pro"
FLASH_MODEL_PATH="/path/to/DeepSeek-V4-Flash"
# =======================================

PORT=8000

if [ "$MODEL_TYPE" = "pro" ]; then
    echo "=========================================="
    echo " 启动 DeepSeek-V4-Pro (1.6T)"
    echo " 权重约 862GB，8x H20 (768GB) 可能不够"
    echo " 如果 OOM 请用: bash start_vllm.sh flash"
    echo "=========================================="
    python -m vllm.entrypoints.openai.api_server \
        --model "$PRO_MODEL_PATH" \
        --tensor-parallel-size 8 \
        --max-model-len 32768 \
        --trust-remote-code \
        --kv-cache-dtype fp8 \
        --gpu-memory-utilization 0.95 \
        --tokenizer-mode deepseek_v4 \
        --reasoning-parser deepseek_v4 \
        --tool-call-parser deepseek_v4 \
        --enable-auto-tool-choice \
        --port $PORT

elif [ "$MODEL_TYPE" = "flash" ]; then
    echo "=========================================="
    echo " 启动 DeepSeek-V4-Flash (284B)"
    echo " 权重约 158GB，8x H20 非常充裕"
    echo " 可支持较长上下文"
    echo "=========================================="
    python -m vllm.entrypoints.openai.api_server \
        --model "$FLASH_MODEL_PATH" \
        --tensor-parallel-size 8 \
        --max-model-len 131072 \
        --trust-remote-code \
        --kv-cache-dtype fp8 \
        --gpu-memory-utilization 0.90 \
        --tokenizer-mode deepseek_v4 \
        --reasoning-parser deepseek_v4 \
        --tool-call-parser deepseek_v4 \
        --enable-auto-tool-choice \
        --port $PORT

else
    echo "用法: bash start_vllm.sh [pro|flash]"
    echo "  pro   - 启动 V4-Pro (1.6T, 需要 >862GB 显存)"
    echo "  flash - 启动 V4-Flash (284B, 需要 ~158GB 显存)"
    exit 1
fi
