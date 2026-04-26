#!/bin/bash
# DeepSeek-V4 vLLM Docker 部署脚本
# 硬件：8x H20 96GB
#
# Docker 简单理解：它是一个"打包好的虚拟环境"，vLLM 和所有依赖都装好了，
# 你只需要把本机的模型目录"挂载"进去让容器能读到就行。
#
# 用法：
#   bash start_vllm_docker.sh flash   # 启动 V4-Flash（推荐）
#   bash start_vllm_docker.sh pro     # 启动 V4-Pro（8x H20 可能 OOM）

set -e

MODEL_TYPE="${1:-flash}"

# ============ 修改这里的路径 ============
# 模型权重在本机的路径（改成你实际的目录名）
FLASH_MODEL_PATH="/mnt/workspace/lirenda/code/DeepSeek-V4-Flash"
PRO_MODEL_PATH="/mnt/workspace/lirenda/code/DeepSeek-V4-Pro"

# 你的代码目录（会挂载到容器内的 /workspace）
CODE_PATH="/mnt/workspace/lirenda"
# =======================================

PORT=8000
DOCKER_IMAGE="vllm/vllm-openai:deepseekv4-cu130"

# 先拉取镜像（只需要第一次）
echo "检查 Docker 镜像..."
docker pull $DOCKER_IMAGE 2>/dev/null || echo "镜像已存在或拉取中..."

if [ "$MODEL_TYPE" = "flash" ]; then
    MODEL_PATH=$FLASH_MODEL_PATH
    # 容器内模型路径固定为 /model
    CONTAINER_MODEL="/model"
    TP_SIZE=8
    MAX_MODEL_LEN=131072
    echo "=========================================="
    echo " 启动 DeepSeek-V4-Flash (284B)"
    echo " 模型路径: $MODEL_PATH"
    echo " 显存充裕，可支持 128K 上下文"
    echo "=========================================="

elif [ "$MODEL_TYPE" = "pro" ]; then
    MODEL_PATH=$PRO_MODEL_PATH
    CONTAINER_MODEL="/model"
    TP_SIZE=8
    MAX_MODEL_LEN=32768
    echo "=========================================="
    echo " 启动 DeepSeek-V4-Pro (1.6T)"
    echo " !! 8x H20 (768GB) 可能放不下 (862GB) !!"
    echo " 如果 OOM 请用: bash start_vllm_docker.sh flash"
    echo "=========================================="

else
    echo "用法: bash start_vllm_docker.sh [flash|pro]"
    exit 1
fi

# 检查模型路径是否存在
if [ ! -d "$MODEL_PATH" ]; then
    echo "错误: 模型路径不存在: $MODEL_PATH"
    echo "请修改脚本顶部的 FLASH_MODEL_PATH 或 PRO_MODEL_PATH"
    exit 1
fi

# ============ Docker 启动命令 ============
# 各参数说明：
#   --gpus all          : 让容器使用所有 GPU
#   --ipc=host          : 共享内存，多 GPU 通信需要
#   --shm-size 32g      : 共享内存大小，防止 MoE 通信 OOM
#   -p 8000:8000        : 把容器内的 8000 端口映射到本机 8000
#   -v 本机路径:容器路径  : 把本机目录"挂载"到容器内（容器能读写这个目录）
#     - 模型目录挂载到 /model（只读）
#     - 代码目录挂载到 /workspace（可读写，方便跑测试脚本）
#     - HuggingFace 缓存目录挂载进去避免重复下载

docker run \
    --gpus all \
    --ipc=host \
    --shm-size 32g \
    -p ${PORT}:8000 \
    -v "${MODEL_PATH}":${CONTAINER_MODEL}:ro \
    -v "${CODE_PATH}":/workspace \
    -v "${HOME}/.cache/huggingface":/root/.cache/huggingface \
    ${DOCKER_IMAGE} \
    --model ${CONTAINER_MODEL} \
    --tensor-parallel-size ${TP_SIZE} \
    --max-model-len ${MAX_MODEL_LEN} \
    --trust-remote-code \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.92 \
    --tokenizer-mode deepseek_v4 \
    --reasoning-parser deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --port 8000

# ============ 启动后怎么用 ============
# 
# 1. 等待看到 "Uvicorn running on http://0.0.0.0:8000" 表示启动成功
#
# 2. 新开一个终端，测试是否正常：
#    curl http://localhost:8000/v1/models
#
# 3. 跑测试脚本（在本机，不在 Docker 里）：
#    cd /mnt/workspace/lirenda
#    python run_v4_demos.py --backend local --case 1
#
# 4. 停止服务：按 Ctrl+C，或在另一个终端执行：
#    docker ps                    # 查看运行中的容器
#    docker stop <容器ID>          # 停止容器
#
# 5. 后台运行（不占终端）：
#    在 docker run 后面加 -d 参数，如：
#    docker run -d --gpus all ...
#    然后用 docker logs -f <容器ID> 查看日志
