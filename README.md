# interactive_live
interactive_live

## transformers启动
* 下载权重(已下载则跳过)
```bash

```
* 安装python依赖(已安装则跳过)
```bash

```
* 启动推理后端
```bash
python -m backend.transformers.server_stream <checkpoint> \
  --host 0.0.0.0 \
  --port 8001 \
  --workers 1 \
  --idle_timeout 10 \
  --max_tokens 10
```
* 启动前端server。`--backend-url` 的端口必须和上面的 `--port` 相同
```bash
python server_realtime_interaction.py \
  --port 8002 \
  --backend-url ws://127.0.0.1:8001/v1/realtime
```
* 本地启动前端页面
```bash
http://127.0.0.1:8002
```

## vllm启动

## llama.cpp启动
* 下载权重(已下载则跳过)
```bash

```
* 下载并编译llama.cpp
```bash
# 下载llama.cpp
git submodule update --init backend/llama.cpp
# 编译llama.cpp
export PATH="/usr/local/cuda/bin:${PATH}"
NVCC=$(command -v nvcc)
CUDA_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | sort -u | paste -sd';' -)
JOBS=$(( $(nproc) / 2 ))
if [ "$JOBS" -lt 1 ]; then JOBS=1; fi
echo "nvcc=${NVCC} arch=${CUDA_ARCH} jobs=${JOBS}"

cmake -S backend/llama.cpp \
    -B backend/llama.cpp/build \
    -DGGML_CUDA=ON \
    -DLLAMA_CURL=OFF \
    -DCMAKE_CUDA_COMPILER="${NVCC}" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
cmake --build backend/llama.cpp/build \
    --target llama-server -j"${JOBS}"
```
* 安装python依赖(已安装则跳过)
```bash

```
* 启动推理后端
```bash
backend/llama.cpp/build/bin/llama-server \
    -m "$CKPT/gguf/model-bf16.gguf" \
    --mmproj "$CKPT/gguf/mmproj-f16.gguf" \
    --device CUDA0 \
    -sm none \
    -ngl all \
    --fit off \
    -t 8 \
    --host 127.0.0.1 \
    --port 8001 \
    -c 64000
```
* 启动前端server。`--backend-url` 的端口必须和上面的 `--port` 相同
```bash
python server_realtime_interaction.py \
  --port 8005 \
  --backend-url ws://127.0.0.1:8001/v1/realtime
```
* 本地启动前端页面
```bash
http://127.0.0.1:8002
```
