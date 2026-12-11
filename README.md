# interactive_live
interactive_live

## transformers启动
* 下载权重（已有则跳过）
```bash

```
* 启动推理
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

## vllm启动

## llama.cpp启动
