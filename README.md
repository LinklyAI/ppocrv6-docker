# PP-OCRv6 Docker Image for RunPod Serverless

在 RunPod Serverless 上跑 PP-OCRv6 **medium** 的 OCR 服务，支持图片和 PDF。

模型权重在**构建时烤进镜像**，冷启动只付镜像拉取 + 模型加载的钱，不会像动态安装
方案那样每个新 worker 首次请求要等 10 分钟。

## 包含什么

- **基础镜像**：`paddlepaddle/paddle:3.2.0-gpu-cuda12.6-cudnn9.5`（官方 GPU 运行时）
- **模型**：`PP-OCRv6_medium_det` + `PP-OCRv6_medium_rec`，构建时从百度 BOS 拉取
- **PDF**：`pypdfium2` 逐页渲染到长边 1600px 后 OCR，与桌面端 pdfium 同源
- **入口**：标准 `runpod.serverless.start`

> 桌面客户端（linkly-ai-desktop-v3）跑的是 **small** 的 ONNX 版本；本镜像是云端
> **medium** 的 paddle 版本，识别质量更高，两者不共用权重文件。

## 部署

1. RunPod 控制台 → Serverless → New Endpoint
2. 选 **Build from GitHub repo**，指向本仓库
3. GPU 选 24GB（RTX 4090 / ADA_24），按下面的推荐配置填

### 推荐配置

| 项 | 值 | 理由 |
|---|---|---|
| Workers Min | **0** | 不测的时候零成本；压测前再临时调高 |
| Workers Max | 3 | 并发测试用 |
| Idle Timeout | 30s | 与 ocr-docker 的 5s 相比留一点余量，避免连续请求反复冷启动 |
| Container Disk | 5 GB | 与 ocr-docker 一致；镜像本身不占这个配额 |
| Scaler | REQUEST_COUNT / 2 | 队列里堆到 2 个请求就扩容 |
| CUDA | ≥ 12.6 | 基础镜像要求 |

## 调参（全部走环境变量，改完重启 worker 即可，不用重新构建）

| 变量 | 默认 | 说明 |
|---|---|---|
| `OCR_LIMIT_SIDE_LEN` | 1600 | 检测阶段长边上限，与桌面端 `OCR_RENDER_MAX_EDGE` 对齐 |
| `OCR_MAX_PIXELS` | 4000000 | 输入图超过 4MP 先等比缩小 |
| `OCR_REC_BATCH_SIZE` | 2 | 识别批大小 |
| `OCR_POOL_SIZE` | 2 | 单卡上的模型副本数 |
| `CONCURRENCY` | 2 | worker 内并发处理的请求数，应与 `OCR_POOL_SIZE` 一致 |
| `PDF_MAX_EDGE` | 1600 | PDF 页渲染的目标长边像素 |
| `PDF_MAX_PAGES` | 50 | 单个 PDF 最多处理多少页 |
| `MAX_INPUT_BYTES` | 10485760 | 输入大小上限（10MB） |
| `OCR_DEVICE` | gpu:0 | 改成 `cpu` 可在无卡机器上调试 |

换模型档位（medium ↔ small）走构建参数 `--build-arg OCR_DET_MODEL=` / `OCR_REC_MODEL=`，
因为权重是构建时下载的。

## 调用

输入接受 `image_url` / `image_base64` / `file_url` / `file_base64` / 裸 `image`，
PDF 和图片走同一个入口，按内容的 magic bytes 自动分流。

```bash
# 图片
curl -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"input": {"image_base64": "'"$(base64 -i page.png)"'"}}'

# PDF（同一个字段，直接塞 PDF 的 base64）
curl -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"input": {"file_base64": "'"$(base64 -i doc.pdf)"'"}}'
```

返回：

```json
{
  "markdown": "全文",
  "layout_json": [{"text": "...", "score": 0.99, "box": [...]}],
  "pages": [{"page_index": 0, "markdown": "...", "processing_ms": 472.07}],
  "meta": {
    "input_type": "pdf", "page_count": 4, "processing_ms": 1888.3,
    "total_ms": 2103.5, "worker_id": "...", "model_load_seconds": 12.4
  }
}
```

## 本地调试

无 GPU 也能验证输入解析和 PDF 渲染逻辑：

```bash
OCR_DEVICE=cpu python3 local_test.py path/to/file.pdf
```
