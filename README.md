# Jina Embedding & Reranker Server

OpenAI-compatible API server for Jina embeddings and reranking models.
## Note：
可将`custom_st.py` 放入 `\jinaai\jina-embeddings-v5-text-small` 下，连续进行相同任务时在本机获得1.27x的加速

## CPU 推理加速

在支持 AVX-512 BF16 和 oneDNN 的 CPU 上，默认使用 [BF16 推理实现](cpu_inference.py)。Embedding 只保留一份主干和各任务的 LoRA A、B 矩阵，按请求选择适配器，仍然分别计算 `W(x)` 和 `B(A(x))`。重排模型保留原有的 projector、分块、评分和排序逻辑。模型文件和接口不变，无需量化或重新下载。

- 启动时按小段映射本地单文件 `model.safetensors`，将共享输入的投影拼接并排成 oneDNN 使用的 BF16 布局。运行时无需为每个请求重复转换大矩阵。
- Embedding 在同一批内共享完全相同的 token 和有效长度，跳过右侧补齐位置的投影计算，按原顺序返回向量。不会跨请求保存文本或向量。
- 重排仅复用固定提示模板开头 96 个 token 的 K/V。每次核对前缀，查询和文档照常计算。两种服务在最后一次注意力计算之后，只对输出所需的位置运行剩余计算。
- Windows 上的 Python 3.11+ 默认用工作线程等待短合批窗口，降低事件循环计时粒度对单条请求延迟的影响。不同合批方式可能改变补齐宽度，原实现的 BF16 结果本身也会随之变化。

启动日志应分别出现 `embedding BF16 projections packed` 和 `reranker BF16 projections packed`。不支持的硬件、其他精度、`torch.compile` 或旧的 LoRA 合并池继续走原路径。检查点与转换条件不匹配时会记录警告并保留原模型。设置 `JINA_CPU_PACK=0` 可关闭模型优化，`JINA_HIGH_RES_BATCH_TIMER=0` 恢复事件循环定时器，修改后重启服务生效。

见 [本分支的 HTTP 对照、内存和一致性测试](bench/cpu_inference.md)。离线单元测试使用 `python -m unittest -v test_cpu_inference`，真实模型对照使用 `python bench/cpu_compare.py`。

Windows 上的 Ryzen 9 9900X 另有一套[可选的 C++ BF16 内核与实测记录](native_cpu/README.md)。默认关闭，需手动编译并设置 `JINA_CPU_NATIVE=1`。它复用现有主干和独立 LoRA 权重，不需要额外模型文件。

### 按需加载 LoRA

默认 `JINA_LORA_CACHE=resident` 让四套 LoRA 都常驻。检索为主时可用 `hot` 固定保留 `retrieval`，另外三个任务共用一个预留槽。打包权重占用从 196 MiB 降到 98 MiB，切换时另需 3.5 MiB 读缓冲。Windows 下可选 `hot-direct` 按需分配第二个槽并绕过系统文件缓存。

```powershell
$env:JINA_LORA_CACHE = "hot"
python jina_server.py --prepare-lora
python jina_server.py
```

离线准备步骤可省略，届时首次使用各冷任务会生成对应文件。详见[缓存策略、适用范围、验证和回退](bench/lora_cache.md)。

### 分词加速实验

默认关闭。设置 `JINA_FAST_TOKENIZERS=1` 后重启，日志出现 `fast tokenizers verified` 表示两套分词器都通过了启动对照。模型的特殊标记、补齐方向和截断长度各自独立。最大收益出现在远超截断长度的文档上，常规请求的分词时间占比较低。12 线程长提示词测试曾出现分数波动，详见[实测、限制与复现方法](bench/tokenizers.md)。移除该变量或设为 `0` 后重启即可恢复原路径。

## 历史基准（启用上述优化之前，Ryzen 9 9900X，BF16，12 线程）

默认配置（零额外内存）：

| 指标 | 优化前 | 默认配置 | 提升 |
|---|---|---|---|
| 串行单条 embedding（中位） | ~135 ms | 65–73 ms | **~1.9x** |
| 就绪后首请求延迟 | 135 ms | 74 ms | 1.8x |
| 批量 8 条（吞吐） | 34.8 texts/s | 43–47 texts/s | ~1.3x |
| 批量 32 条（吞吐） | 69.1 texts/s | 68–70 texts/s | 持平（前向 GEMM 主导，固定开销占比小） |
| 8 并发客户端（RPS） | 44.6 | 45–46 | ~持平（服务端批量时间 -25%，被客户端开销压缩） |
| Rerank 8/32 docs | 254 / 906 ms | 279–297 / 896–948 ms | 持平（前向级 -2~4%，运行噪声内） |
| 就绪时间 | 12.4 s | 13.2 s | +0.8 s（全任务预热） |

默认配置的优化手段（全部 PyTorch + 运行时任务切换，无内存代价）：

1. **短路 SentenceTransformers 每请求的 `.to()/.eval()` 全树扫描**：`encode()` 每次调用遍历 ~4.6k 个子模块（单条 -17ms、10 条批量 -21ms，实测）。默认对 PEFT 模型做实例级 no-op 绑定。
2. **reranker 直连主干**：运行时补丁绕过 lm_head 与全部 29 层 hidden states 的物化（仅用最后一层），~3% 前向提速，分数逐位一致；不修改模型目录文件，重新下载模型后依然生效。
3. **动态批处理窗口 5 ms → 2 ms**：串行 -3 ms；2 ms 相对 0 ms 在 8 并发下保留突发合并成批（RPS +42%）。
4. **启动序列**：retrieval 两种 prompt + 32 条批量 + 两种 rerank 块形状预热，首请求免冷路径。

可选加速（`JINA_LORA_MERGE=1`，**+4.8 GB 内存**，96 GB 机器无压力）：

| 指标 | 默认配置 | LORA_MERGE=1 |
|---|---|---|
| 串行单条 | 65–73 ms | 48–76 ms |
| 批量 8 条 | 43–47 texts/s | 49–63 texts/s |
| 批量 32 条 | 68–70 texts/s | 83–90 texts/s |
| 8 并发 RPS | 45–46 | 52–80 |
| 就绪时间 | 13.2 s | 14.0 s |

原理：**按任务预合并 LoRA（TaskModelPool）**——启动时把 4 个任务的 LoRA 适配器分别合并成独立的纯 Qwen3 主干副本，推理时 `set_adapter` 退化为指针切换。未合并 PEFT 每层 7 个模块有 wrapper 分发与额外 matmul（裸前向串行 3.0x、批量 1.7x），但合并副本越多、上述 `.to()/.eval()` 扫描越贵，因此 pool 内置了同样的扫描短路。合并质量：嵌入 cosine ≥ 0.9998，检索排序 Spearman 0.9998。retrieval 同步合并后即就绪，其余任务后台合并（各 ~1.5 s，期间走 PEFT 回退，输出等价）。

torch.compile 结论（已充分探索，默认关闭）：本机需 `PYTHONUTF8=0` + `CXX=<MSVC cl.exe>` + `TORCHINDUCTOR_VEC_ISA_OK=1` + `INCLUDE/LIB` 才能编译（全局 `CXX` 指向的 g++ 已损坏、GBK 输出解码崩溃、omp.h 缺失）。打通后生成的内核在 MSVC 上有语法错误，且 profile 显示可融合算子仅占 ~10%（GEMM 占 56-69%），收益上限 5-15%，不值得引入。详见 `bench/compile_ceiling.py` 与 `bench/merged_variants.py`。

## CPU Settings

默认 CPU 参数：BF16、12 个计算线程、2 个 interop 线程、embedding 动态批处理 `2 ms / 32`、rerank block `16`、LoRA 按任务预合并**关闭**（内存与基线相同）。

可按需覆盖：

```powershell
$env:JINA_TORCH_THREADS = "12"
$env:JINA_TORCH_INTEROP_THREADS = "2"
$env:JINA_MODEL_DTYPE = "bfloat16"
$env:JINA_EMBEDDING_BATCH_WINDOW_MS = "2"
$env:JINA_EMBEDDING_BATCH_MAX_SIZE = "32"
$env:JINA_RERANKER_BLOCK_SIZE = "16"
$env:JINA_CPU_PACK = "1"
$env:JINA_HIGH_RES_BATCH_TIMER = "1"
$env:JINA_LORA_MERGE = "0"          # 1 = 按任务预合并 LoRA：串行再 -30%，代价 +4.8 GB 常驻内存
```

## Features

- **Embedding**: jina-embeddings-v5-text-small (with LoRA task adapters)
- **Reranking**: jina-reranker-v3
- **OpenAI-compatible API**: Works with existing OpenAI client libraries
- **Task-adaptive embeddings**: Switch LoRA adapter per request (`retrieval`, `text-matching`, `clustering`, `classification`)

## Installation

```bash
uv sync

Fetch_Models.bat  #This is for windows, it contains two 'hf download' commands, adapt for linux accordingly
```

## Usage

Start the server:

```bash
uv run jina_server.py
```

Or activate the virtual environment:

```bash
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python jina_server.py
```

## API Endpoints

### `POST /v1/embeddings`

Create embeddings for input text. Supports task-adaptive LoRA adapters.

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input` | `string \| string[]` | *(required)* | Text(s) to embed |
| `task` | `string` | `"retrieval"` | Task adapter: `retrieval`, `text-matching`, `clustering`, `classification` |
| `prompt_name` | `string` | `null` | Required when `task="retrieval"`: `"query"` or `"document"` |
| `model` | `string` | `"jina-embeddings-v5-text-small"` | Model name |
| `batch_size` | `int` | `32` | Processing batch size (1–128) |

#### Examples

Retrieval (query side):

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "What is machine learning?", "task": "retrieval", "prompt_name": "query"}'
```

Retrieval (document side):

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "Machine learning is a field of AI...", "task": "retrieval", "prompt_name": "document"}'
```

Text matching:

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["Hello", "Hi"], "task": "text-matching"}'
```

Classification:

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "This product is great!", "task": "classification"}'
```

Clustering:

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["neural networks", "monetary policy"], "task": "clustering"}'
```

### `POST /v1/rerank`

Rerank documents based on query relevance.

```bash
curl http://localhost:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is machine learning?",
    "documents": ["Doc 1", "Doc 2"],
    "top_n": 3
  }'
```

### `GET /v1/models`

List available models.

### `GET /`

Health check endpoint.

## Testing

Run the test suite:

```bash
uv run test_server.py
```
## WIP:
I'm telling my opencode to implement avx512 for my 9900x rig, brb

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)
