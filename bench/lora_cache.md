# 单主干的 LoRA 常驻与按需加载

目标模型是 jina-embeddings-v5-text-small。服务以请求指定的任务选择一套 LoRA。这里借用热专家常驻、冷专家按需换入的做法，路由不依赖 token 或模型预测。主干和 LoRA 的 A、B 矩阵仍然分开计算，沿用原来的 BF16 舍入顺序。rerank 使用独立模型。

## 模式

| JINA_LORA_CACHE | 常驻的 LoRA 数据 | 适用负载 |
| --- | --- | --- |
| `resident`，默认 | 四套共 196 MiB | 高频交替使用多个任务，优先切换延迟 |
| `hot` | retrieval 49 MiB，启动时预留 49 MiB 的复用槽 | 检索为主，允许系统缓存文件页 |
| `hot-direct` | retrieval 49 MiB，首次访问其他任务时再分配 49 MiB | Windows 下希望减少系统文件缓存，能接受物理读盘的延迟和波动 |

`retrieval.query` 和 `retrieval.passage` 共用固定槽。另一个槽只保留最近使用的一套 `text-matching`、`clustering` 或 `classification`，其中 `separation` 映射到 `text-matching`。检索不会驱逐冷任务。切换期间，两个 I/O 线程各借用 1.75 MiB 对齐缓冲。表中不含这些暂存区、主干、激活、系统缓存和分配器开销。

`hot` 允许系统缓存三份文件的页面，最热时可能多占约 147 MiB 可回收内存。进程工作集的降幅不能直接当作全机可用内存的增幅。`hot-direct` 绕过 Windows 文件缓存读取数据区，文件头、生成文件和异常恢复仍可能经过文件系统缓存。

## 使用与回退

在仓库根目录用已装好依赖的 Python 运行。需要本地模型、CPU BF16 和原有的 oneDNN 打包路径。可独立于原生 DLL 及双 CCD 开关使用。

```powershell
$env:JINA_CPU_PACK = "1"
$env:JINA_LORA_MERGE = "0"
$env:JINA_TORCH_COMPILE = "0"
$env:JINA_MODEL_DTYPE = "bfloat16"
$env:JINA_LORA_CACHE = "hot"
python jina_server.py --prepare-lora
python -m uvicorn jina_server:app --host 127.0.0.1 --port 8017
```

- 离线准备只加载 embedding 模型并创建或校验缓存，完成即退出。默认在仓库的 `build/lora/` 下写三个文件，每套为 49 MiB 数据加 4 KiB 文件头。可通过 `JINA_LORA_CACHE_DIR` 指定服务专用的本地缓存目录。准备和运行使用相同的目录、检查点及推理环境。
- 可省略准备步骤。每个任务第一次用到时，服务会从本地 safetensors 读取并打包缺失的文件，首次延迟会更高。即使已经离线准备，每个进程首次使用冷任务仍可能发生物理 I/O。`hot` 只提前分配槽位，不会提前激活冷任务。
- 启动日志中的 `Hot LoRA: retrieval pinned` 表示启用成功。模型配置或打包不兼容时，服务记录告警并重新加载完整模型。可将 `JINA_LORA_CACHE` 改回 `resident` 并重启以回退。缓存目录中的文件不影响常驻模式。
- 预打包文件只在本机受信任目录中使用。服务根据原始文件的路径、文件标识、大小、时间戳、模型配置、PyTorch 构建及 oneDNN 布局识别缓存。启动时只读冷任务的配置及缓存头。替换源权重后需重启。若更新方式可能保留原文件标识和时间戳，应使用新缓存目录重新生成。
- 每层读取完成后先核对 SHA-256，再写入独立的 oneDNN 张量。CPU 原生内核和 PyTorch 回退共用这些张量。缓存缺失、截断或校验失败会等待所有读操作结束，再从原始权重恢复。无法持久化时服务仍可使用本次成功打包的权重，离线准备命令则会报告错误。源数据无法验证时当前请求失败，半成品不会被标记为命中。

## 调度

单次推理期间受已有的 `embedding_lock` 保护。每次缺失时两个读线程按奇偶层并行预取，计算线程只等待下一层所需的权重。28 层成功后才发布新的缓存项。只命中检索或已驻留任务时，不会创建读线程。

在线与文件批处理先执行检索和当前已加载的任务，再按首次出现的顺序处理其他任务。同一任务的不同提示词组保持相邻，原有分词、批大小及输入归属不变。文件结果沿用 `custom_id` 排序。已开启双 CCD 混合批处理时，同一前向最多包含一套非检索权重。超过此限制时，可以先合批已驻留的组，再按任务处理其余请求。

## 复测

```powershell
python -m unittest -v test_cpu_inference test_native_cpu test_lora_cache
python bench/cpu_compare.py --lora-cache hot --native --tag hot --runs 2 --cases query match cluster classify alias clients8 rank1
python bench/cpu_compare.py --lora-cache hot-direct --tag direct --runs 2 --cases query match cluster classify alias clients8 rank1
python bench/native_pairs.py --switches --cases query --runs 5 --pause 0.275 --output bench/results/hot_switch.json
```

前两条 HTTP 对照命令分别在独立进程运行全常驻和指定模式。加 `--native` 时两边都启用本地 DLL，不加时两边都只使用打包的 PyTorch。最后一条命令需先[构建原生内核](../native_cpu/README.md)，沿用当前的 `JINA_LORA_CACHE`。切换探针区分固定槽、动态槽命中和换入，缓存计数按模型前向统计，一个 HTTP 请求可以有多次前向。双 CCD 与混合合批的额外约束见[双 CCD 实验记录](../native_cpu/CCD.md)。

## 本机测试记录

2026-12-29，Windows 11、Ryzen 9 9900X、PyTorch 2.11.0+cpu、D 盘 NVMe。以下结果只代表本机隔离测试。没有改变常驻服务或操作系统的亲和性设置。

**任务切换**使用普通原生内核，双 CCD 开关关闭。12 个计算线程、2 个互操作线程，`KMP_AFFINITY=granularity=fine,scatter`，`KMP_BLOCKTIME=1`。每次请求完成后等 275 ms，使用同一条英文短句，轮换四个任务 5 轮，每次立即安排同任务对照，间隔相同。在每个模式下有 5 次切到检索、15 次切到其他任务。记录本机 HTTP 首个响应体字节的时间，包含批处理等待、推理和 HTTP 开销，单位为 ms。

| 模式 | 切到检索 P50 | 切到其他任务 P50 | 切到其他任务 P90 | 再次使用该任务 P50 |
| --- | ---: | ---: | ---: | ---: |
| resident | 30.1 | 30.2 | 32.1 | 30.1 |
| hot | 30.9 | 40.2 | 46.1 | 30.0 |
| hot-direct | 29.9 | 75.0 | 95.4 | 29.8 |

表中权重已预打包，测试前已走过各任务。两种单槽模式均没有现场重建。单槽切到其他任务时均需换入，`hot` 可能命中系统缓存。文件页被回收后、磁盘忙或长时间空闲后，耗时可能更高。样本较少，P90 仅供参考。

**首次分配**另用已预打包的文件做了两轮启动顺序相反的测试，均允许复用文件页。首次冷任务响应从按需分配的 68.8、67.5 ms 降至启动预留的 38.1、48.1 ms。槽位预留本身增加约 18 ms 启动时间。每轮只测一次首次访问，实际耗时仍受磁盘状态影响。

**内存与一致性**另使用单线程、两个独立进程，避免把同一进程内的参考权重或分配器保留量计作优化收益。普通原生内核的 13 个 HTTP 场景中，`resident` 和 `hot` 的工作集峰值分别为 2707.6 和 2552.2 MiB，采样最大私有提交量分别为 3537.3 和 3388.9 MiB。关闭原生内核后还对照了 `resident` 和 `hot-direct` 的 8 个场景。这两组对照的响应去除耗时后均一致。进程内存结果包含 rerank、分词、运行时和临时张量，不能据此保证每台机器的降幅。

另用独立回环服务核对了权重与响应哈希，覆盖四套打包权重、任务别名、长输入回退、分批和并发切换。文件批处理相对 `88c18f1` 验证了 3 轮各 9 行的输入，每轮有 1 行故意使用无效任务。另有 8 个在线请求与其中两轮并发执行。排除动态响应 ID 和耗时后，向量、错误和排序均一致。

**混合批处理**另在启用双 CCD 与跨任务合批后复测。四个不同任务并发到达时，4 轮均合并了已经驻留的两组，其余任务分别执行。相比同一 `hot` 进程关闭混合合批，全部完成时间中位数从 130.1 降到 108.3 ms，首个响应从 28.8 增到 33.7 ms。双 CCD 是独立的可选实验，仍受原有长序列保护及硬件稳定性限制。
