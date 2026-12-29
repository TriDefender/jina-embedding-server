# Windows CPU 的可选 BF16 内核

这个后端只用于仓库内的两套 Qwen3 检查点。它保留现有 HTTP 接口、分词、重排分块和打分逻辑。Embedding 仍然只有一份主干，四套 LoRA 的 A 和 B 分开存放。权重和中间结果沿用 BF16，点积按原路径使用 FP32 累加。没有量化、权重合并或第二份模型。

**默认关闭。** 测试机曾在不同版本的测试期间发生 Windows 蓝屏，最近一次记录为 `0x139`。原因尚未确认。下方数据来自隔离测试，不代表默认 12 线程的表现或长期稳定性。确定机器稳定之前，不建议将实验开关加入开机任务。

另有一条[针对双 CCD 的 12 线程实验路径](CCD.md)，使用单独的 `JINA_CPU_CCD` 和 `JINA_CPU_CCD_BATCH` 开关。下文描述原有内核。双 CCD 的适用范围、长序列回退、内存告警和对照数据见实验记录。

## 启用和回退

已验证的环境是 Windows x64、Ryzen 9 9900X、PyTorch `2.11.0+cpu` 官方 CPU 轮子以及 MinGW-w64 g++ 15.2。加载器会核对 CPU、AVX-512 BF16 等指令、PyTorch 版本和构建提交。原生代码使用该轮子附带的 `libiomp5md.dll`，不创建额外的计算线程池，不设置 CPU 亲和性。

在仓库根目录使用现有虚拟环境。下例用本机临时端口启动验证服务，避免占用现有 8000 端口。

```powershell
$env:JINA_TORCH_THREADS = "1"
$env:JINA_TORCH_INTEROP_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m native_cpu.build
.\.venv\Scripts\python.exe -m unittest -v test_cpu_inference test_native_cpu

$env:JINA_CPU_NATIVE = "1"
.\.venv\Scripts\python.exe -m uvicorn jina_server:app --host 127.0.0.1 --port 8017
```

- `JINA_CPU_NATIVE=0` 或未设置时保留已有的打包推理。`JINA_CPU_NATIVE=torch` 只启用对齐后的查询裁剪与短重排尾部裁剪，用于区分这部分收益。
- `JINA_CPU_NATIVE=1` 需同时满足已有的 `JINA_CPU_PACK` 条件。修改开关后重启服务。源码或编译参数有变化时重新构建。服务本身不会运行编译器。DLL 位于被 Git 忽略的 `native_cpu/build/`。
- 两个模型分别自检。应看到两条 `Jina native BF16 model check passed`。不支持的环境、缺失的 DLL 或不通过的启动检查会保留 PyTorch 路径。未编译或不支持当前平台时，原生单元测试会跳过，检查测试日志确认没有跳过。
- 这些检查能捕获布局或计算不符，无法在进程内从硬件故障或原生访问冲突中恢复。

## 计算和数值边界

1. `projections.cpp` 直接借用 oneDNN 打包过的 BF16 权重。每次先按已有 K 分块做点积，分别舍入 `W(x)`、`A(x)` 和 `B(A(x))` 后相加。输入最多 128 行时使用原生投影，更大矩阵仍走 oneDNN。单行投影和多行投影的 K 分块不同。
2. `norm.cpp` 复用 QKV 的新输出缓冲区做 Q/K 归一化和旋转位置编码。归一化的求和顺序与当前 Windows 构建对齐，保留各次 BF16 舍入。参考 [PyTorch 2.11 的浮点求和实现](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cpu/SumKernel.cpp)。
3. `attention.cpp` 对 16 个查询头、8 个 K/V 头和 128 维头执行因果注意力，两个查询头共用打包的 K/V。跳过未来位置和填充，但保留原始宽度决定的 512 列分块以及 P × V 的分段累加。非整块尾部最多 16 个查询由 ATen 计算。工作区在一次前向的 28 层间复用，请求之间独立。参考 [PyTorch CPU 注意力实现](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp)和 [PyTorch 许可](LICENSE-PyTorch.txt)。
4. 重排保留 96 个通用模板位置，再为 1、2、3、4、8 和 16 篇的固定模板预计算少量 K/V，共增加约 13.78 MiB。每次按完整 token 片段匹配。对宽度在 193 至 384 之间的序列，最多复用首个矩阵分块的长度，即 `floor(width / 2)`。只在启动时用固定模板生成缓存，不保存请求中的查询、文档或结果。
5. 针对行数、形状和步幅不满足条件的算子，回到 PyTorch 实现。保持相同请求分组和原始补齐宽度很重要，分组本身可能改变当前 BF16 基准结果。

## 本机验证记录

比较基线为 `2ccd664` 的 CPU BF16 打包算法。两边均使用一份主干和独立 LoRA、相同的分词与合批窗口。计时不包括启动或预热。对解析后的完整响应只去掉 `usage.elapsed_time`，逐元素比较向量、重排分数、索引顺序及其他字段。

### 两线程，独立进程

Process Lasso 已停止，可用 24 个逻辑处理器。每个场景预热一轮，再记录 5 轮客户端 HTTP 总耗时的中位数。23 个场景里 20 个更快，3 个更慢。每个场景各自的重复响应稳定，两条路径的响应也与先前保存的未打包基准相同。两次运行在不同时间段，后半程的延迟波动较大，不能仅依此判定并发场景的长期收益。

| 场景 | 现有打包版 ms | 原生版 ms | 速度比 |
|---|---:|---:|---:|
| `query` | 51.78 | 31.70 | 1.63× |
| `passage` | 120.29 | 95.08 | 1.27× |
| `match` | 114.32 | 92.48 | 1.24× |
| `cluster` | 106.27 | 93.40 | 1.14× |
| `classify` | 121.15 | 92.64 | 1.31× |
| `alias` | 110.91 | 93.76 | 1.18× |
| `batch8` | 278.78 | 251.48 | 1.11× |
| `batch32` | 1207.18 | 1040.85 | 1.16× |
| `repeat32` | 275.41 | 278.92 | 0.99× |
| `skew` | 920.66 | 440.51 | 2.09× |
| `split` | 402.75 | 336.44 | 1.20× |
| `long` | 2422.30 | 1297.58 | 1.87× |
| `rank1` | 141.93 | 83.26 | 1.70× |
| `rank4` | 311.79 | 276.62 | 1.13× |
| `rank8` | 614.12 | 480.81 | 1.28× |
| `rank17` | 1463.32 | 1211.50 | 1.21× |
| `rank7` | 652.21 | 523.31 | 1.25× |
| `rank32` | 2562.72 | 2234.05 | 1.15× |
| `rankCN` | 842.72 | 712.49 | 1.18× |
| `rankLong` | 3385.50 | 2635.72 | 1.28× |
| `queries8` | 100.31 | 121.47 | 0.83× |
| `query4` | 44.45 | 35.10 | 1.27× |
| `clients8` | 102.93 | 144.40 | 0.71× |

| Windows 进程内存指标 | 现有打包版 MiB | 原生版 MiB |
|---|---:|---:|
| 峰值工作集 | 2918.5 | 2797.3 |
| 峰值提交量 | 4685.6 | 4715.1 |
| 请求结束时采样的最大私有提交量 | 3930.1 | 3746.1 |

### 单线程，交替对照

系统重启后 Process Lasso 已恢复，两个路径的逻辑处理器掩码均为 1、3、5 至 23 的奇数位。使用独立回环端口、同一进程、相同的权重、HTTP 长连接和 550 ms 请求间隔。每个场景每种路径预热一轮，之后按相反顺序交替运行 3 对，取中位数。`clients8` 从提交 8 个请求起计时到最后一个客户端完成解析。结果只适用于本次设置，不能和上表跨线程比较。

| 场景 | 现有打包版 ms | 原生版 ms | 速度比 |
|---|---:|---:|---:|
| `query` | 60.82 | 46.38 | 1.31× |
| `repeat32` | 545.50 | 527.91 | 1.03× |
| `rank1` | 278.63 | 105.31 | 2.65× |
| `queries8` | 167.19 | 132.23 | 1.26× |
| `clients8` | 199.53 | 175.33 | 1.14× |

原生路径按 retrieval、text-matching、clustering、classification 的顺序轮换，使用同一段短文本。每次切换后再发一次相同请求，12 对响应都与相应任务的基准一致。从发送请求到第一个响应体字节，切换后中位数为 39.19 ms，同任务为 37.21 ms，每对差值的中位数为 1.79 ms。这里包含完整的非流式推理与本机 HTTP 开销。

### 复现

在已确认稳定的机器上使用仓库根目录中的虚拟环境。两个脚本都创建私有回环服务，不向正在使用的 8000 端口发送请求。第二个脚本仅在所有客户端返回后才切换后端。

```powershell
$env:JINA_TORCH_THREADS = "2"
$env:JINA_TORCH_INTEROP_THREADS = "1"
$env:OMP_NUM_THREADS = "2"
$env:OMP_THREAD_LIMIT = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
$env:RAYON_NUM_THREADS = "1"
$env:KMP_BLOCKTIME = "1"
$env:JINA_CPU_AFFINITY = "none"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe bench/cpu_compare.py --native --tag native_ab --runs 5 --pause 0.11

$env:JINA_TORCH_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:OMP_THREAD_LIMIT = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe bench/native_pairs.py --runs 3 --pause 0.55 --switches --cases query repeat32 queries8 clients8 rank1
```

完整对照完成后收紧了启用和回退条件，提前释放中间张量，并整理了投影索引实现。重新构建后，16 个离线测试全部通过，`query`、`match`、`rank1` 和 `clients8` 四个真实 HTTP 场景再次精确匹配。考虑到测试机的稳定性，没有重跑全部压力测试。
