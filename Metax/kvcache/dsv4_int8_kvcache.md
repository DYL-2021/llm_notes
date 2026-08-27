# SGLang DSV4 KV Cache INT8 调研


## 1. 先看结论：基础版本要改什么

### 1.1 最小 INT8 格式

基础版本复用当前 FP8 cache 的 448/64 维拆分和 64 维分组方式，但 INT8 使用 FP32 scale，不复用 UE8M0 scale：

```text
当前 FP8：448×FP8 NOPE + 64×BF16 RoPE + 7×UE8M0 scale + 1 B pad
目标 INT8：448×INT8 NOPE + 64×BF16 RoPE + 7×FP32 scale + 4 B pad

value area = 448 + 64×2 = 576 B/token
scale area = 7×4 + 4 = 32 B/token
total      = 576 + 32 = 608 B/token
```

量化按 64 维一组，448 维共 7 组：

```text
scale     = max(1e-4, max(abs(x_group))) / 127
q         = clamp(round(x_group / scale), -127, 127)
x_restore = BF16(q) × FP32(scale)
```

FP32 scale 避免了 UE8M0 只能表达 2 的幂所造成的额外量化误差，也与当前 DSV4 INT8 index cache 的 `absmax / 127 + FP32 scale` 数值方式一致。INT8 保留 576 B value area 的组织方式，但 scale stride、page bytes 和读写 offset 必须从 FP8 的 8 B/token 改为 32 B/token。

### 1.2 必要改动清单

| 序号 | 改动 | 目的 | 主要文件 |
|---:|---|---|---|
| 1 | 开放 `--kv-cache-dtype int8` | 让配置进入 INT8 分支 | `server_args.py`、`deepseek_v4_hook.py`、`model_runner.py` |
| 2 | INT8 使用 608 B packed pool | 正确分配 SWA/C4/C128 buffer | `deepseek_v4_memory_pool.py`、`pool_configurator.py` |
| 3 | SWA fused INT8 写入 | 当前 token 的 KV 能写入 SWA | `main_norm_rope.cuh`、`elementwise.py` |
| 4 | C4/C128 fused INT8 写入 | 压缩 KV 能写入 main cache | `compressor_v2.py`、`compress.py`、`fused_norm_rope_v2.cuh` |
| 5 | Prefill INT8 读取/反量化 | 复用当前 BF16 sparse prefill attention | `dequant_k_cache.py`、`deepseek_v4_backend.py` |
| 6 | Decode FlashMLA INT8 loader | Decode 直接消费 INT8 cache | `deepseek_v4_backend.py`、`flash_mla.py`、扩展 schema、FlashMLA CUDA |
| 7 | 主 cache 与 index cache 解耦 | 防止用 index 环境变量解释主 cache | `index_buf_accessor.py`、`compressor_v2.py` |
| 8 | 最小正确性测试 | 验证写入、反量化和 attention 结果 | DSV4 kernel/attention tests |

### 1.3 建议实现顺序

```text
① 定义 INT8 reference quant/dequant 和 608 B 格式
                      ↓
② 参数解析 + pool 分配 + 容量计算
                      ↓
③ SWA fused INT8 写入，完成写后反量化校验
                      ↓
④ C4/C128 fused INT8 写入，完成写后反量化校验
                      ↓
⑤ Prefill INT8 dequant，跑通 prefill attention
                      ↓
⑥ FlashMLA 增加 INT8 loader，跑通 decode attention
                      ↓
⑦ BF16/FP8 回归 + INT8 端到端正确性测试
```

不要一开始同时修改所有 CUDA kernel。先建立 reference quant/dequant，之后每完成一个写入 kernel，立即读取同一块 cache 并与 reference 比较。

## 2. 先理解现有 KV cache 和 attention

### 2.1 当前有哪些 cache

DSV4 不是传统的多 head K/V cache。每个逻辑 token 保存一份 512 维 latent KV：

```text
512-d latent KV
├─ 448-d NOPE：参与普通 QK 计算，也是量化主体
└─ 64-d RoPE：应用位置编码，FP8 cache 中仍保存为 BF16
```

[`DeepSeekV4TokenToKVPool`](python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L471) 管理四类 cache：

```mermaid
flowchart TD
    P[DeepSeekV4TokenToKVPool]
    P --> SWA[SWA main cache<br/>每个 token 一项，窗口 128]
    P --> C4[C4 main cache<br/>每 4 token 压缩一项]
    P --> C128[C128 main cache<br/>每 128 token 压缩一项]
    P --> IDX[C4 index cache<br/>每个 C4 一项，当前已支持 INT8]
```

主 INT8 cache 指前三项：SWA、C4、C128。Index cache 已有独立 INT8 路径，本次不改变其检索算法。

### 2.2 BF16、现有 FP8 与目标 INT8 的具体布局

三种格式都表示同一份 512 维 latent KV：

```text
logical KV[512]
├── NOPE[448]
└── RoPE[64]
```

区别在于 NOPE 的存储类型、是否有 scale，以及 page 内的排布方式。

| 格式 | 448-d NOPE | 64-d RoPE | Scale | 逻辑大小 |
|---|---|---|---|---:|
| BF16 | 448×BF16 | 64×BF16 | 无 | 1024 B/token |
| 现有 FP8 | 448×FP8 | 64×BF16 | 7×UE8M0 + 1 B pad | 584 B/token |
| 目标 INT8 | 448×INT8 | 64×BF16 | 7×FP32 + 4 B pad | 608 B/token |

#### 2.2.1 BF16：每个 token 连续保存 512 个 BF16

BF16 没有量化 scale。一个 token 的 512 个元素连续存放：

```text
一个 BF16 token，1024 B

byte offset
0                                                        896             1024
│                                                         │                │
├─────────────────────────────────────────────────────────┼────────────────┤
│                   NOPE: 448 × BF16                      │ RoPE: 64×BF16 │
│                        896 B                            │     128 B      │
└─────────────────────────────────────────────────────────┴────────────────┘
```

一个 page 中的 token 也是连续的：

```text
BF16 page，P = page_size

┌──────────────┬──────────────┬─────┬──────────────┐
│ token 0      │ token 1      │ ... │ token P-1    │
│ 512×BF16     │ 512×BF16     │     │ 512×BF16     │
│ 1024 B       │ 1024 B       │     │ 1024 B       │
└──────────────┴──────────────┴─────┴──────────────┘

page bytes = P × 1024
```

物理 tensor 可以理解为：

```text
dtype = torch.bfloat16
shape = [num_pages, page_size × 512]
```

#### 2.2.2 现有 FP8：value 区和 scale 区分开存放

FP8 只量化 448 维 NOPE，64 维 RoPE 仍然保存为 BF16。448 维按 64 维一组，共 7 组：

```text
NOPE[448]
├── group 0: dim   0..63   → 64×FP8 + 1×UE8M0 scale
├── group 1: dim  64..127  → 64×FP8 + 1×UE8M0 scale
├── group 2: dim 128..191  → 64×FP8 + 1×UE8M0 scale
├── group 3: dim 192..255  → 64×FP8 + 1×UE8M0 scale
├── group 4: dim 256..319  → 64×FP8 + 1×UE8M0 scale
├── group 5: dim 320..383  → 64×FP8 + 1×UE8M0 scale
└── group 6: dim 384..447  → 64×FP8 + 1×UE8M0 scale
```

从逻辑 token 看：

```text
一个 FP8 token，逻辑大小 584 B

value 部分，576 B
┌──────────────────────────────────────────────┬───────────────────┐
│            NOPE: 448 × FP8                  │ RoPE: 64 × BF16   │
│                 448 B                       │      128 B        │
└──────────────────────────────────────────────┴───────────────────┘

scale 部分，8 B
┌────┬────┬────┬────┬────┬────┬────┬─────┐
│ S0 │ S1 │ S2 │ S3 │ S4 │ S5 │ S6 │ pad │
│1 B │1 B │1 B │1 B │1 B │1 B │1 B │1 B  │
└────┴────┴────┴────┴────┴────┴────┴─────┘
```

但物理 page 不是按照 `[token0 的 584 B][token1 的 584 B]...` 排列，而是先保存整个 page 的 value，再保存整个 page 的 scale：

```text
现有 FP8 page，P = page_size

page_base
│
├── value area：P × 576 B
│   ┌──────────────┬──────────────┬─────┬──────────────┐
│   │ token0 value │ token1 value │ ... │ tokenP-1 val │
│   │    576 B     │    576 B     │     │    576 B     │
│   └──────────────┴──────────────┴─────┴──────────────┘
│
├── scale area：P × 8 B
│   ┌──────────────┬──────────────┬─────┬──────────────┐
│   │ token0 scale │ token1 scale │ ... │ tokenP-1 scl │
│   │      8 B     │      8 B     │     │      8 B     │
│   └──────────────┴──────────────┴─────┴──────────────┘
│
└── page-end padding：将整个 page 向上对齐到 576 B
```

地址公式为：

```text
value_addr = page_base + token_offset_in_page × 576
rope_addr  = value_addr + 448

scale_area = page_base + page_size × 576
scale_addr = scale_area + token_offset_in_page × 8

page_bytes = ceil_div(page_size × 584, 576) × 576
```

#### 2.2.3 目标 INT8：保持 576 B value 区，scale 改为 FP32

目标 INT8 同样只量化 448 维 NOPE，分组仍然是 7×64；区别是每组使用准确的 FP32 scale：

```text
NOPE[448]
├── group 0: 64×INT8 + 1×FP32 scale
├── group 1: 64×INT8 + 1×FP32 scale
├── group 2: 64×INT8 + 1×FP32 scale
├── group 3: 64×INT8 + 1×FP32 scale
├── group 4: 64×INT8 + 1×FP32 scale
├── group 5: 64×INT8 + 1×FP32 scale
└── group 6: 64×INT8 + 1×FP32 scale
```

从逻辑 token 看：

```text
一个 INT8 token，逻辑大小 608 B

value 部分，576 B
┌──────────────────────────────────────────────┬───────────────────┐
│            NOPE: 448 × INT8                 │ RoPE: 64 × BF16   │
│                 448 B                       │      128 B        │
└──────────────────────────────────────────────┴───────────────────┘

scale 部分，32 B
┌──────┬──────┬──────┬──────┬──────┬──────┬──────┬─────────┐
│ S0   │ S1   │ S2   │ S3   │ S4   │ S5   │ S6   │ padding │
│ FP32 │ FP32 │ FP32 │ FP32 │ FP32 │ FP32 │ FP32 │   4 B   │
│ 4 B  │ 4 B  │ 4 B  │ 4 B  │ 4 B  │ 4 B  │ 4 B  │         │
└──────┴──────┴──────┴──────┴──────┴──────┴──────┴─────────┘
```

目标 page 同样采用 value/scale 分区：

```text
目标 INT8 page，P = page_size

page_base
│
├── value area：P × 576 B
│   ┌──────────────┬──────────────┬─────┬──────────────┐
│   │ token0 value │ token1 value │ ... │ tokenP-1 val │
│   │    576 B     │    576 B     │     │    576 B     │
│   └──────────────┴──────────────┴─────┴──────────────┘
│
├── scale area：P × 32 B
│   ┌──────────────┬──────────────┬─────┬──────────────┐
│   │ token0 scale │ token1 scale │ ... │ tokenP-1 scl │
│   │ 7×FP32+pad   │ 7×FP32+pad   │     │ 7×FP32+pad   │
│   │     32 B     │     32 B     │     │     32 B     │
│   └──────────────┴──────────────┴─────┴──────────────┘
│
└── page-end padding：基础版本继续向上对齐到 576 B
```

地址公式为：

```text
value_addr = page_base + token_offset_in_page × 576
rope_addr  = value_addr + 448

scale_area = page_base + page_size × 576
scale_addr = scale_area + token_offset_in_page × 32
group_scale_addr = scale_addr + group_id × 4

page_bytes = ceil_div(page_size × 608, 576) × 576
```

#### 2.2.4 三种 pool 的 page 大小示例

SWA、C4、C128 使用相同 token 格式，但 page size 不同。按当前 BF16/FP8 实现和上述 INT8 对齐规则：

| Pool | Page size | BF16 page bytes | FP8 page bytes | 目标 INT8 page bytes |
|---|---:|---:|---:|---:|
| SWA | 256 | 262,144 | 149,760 | 156,096 |
| C4 | 64 | 65,536 | 37,440 | 39,168 |
| C128 | 2 | 2,048 | 1,728 | 1,728 |

注意，C128 的 page size 只有 2。FP8 和目标 INT8 的逻辑数据大小不同，但按 576 B 对齐后物理 page 都是 1,728 B。这是基础版本沿用当前对齐规则的结果。

### 2.3 SWA、CSA、HCA 如何使用这些 cache

| Attention 类型 | 使用的 main cache | 检索方式 |
|---|---|---|
| SWA | SWA | 读取最近 128 个原始 token |
| CSA | SWA + C4 | Indexer 从 C4 中选择 top-512 |
| HCA | SWA + C128 | C128 数量少，直接读取全部历史项 |

当前 43 层可理解为：

```text
2 个纯 SWA 层
21 个 CSA 层：SWA + C4 + Indexer
20 个 HCA 层：SWA + C128
```

### 2.4 一层 attention 的完整数据流

模型层入口是 [`MqaAttentionBase.forward()`](python/sglang/srt/models/deepseek_v4.py#L1047)。

```mermaid
flowchart TD
    X[hidden states] --> QP[Q projection]
    QP --> QNR[Q RMSNorm + RoPE]
    QNR --> Q[BF16 Q]

    X --> KVP[WKV projection]
    KVP --> KV[512-d latent KV]
    KV --> SW[KV RMSNorm + RoPE + 写 SWA]

    KV --> C4P[C4 compressor]
    C4P --> C4W[写 C4 main cache]
    C4P --> IW[写 C4 index cache]

    KV --> C128P[C128 compressor]
    C128P --> C128W[写 C128 main cache]

    IW --> TOPK[INT8 index MQA + top-k]
    SW --> ATT[Attention backend]
    C4W --> ATT
    C128W --> ATT
    TOPK --> ATT
    Q --> ATT
    ATT --> O[attention output]
```

这里有三个主 KV 写入目标，但只有两类写入算子：

1. 当前 token 写 SWA：`fused_k_norm_rope_flashmla`；
2. 压缩完成的 C4/C128 写入：`compress_norm_rope_store` → `fused_norm_rope_flashmla`。

### 2.5 Prefill 和 decode 的读取差异

```mermaid
flowchart LR
    CACHE[INT8 packed<br/>SWA/C4/C128]
    CACHE -->|Prefill| DEQ[dequantize_k_cache_paged]
    DEQ --> BF16[BF16 workspace]
    BF16 --> PA[flash_mla_sparse_fwd]

    CACHE -->|Decode| LOAD[FlashMLA INT8 tile loader]
    LOAD --> DA[split-K sparse MLA]
```

- Prefill 当前已有“packed cache → BF16 workspace → sparse attention”的结构，所以只需给 dequant kernel 增加 INT8 分支。
- Decode 当前 FlashMLA 直接读取 cache，所以必须让 FlashMLA loader 识别 INT8。

## 3. 实现步骤一：定义格式和 reference

在修改 fused kernel 前，先写一个简单的 Torch reference。它不是最终性能路径，而是所有 CUDA 写入/读取测试的判定标准。

建议接口：

```python
def quantize_dsv4_main_k_int8_ref(k_bf16: torch.Tensor):
    """输入 [..., 512] BF16，返回 448 INT8、64 BF16、7 FP32 scale。"""
    k_nope = k_bf16[..., :448].float().reshape(-1, 7, 64)
    k_rope = k_bf16[..., 448:].to(torch.bfloat16)

    absmax = k_nope.abs().amax(dim=-1)
    scale_fp32 = torch.clamp(absmax, min=1e-4) / 127.0

    q = torch.round(k_nope / scale_fp32.unsqueeze(-1))
    q = torch.clamp(q, -127, 127).to(torch.int8)
    return q.reshape(-1, 448), k_rope, scale_fp32
```

`1e-4` 下限与当前 INT8 index cache 写入实现保持一致，并避免全零组除零。reference 需要将结果写入 608 B/token 布局：每 token 的 7 个 FP32 scale 占 28 B，再补 4 B padding；读取时忽略 padding。

基础版本应锁定以下合同：

```text
NOPE dtype      = signed int8
NOPE dims       = 448
group size      = 64
number of scale = 7
scale storage   = FP32
RoPE dtype      = BF16
scale padding   = 4 B/token
logical bytes   = 608/token
```

## 4. 实现步骤二：参数和内存池

### 4.1 开放命令行参数

当前 [`server_args.py`](python/sglang/srt/server_args.py#L599) 源码：

```python
kv_cache_dtype: A[
    str,
    Arg(
        help=(
            'Data type for kv cache storage. "auto" will use model data type. '
            '"bf16" or "bfloat16" for BF16 KV cache. "fp8_e5m2" and '
            '"fp8_e4m3" are supported for CUDA 11.8+. "fp4_e2m1" (only '
            "mxfp4) is supported for CUDA 12.8+ and PyTorch 2.8.0+"
        ),
        choices=["auto", "fp8_e5m2", "fp8_e4m3", "bf16", "bfloat16", "fp4_e2m1"],
    ),
] = "auto"
```

基础版本修改：

```python
choices=[..., "int8"]
```

当前 [`deepseek_v4_hook.py`](python/sglang/srt/arg_groups/deepseek_v4_hook.py#L37) 源码：

```python
assert server_args.kv_cache_dtype in [
    "fp8_e4m3",
    "bfloat16",
    "bf16"
], f"{server_args.kv_cache_dtype} is not supported for {model_arch}"
```

修改为允许 `int8`。保持 `auto -> fp8_e4m3` 不变，INT8 通过显式参数开启。

当前 [`model_runner.py`](python/sglang/srt/model_executor/model_runner.py#L2444) 源码：

```python
elif self.server_args.kv_cache_dtype == "fp8_e4m3":
    if _is_hip:
        self.kv_cache_dtype = fp8_dtype
    else:
        self.kv_cache_dtype = torch.float8_e4m3fn
elif self.server_args.kv_cache_dtype in ("bf16", "bfloat16"):
    self.kv_cache_dtype = torch.bfloat16
```

增加：

```python
elif self.server_args.kv_cache_dtype == "int8":
    self.kv_cache_dtype = torch.int8
```

### 4.2 让 INT8 进入 packed pool

当前 [`DeepSeekV4SingleKVPool.get_bytes_per_token()`](python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L97)：

```python
def get_bytes_per_token(self) -> int:
    if self.dtype in (torch.float8_e5m2, torch.float8_e4m3fn):
        dim_per_token = (
            self.qk_nope_head_dim
            + self.qk_rope_head_dim * self.rope_storage_dtype.itemsize
            + self.qk_nope_head_dim // self.quantize_block_size
            + self.scale_pad
        )
    else:
        dim_per_token = self.qk_nope_head_dim + self.qk_rope_head_dim
    return dim_per_token
```

这里的 FP8 条件实际表示“packed main cache”。应增加 INT8：

```python
def is_packed_main_cache(dtype: torch.dtype) -> bool:
    return dtype in (
        torch.float8_e5m2,
        torch.float8_e4m3fn,
        torch.int8,
    )
```

之后 `get_bytes_per_token()`、`create_buffer()` 和 `set_key_buffer_fused()` 都使用同一个判断。INT8 pool 的物理 `store_dtype` 保持 `torch.uint8`，因为同一 buffer 中混有 INT8、BF16 和 uint8 scale。

[`pool_configurator.py`](python/sglang/srt/model_executor/pool_configurator.py#L583) 中将 FP8 和 INT8 分开计算：

```python
if self.kv_cache_dtype in (torch.float8_e5m2, torch.float8_e4m3fn):
    kv_bytes = self.qk_nope_head_dim + self.qk_rope_head_dim * 2 + 8
elif self.kv_cache_dtype is torch.int8:
    # 448 INT8 + 64 BF16 + 7 FP32 scales + 4-byte padding
    kv_bytes = self.qk_nope_head_dim + self.qk_rope_head_dim * 2 + 32
```

本步骤验收：

- `--kv-cache-dtype int8` 能启动到 pool 创建；
- SWA/C4/C128 的逻辑大小为 608 B/token，page shape 按 INT8 page bytes 单独计算；
- buffer 物理 dtype 为 `uint8`；
- BF16/FP8 分配结果不变。

## 5. 实现步骤三：SWA INT8 写入

当前模型层先计算 Q，然后直接把当前 latent KV 写进 SWA cache。源码位于 [`deepseek_v4.py`](python/sglang/srt/models/deepseek_v4.py#L615)：

```python
def _compute_q_b(self, q, positions, q_out=None):
    q, _ = self.wq_b(q)
    q = q.view(-1, self.n_local_heads, self.head_dim)
    if q_out is None:
        q_out = torch.empty_like(q)
    fused_q_norm_rope(q, q_out, self.eps, self.freqs_cis, positions)
    return q_out

def _compute_kv_to_cache(self, x, positions, forward_batch, attn_backend, qkv_a=None):
    if qkv_a is not None:
        kv = qkv_a[..., self.q_lora_rank :]
    else:
        kv, _ = self.wkv(x)
    token_to_kv_pool = get_token_to_kv_pool()
    token_to_kv_pool.set_swa_key_buffer_radix_fused_norm_rope(
        layer_id=self.layer_id,
        swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
        kv=kv,
        kv_weight=self.kv_norm.weight.data,
        eps=self.eps,
        freqs_cis=self.freqs_cis,
        positions=positions,
    )
```

这里的功能是：

```text
WKV 得到 512-d latent KV
→ RMSNorm
→ 最后 64 维 RoPE
→ 量化/转换
→ 按 swa_loc 写 paged SWA cache
```

当前 CUDA 实现在 [`main_norm_rope.cuh`](python/sglang/jit_kernel/csrc/deepseek_v4/main_norm_rope.cuh#L261)：

```cpp
constexpr bool kUseFp8Cache = std::is_same_v<CacheDType, uint8_t>;
constexpr int64_t kFp8PageBytes = host::div_ceil(584ll << kPageBits, 576) * 576;
constexpr int64_t kBf16PageElems = kHeadDim << kPageBits;
static_assert(
    kUseFp8Cache || std::is_same_v<CacheDType, bf16_t>,
    "CacheDType must be uint8_t or bf16_t");
```

当前只区分“`uint8_t` 表示 FP8 packed”和“`bf16_t` 表示 BF16 plain”。基础版本需要让 kernel 明确区分三种语义：

```cpp
constexpr bool kUseFp8Cache = CacheFormat == CacheFormat::FP8;
constexpr bool kUseInt8Cache = CacheFormat == CacheFormat::INT8;
constexpr bool kUseBf16Cache = CacheFormat == CacheFormat::BF16;
constexpr int64_t kInt8PageBytes =
    host::div_ceil(608ll << kPageBits, 576) * 576;
```

其中 608 B 是每 token 的逻辑大小；如果继续保留当前 page 按 576 B 对齐的要求，物理 `page_bytes` 使用上面的向上取整结果。INT8 的 scale area 起点仍在 `page_size × 576`，但每 token 的 scale stride 是 32 B，而不是 FP8 的 8 B。

INT8 分支完成：

```text
warp 0..6：每个 warp 处理一组 64-d NOPE
  1. 求该组 absmax
  2. 生成 FP32 scale：max(1e-4, absmax) / 127
  3. round/clamp 为 signed int8
  4. 写 value area
  5. 写对应 FP32 scale，并保留每 token 4 B padding

warp 7：完成 64-d RoPE，按 BF16 写 value area
```

Python JIT wrapper [`elementwise.py`](python/sglang/jit_kernel/dsv4/elementwise.py#L48) 需要把 INT8 cache format 加入编译/dispatch key，确保不是把 INT8 buffer继续实例化成 FP8 loader/store。

本步骤验收：对同一批 latent KV，比较：

```text
Torch reference quantized bytes
CUDA fused SWA store bytes
CUDA 写入后反量化结果
```

至少覆盖全零、随机值、单个 outlier、page 首尾位置。

## 6. 实现步骤四：C4/C128 INT8 写入

模型 prepare 阶段先执行 indexer，再执行主 compressor。当前源码位于 [`deepseek_v4.py`](python/sglang/srt/models/deepseek_v4.py#L1029)：

```python
if self.indexer is not None:
    self.indexer(
        x=x,
        q_lora=q_lora,
        forward_batch=forward_batch,
        attn_backend=attn_backend,
    )
if self.compressor is not None:
    attn_backend.forward_core_compressor(
        x,
        forward_batch,
        self.layer_id,
        self.compressor,
    )
```

Compressor 的两个计算步骤在 [`compressor_v2.py`](python/sglang/srt/layers/attention/dsv4/compressor_v2.py#L450)：

```python
# Step 1: compress_forward
kv_compressed = compress_forward(
    kv_score_buffer=kv_score_buffer,
    kv_score_input=kv_score_input,
    ape=ape.view(-1, head_dim),
    plan=plan,
    compress_ratio=compress_ratio,
    head_dim=head_dim,
    is_online=is_online,
)

# Step 2: norm + rope + store
compress_norm_rope_store(
    kv_compressed,
    plan,
    norm_weight=norm.weight,
    norm_eps=norm.variance_epsilon,
    freq_cis=freqs_cis_cache,
    out_loc=out_loc,
    kvcache=kv_cache,
    page_size=page_size,
)
```

含义是：

```text
compress_forward：维护压缩 state，凑满 4/128 时产生 512-d compressed KV
compress_norm_rope_store：对完成项做 norm、RoPE，并写 C4/C128 cache
```

当前 [`fused_norm_rope_v2.cuh`](python/sglang/jit_kernel/csrc/deepseek_v4/fused_norm_rope_v2.cuh#L425) 同样只接受 FP8/BF16 main cache：

```cpp
constexpr bool kUseFp8Cache = std::is_same_v<CacheDType, uint8_t>;
constexpr int64_t kFp8PageBytes = host::div_ceil(584ll << kPageBits, 576) * 576;
static_assert(
    kUseFp8Cache || std::is_same_v<CacheDType, bf16_t>,
    "CacheDType must be uint8_t or bf16_t");
```

需要增加与 SWA 完全相同的 INT8 quant/store，并使用 `kInt8PageBytes`、32 B scale stride，只是目标 page size 不同：

```text
C4 page_size   = 64
C128 page_size = 2
```

Python 当前还有一个必须修正的分派。源码位于 [`compressor_v2.py`](python/sglang/srt/layers/attention/dsv4/compressor_v2.py#L529)：

```python
self._forward_compress_all_in_one(
    ...,
    kv_cache=(
        kv_cache.view(dtype=torch.uint8)
        if token_to_kv_pool.dtype in (
            torch.float8_e5m2,
            torch.float8_e4m3fn,
        )
        else kv_cache
    ),
    is_indexer=compressor.is_in_indexer,
    ...,
)
```

基础版本至少要改成：

```python
if compressor.is_in_indexer:
    # 按 index pool 的 dtype/format 处理
    target_cache = index_cache_view
else:
    # 按主 SWA/C4/C128 cache 的 dtype/format 处理
    target_cache = kv_cache.view(torch.uint8) if main_cache_is_packed else kv_cache
```

不能继续用 `SGLANG_DSV4_INDEX_CACHE_TYPE` 判断主 cache 的 NOPE 是 FP8 还是 INT8。

本步骤验收：

- ratio=4 的完成项与 reference 一致；
- ratio=128 的完成项与 reference 一致；
- 未凑满 4/128 时不产生错误 cache item；
- index cache 原有 INT8 路径不回归。

## 7. 实现步骤五：Prefill INT8 读取

当前 backend 判断：BF16 cache 尝试 BF16 sparse prefill；其他 packed cache 进入 `_forward_prefill_sparse()`。源码位于 [`deepseek_v4_backend.py`](python/sglang/srt/layers/attention/deepseek_v4_backend.py#L2054)：

```python
if forward_batch.forward_mode.is_extend_without_speculative() and (
    q.shape[0] > _LARGE_INDEXER_QUERY_THRESHOLD
    or envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.get()
):
    if swa_k_cache.dtype == torch.bfloat16:
        # BF16 sparse prefill path
        ...
    else:
        return self._forward_prefill_sparse(...)
```

`_forward_prefill_sparse()` 当前对 SWA 和 extra cache 都执行反量化：

```python
if compressed_slice is not None:
    dequantize_k_cache_paged(
        extra_k_cache,
        flat_token_ids,
        page_size=extra_page_size,
        out=compressed_slice,
    )
dequantize_k_cache_paged(
    token_to_kv_pool.get_swa_key_buffer_radix(layer_id),
    cache.swa_token_ids,
    page_size=cache.swa_page_size,
    out=swa_slice,
)

o, _, _ = flash_mla_sparse_fwd(
    q=q_flat,
    kv=workspace,
    indices=combined_indices.unsqueeze(1),
    ...,
)
```

当前 [`dequant_k_cache.py`](python/sglang/srt/layers/attention/dsv4/dequant_k_cache.py#L24) 固定建立 FP8 typed view：

```python
quant_k_cache_u8 = quant_k_cache.view(torch.uint8)

buf_fp8 = quant_k_cache_u8.view(fp8_dtype).reshape(-1)
buf_bf16 = quant_k_cache_u8.view(torch.bfloat16).reshape(-1)
buf_uint8 = quant_k_cache_u8.reshape(-1)
```

基础版本给接口增加主 cache format：

```python
def dequantize_k_cache_paged(
    quant_k_cache,
    page_table_1_flattened,
    page_size,
    cache_format,
    out=None,
):
    ...
```

INT8 分支需要使用 INT8、BF16 和 FP32 三种 typed view：

```python
buf_int8 = quant_k_cache_u8.view(torch.int8).reshape(-1)
buf_bf16 = quant_k_cache_u8.view(torch.bfloat16).reshape(-1)
buf_fp32 = quant_k_cache_u8.view(torch.float32).reshape(-1)
```

INT8 scale 地址为：

```text
page_base
+ page_size × 576
+ token_offset_in_page × 32
+ group_id × 4
```

Triton kernel 的 NOPE load 改为按 format 选择：

```text
FP8：load fp8 + UE8M0 scale → cast BF16/FP32 → × decoded scale
INT8：load signed int8 + FP32 scale → cast BF16/FP32 → × scale
RoPE：两者都直接读取 BF16
```

后面的 `flash_mla_sparse_fwd` 不需要修改。这样基础版本的 prefill 可以完全复用当前 attention 计算。

本步骤验收：

- 只含 SWA 的层能完成 INT8 prefill；
- CSA 能读取 SWA + C4；
- HCA 能读取 SWA + C128；
- INT8 prefill output 与“同一 INT8 cache 反量化后的 BF16 reference attention”一致。

## 8. 实现步骤六：Decode FlashMLA INT8 loader

当前 decode backend 调用位于 [`deepseek_v4_backend.py`](python/sglang/srt/layers/attention/deepseek_v4_backend.py#L2115)：

```python
o = flash_mla.flash_mla_with_kvcache(
    q=q,
    k_cache=swa_k_cache,
    head_dim_v=self.head_dim_v,
    block_table=None,
    cache_seqlens=None,
    tile_scheduler_metadata=flashmla_metadata,
    softmax_scale=self.softmax_scale,
    is_fp8_kvcache=(
        True
        if self.token_to_kv_pool.dtype in (
            torch.float8_e5m2,
            torch.float8_e4m3fn,
        )
        else False
    ),
    indices=swa_page_indices,
    extra_k_cache=extra_k_cache,
    extra_indices_in_kvcache=extra_indices,
    ...,
)[0]
```

当前 [`flash_mla.py`](sgl-kernel/python/sgl_kernel/flash_mla.py#L87) 公开接口只有：

```python
def flash_mla_with_kvcache(
    ...,
    is_fp8_kvcache: bool = False,
    ...,
):
```

这个 bool 只能表示：

```text
False = BF16
True  = FP8
```

基础版本需要第三种状态。建议直接替换为整数/enum：

```python
class DSV4KVCacheType(IntEnum):
    BF16 = 0
    FP8 = 1
    INT8 = 2
```

Backend 根据主 pool dtype 传入：

```python
cache_type = {
    torch.bfloat16: DSV4KVCacheType.BF16,
    torch.float8_e4m3fn: DSV4KVCacheType.FP8,
    torch.int8: DSV4KVCacheType.INT8,
}[self.token_to_kv_pool.dtype]
```

扩展 schema 当前也把它声明成 bool，见 [`flashmla_extension.cc`](sgl-kernel-custom/csrc/flashmla_extension.cc#L75)：

```cpp
m.def(
    "get_mla_decoding_metadata(Tensor seqlens_k, "
    "int num_q_tokens_per_head_k, int h_k, int? h_q, "
    "bool is_fp8_kvcache, int? topk) -> Tensor[]");
```

metadata 和 forward schema 都要把 bool 改为 `int cache_type`，并一直传到 CUDA kernel specialization。

FlashMLA INT8 loader 的最小行为：

```text
输入 page/token index
  ↓
按 576 B value stride 定位 token
  ↓
读取 448 个 signed int8 NOPE
  ↓
从 page_size×576 开始的 scale area，按 32 B/token 读取 7 个 FP32 scale
  ↓
寄存器内执行 int8_value × FP32 scale
  ↓
读取 64 个 BF16 RoPE
  ↓
进入现有 QK、softmax、V accumulation
```

下面这些算法保持不变：

- SWA/C4/C128 indices；
- CSA top-k；
- HCA dense compressed indices；
- split-K 调度；
- softmax 和 combine；
- BF16 attention output。

基础版本不需要 Q INT8，也不需要使用 INT8 MMA。只需在 K/V tile load 阶段将 INT8 cache恢复为当前计算类型。

本步骤验收：

- 纯 SWA decode 正确；
- CSA 的 SWA + C4 decode 正确；
- HCA 的 SWA + C128 decode 正确；
- profiler 中 decode 直接进入 INT8 FlashMLA 分支，中间没有整份 BF16 cache materialization。

## 9. Indexer：只解除与主 cache 的耦合

Indexer 当前已经可以走 INT8，核心选择位于 [`indexer.py`](python/sglang/srt/layers/attention/dsv4/indexer.py#L529)：

```python
if envs.SGLANG_DSV4_INDEX_CACHE_TYPE.get() == "fp8":
    from deep_gemm import fp8_paged_mqa_logits as fn
else:
    from deep_gemm import int8_paged_mqa_logits as fn
```

它处理的是 128-d index Q/K，不是 512-d main KV。基础版本不修改 `int8_paged_mqa_logits` 或 top-k，只保证：

```text
主 cache format：由 --kv-cache-dtype / main pool 决定
Index cache format：由 SGLANG_DSV4_INDEX_CACHE_TYPE 决定
```

任何 `NopeFp8RopeBf16Pack`、`SetKAndS` 或 compressor 分派中引用 index 环境变量来解释主 cache 的代码，都应改为读取主 pool format。

## 10. 当前正常路径中可以不改的代码

模型 forward 当前已经说明 cache 写入在 prepare 阶段完成，随后 backend 不再重复写。源码位于 [`deepseek_v4.py`](python/sglang/srt/models/deepseek_v4.py#L1125)：

```python
# The cache write is always fused / already done by _forward_prepare* --
# tell the backend to skip its own store_cache.
attn_k = kv if kv is not None else q
```

因此，在严格限定当前 trace 对应的正常路径时，下列内容不是基础版本阻塞项：

- `deepseek_v4_backend.store_cache()` 的非 fused fallback；
- `store.cuh` generic fallback store；
- HiCache/HiSparse/PD 的 cache copy；
- speculative/MTP；
- 其他设备 backend；
- 原生 INT8 prefill attention；
- Q INT8 和 INT8 MMA。

如果后续打开这些执行模式，再补对应写入或读取分支。本次实现不要让它们扩大基础功能范围。

## 11. 最小测试和完成标准

### 11.1 写入算子测试

分别测试 SWA 和 compressor 写入：

```text
输入 BF16 latent KV
  ├─ Torch reference quant/write
  └─ CUDA fused quant/write
             ↓
比较 448 INT8、64 BF16、7 scale
             ↓
分别反量化并比较 BF16 结果
```

覆盖：

- 全零；
- 常规随机值；
- 单组 outlier；
- token 位于 page 0、page 尾和下一 page 开头；
- C4 page size=64；
- C128 page size=2。

### 11.2 Attention 测试

只保留当前基础场景：

| 场景 | 验证内容 |
|---|---|
| Prefill/SWA | INT8 SWA dequant 后 attention 正确 |
| Prefill/CSA | INT8 SWA + C4 正确，indexer 不回归 |
| Prefill/HCA | INT8 SWA + C128 正确 |
| Decode/SWA | FlashMLA INT8 SWA loader 正确 |
| Decode/CSA | FlashMLA INT8 SWA + C4 正确 |
| Decode/HCA | FlashMLA INT8 SWA + C128 正确 |

比较基准应是：

```text
同一份 INT8 cache
→ reference 反量化成 BF16
→ BF16 attention
```

这比直接拿原始 BF16 cache 做严格逐元素比较更合理，因为需要把 INT8 量化误差与实现错误区分开。

### 11.3 基础版本完成标准

- [ ] `--kv-cache-dtype int8` 可以启动正常 CUDA DSV4 路径；
- [ ] SWA/C4/C128 实际保存 448 signed INT8 + 64 BF16 + 7 FP32 scale + 4 B padding，共 608 B/token；
- [ ] SWA fused store 与 reference 一致；
- [ ] C4/C128 fused store 与 reference 一致；
- [ ] Prefill 能从 INT8 cache反量化并完成 attention；
- [ ] Decode FlashMLA 能直接读取 INT8 cache；
- [ ] SWA、CSA、HCA 三类层均能完成 prefill 和 decode；
- [ ] BF16/FP8 当前路径无回归；
- [ ] Indexer 继续使用原有独立 INT8 cache，不受主 cache dtype 干扰。

## 12. 总结

```text
主 KV INT8 不是把一个 torch tensor 从 BF16 改成 int8。

它是把下面四个环节统一到同一格式：

1. Pool：知道每个 token 的 608 B 放在哪里；
2. Writer：SWA 和 compressor 都写 448 INT8 + 64 BF16 + 7 FP32 scale + 4 B padding；
3. Prefill reader：把 INT8 cache反量化为 BF16 workspace；
4. Decode reader：FlashMLA 在 tile load 时直接反量化 INT8。

Indexer 已经是另一套 INT8 cache，本次只需要与主 cache 解耦。

实现顺序：
reference → pool → SWA write → C4/C128 write → prefill read → decode read。
```
