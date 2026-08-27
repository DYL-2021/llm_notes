# SGLang GLM5 KV Cache INT8 调研

## 1. 改动清单

| 序号 | 改动 | 涉及位置 | 基础版本要达到的结果 |
|---:|---|---|---|
| 1 | 定义 INT8 主 cache 格式和 Torch reference | DSA quant/dequant 模块 | 可以独立验证 pack/unpack 数值与字节布局 |
| 2 | 接受 `--kv-cache-dtype int8` | `server_args.py`、`model_runner.py` | SGLang 能识别 INT8 DSA cache 配置 |
| 3 | 修正容量估算和主 pool 分配 | `pool_configurator.py`、`model_runner_kv_cache_mixin.py`、`memory_pool.py` | 每层分配 `uint8[..., 656]`，max token 计算正确 |
| 4 | 增加 INT8 主 cache 写入 | `memory_pool.py`、INT8 quant Triton 算子 | BF16 latent 被量化并写到正确物理 token slot |
| 5 | 增加 prefill INT8 读取 | `dsa_backend.py`、INT8 paged dequant 算子 | 有 prefix 时反量化后复用 `flashmla_sparse`；无 prefix 直接用当前 BF16 KV |
| 6 | 增加 FlashMLA decode INT8 loader | `dsa_backend.py`、FlashMLA Python/C++/CUDA | `flashmla_kv` 直接读取 INT8 latent、FP32 scale、BF16 RoPE |
| 7 | 建立 BF16 reference 对比 | kernel test、DSA attention test | cache、prefill、decode 输出满足误差标准 |

不在本基础版本修改的文件路径包括 `forward_mha.py`。INT8 不加入 MHA one-shot dtype 白名单，所以不会进入需要读取 prefix cache 的 dense MHA 路径。

---

## 2. 建议的实现顺序

1. 定义主 MLA KV Cache 的 INT8 656 B 格式，实现 Torch reference quant/dequant。
2. 修改 dtype 配置、容量计算和 pool，确认 INT8 buffer 分配正确。
3. 修改主 MLA cache 写入，写后从 pool 读回并反量化，与 BF16 reference 比较。
4. 修改 prefill paged dequant，跑通无-prefix 和有-prefix prefill。
5. 修改 FlashMLA INT8 loader，跑通 decode。
6. 用 BF16 cache 作为 reference，对比完整 attention output 和最终 logits。

基础功能完成的判断标准：

- 主 MLA cache 实际存储为 INT8 packed，而不是 BF16 tensor；
- 每层每 token 的物理 row 是 `512 B INT8 latent + 16 B FP32 scale + 128 B BF16 RoPE`；
- 写 cache 后能够正确反量化，误差符合预设标准；
- 无-prefix prefill 能写 INT8 cache并正常完成 attention；
- 有-prefix prefill 能从 INT8 cache 反量化并正常计算；
- decode `flashmla_kv` 能直接读取 INT8 cache；
- prefill/decode attention output 与 BF16 cache reference 在设定误差范围内；
- indexer 保持原有 INT8 top-k 行为。

其中真正工作量最大的两个地方：

1. 主 MLA cache 的量化写入。基础版可先采用“量化 + 复用现有 scatter”，不强制第一版做 fused quant+scatter。
2. FlashMLA decode 的 INT8 loader。它需要同时修改 Python 接口、C++ schema 和 CUDA load/dequant/attention kernel。

Prefill paged dequant 是必要工作，但它完成后可以复用现有 BF16 `flashmla_sparse`，复杂度低于 decode loader。

---

## 3. 当前 KV Cache 和 Attention 有哪些东西

### 3.1 两个 cache 必须先区分

GLM-5.2 DSA 每层维护两个独立 cache：

```text
┌───────────────────────────────────────────────────────────┐
│ Indexer cache                                              │
│ 128 × INT8 + 1 × FP32 scale                               │
│ 作用：计算相关性并选出 top-2048 token                      │
└────────────────────────────┬──────────────────────────────┘
                             │ top-k token positions
                             ▼
┌───────────────────────────────────────────────────────────┐
│ 主 MLA KV cache                                            │
│ BF16 现状：c_kv[512] + k_rope[64]                         │
│ 作用：保存真正参加 sparse attention 的 K/latent V         │
└────────────────────────────┬──────────────────────────────┘
                             │
                             ▼
                    Sparse MLA Attention
```

本次只修改下方的主 MLA KV cache。Indexer 继续使用当前 INT8 cache、INT8 MQA logits 和 top-k 算子。

### 3.2 模型到 attention 的总流程

```text
GlmMoeDsaForCausalLM
    │  继承 DeepseekV2ForCausalLM
    ▼
DeepseekV2AttentionMLA
    │
    ├── fused_qkv_a_proj_with_mqa
    │      ├── q_lora[2048]
    │      ├── kv_latent[512]
    │      └── k_rope[64]
    │
    ├── Q 路径
    │      q_lora -> RMSNorm -> q_b_proj
    │      -> 每头 q_nope[192] + q_rope[64]
    │
    ├── 主 KV 路径
    │      kv_latent -> kv_a_layernorm -> c_kv[512]
    │      k_rope -> RoPE -> k_rope[64]
    │
    ├── Indexer
    │      -> INT8 index cache -> top-2048 positions
    │
    └── attn_mqa / RadixAttention
           -> DeepseekSparseAttnBackend
           -> 写主 cache
           -> top-k logical index 转物理地址
           -> prefill/decode attention kernel
           -> latent output[512]
           -> W_vc: 512 -> 256/head
           -> o_proj
```

关键类和函数：

| 功能 | 类或函数 |
|---|---|
| GLM 模型入口 | `GlmMoeDsaForCausalLM`，`python/sglang/srt/models/glm4_moe.py:1477` |
| Attention 层 | `DeepseekV2AttentionMLA`，`python/sglang/srt/models/deepseek_v2.py:1574` |
| MLA 准备 | `forward_absorb_prepare()`，`forward_mla.py:170` |
| Attention 门面 | `RadixAttention`，`radix_attention.py:109` |
| DSA backend | `DeepseekSparseAttnBackend`，`dsa_backend.py:307` |
| 主 cache + index cache pool | `DSATokenToKVPool`，`memory_pool.py:2741` |
| 主 cache 父类 | `MLATokenToKVPool`，`memory_pool.py:2340` |

### 3.3 为什么主 cache 是 512+64，而不是普通多头 K/V

GLM 使用 absorbed MLA。历史 token 不缓存展开后的 64-head K/V，而是缓存一份共享 latent：

```text
c_kv[512]     normalized latent，同时承担 absorbed K 和 latent V
k_rope[64]    已应用 RoPE 的 key 部分
```

Attention 的等价计算：

```text
q_absorb = q_nope[192] · W_kc       -> 512
score_t  = q_absorb · c_kv_t + q_rope · k_rope_t
z        = Σ softmax(score_t) · c_kv_t
v_out    = z · W_vc                 -> 256/head
```

因此 INT8 只量化 `c_kv[512]`，`k_rope[64]` 保持 BF16。这样避免 RoPE 部分的额外精度风险，也与当前 FP8 packed layout 一致。

### 3.4 当前主 cache 如何初始化

```text
ModelRunner.init_memory_pool()
    -> DefaultPoolConfigurator 计算 max_total_num_tokens
    -> ModelRunner._init_pools()
    -> DSATokenToKVPool(...)
         -> MLATokenToKVPool.__init__()
              -> 为每层创建主 kv_buffer
         -> DSATokenToKVPool.__init__()
              -> 为每层创建 index_k_with_scale_buffer
```

当前 BF16 主 cache 每层 tensor 近似为：

```text
[max_total_num_tokens + page_size, 1, 576]
dtype = torch.bfloat16
```

每层、每 token 占用：

```text
512 × BF16 + 64 × BF16 = 1152 B
```

### 3.5 当前写 cache、prefill 和 decode

```text
当前 token 得到 BF16 c_kv/k_rope
                  │
                  ▼
MLATokenToKVPool.set_mla_kv_buffer()
                  │
                  ▼
set_mla_kv_buffer_triton 按 out_cache_loc scatter
                  │
       ┌──────────┴───────────┐
       ▼                      ▼
Prefill                      Decode
flashmla_sparse              flashmla_kv
读取本批或 prefix KV          读取 top-k 历史 paged KV
       │                      │
       └──────────┬───────────┘
                  ▼
        latent attention output[512]
```

用户提供的 BF16 trace 与此对应：每个 step 有 78 次主 KV 写；extend 使用 BF16 sparse prefill，decode 使用 BF16 sparse MLA decode；21 个 full-indexer 层执行 INT8 indexer，其余层复用 top-k。

### 3.6 BF16、现有 FP8 与目标 INT8 的具体布局

三种格式保存的逻辑信息相同：

```text
c_kv[512] + k_rope[64]
```

差别在于 `c_kv` 的存储类型、是否带 scale，以及物理 tensor 如何解释。

#### BF16 布局：576 个 BF16，共 1152 B

```text
物理 tensor dtype = torch.bfloat16
物理 tensor shape 最后一维 = 576

以字节 offset 表示：

offset 0    ~ 1023   c_kv[512]，BF16       1024 B
offset 1024 ~ 1151   k_rope[64]，BF16       128 B
-------------------------------------------------
总计                                      1152 B
```

示意图：

```text
0 B                              1024 B             1152 B
│                                  │                   │
├──────── c_kv: 512 × BF16 ────────┼─ k_rope: 64×BF16 ┤
│                                  │                   │
```

BF16 没有 scale，`kv_cache[..., :512]` 和 `kv_cache[..., 512:576]` 可以直接作为 BF16 tensor 使用。

#### 现有 FP8 scaled 布局：656 B

```text
物理 tensor dtype = torch.uint8（按原始字节存储）
物理 tensor shape 最后一维 = 656
量化 group_size = 128

offset 0   ~ 127    c_kv group 0，FP8 E4M3      128 B
offset 128 ~ 255    c_kv group 1，FP8 E4M3      128 B
offset 256 ~ 383    c_kv group 2，FP8 E4M3      128 B
offset 384 ~ 511    c_kv group 3，FP8 E4M3      128 B
offset 512 ~ 515    scale 0，FP32                  4 B
offset 516 ~ 519    scale 1，FP32                  4 B
offset 520 ~ 523    scale 2，FP32                  4 B
offset 524 ~ 527    scale 3，FP32                  4 B
offset 528 ~ 655    k_rope[64]，BF16             128 B
------------------------------------------------------
总计                                           656 B
```

示意图：

```text
0 B                         512 B       528 B             656 B
│                             │           │                  │
├── c_kv: 512 × FP8 E4M3 ─────┼─4×FP32 s──┼─64×BF16 k_rope──┤
│    4 groups × 128 values    │  16 B     │      128 B       │
```

每个 group 的当前 FP8 量化关系为：

```text
scale_g = max(abs(x_g)) / 448
q_g     = cast_fp8_e4m3(x_g / scale_g)
x_hat_g = float(q_g) * scale_g
```

代码中 `quantize_k_cache_separate()` 返回两个 byte tensor：

```text
nope_part [N, 1, 528] uint8
    = 512 B FP8 latent + 16 B FP32 scale

rope_part [N, 1, 128] uint8
    = 64 个 BF16 RoPE 的原始字节
```

#### 目标 INT8 布局：656 B

```text
物理 tensor dtype = torch.uint8（按原始字节存储）
物理 tensor shape 最后一维 = 656
量化 group_size = 128

offset 0   ~ 127    c_kv group 0，signed INT8     128 B
offset 128 ~ 255    c_kv group 1，signed INT8     128 B
offset 256 ~ 383    c_kv group 2，signed INT8     128 B
offset 384 ~ 511    c_kv group 3，signed INT8     128 B
offset 512 ~ 515    scale 0，FP32                   4 B
offset 516 ~ 519    scale 1，FP32                   4 B
offset 520 ~ 523    scale 2，FP32                   4 B
offset 524 ~ 527    scale 3，FP32                   4 B
offset 528 ~ 655    k_rope[64]，BF16              128 B
-------------------------------------------------------
总计                                            656 B
```

示意图：

```text
0 B                         512 B       528 B             656 B
│                             │           │                  │
├── c_kv: 512 × signed INT8 ───┼─4×FP32 s──┼─64×BF16 k_rope──┤
│    4 groups × 128 values    │  16 B     │      128 B       │
```

每个 group 的目标 INT8 量化关系为：

```text
scale_g = max(max(abs(x_g)), 1e-4) / 127
q_g     = round_half_away_from_zero(x_g / scale_g)
q_g     = clamp(q_g, -128, 127)
x_hat_g = float(q_g) * scale_g
```

#### FP8 与 INT8 最容易混淆的地方

| 项目 | FP8 scaled cache | INT8 cache |
|---|---|---|
| 总行宽 | 656 B | 656 B |
| latent 数据区 | 512 B | 512 B |
| scale 区 | 4×FP32 = 16 B | 4×FP32 = 16 B |
| RoPE 区 | 64×BF16 = 128 B | 64×BF16 = 128 B |
| latent 数值解释 | FP8 E4M3 | signed INT8 |
| 量化最大值 | 448 | 127 |
| 取整方式 | 转换为 FP8 | 显式 round + clamp |
| 能否共用 row stride/pool scatter | 可以 | 可以 |
| 能否共用 attention loader | 不可以 | 不可以直接共用 |

虽然 FP8 和 INT8 的物理 row 都是 656 B，pool 分配、page stride 和 byte scatter 可以复用，但 attention kernel 必须知道前 512 B 究竟是 FP8 E4M3 还是 signed INT8。只传 `is_fp8_kvcache: bool` 无法完整表达三种格式，这也是 decode 接口需要增加 `cache_format` 的原因。

---

## 4. 第一步：定义 INT8 656 B 格式和 Reference

### 4.1 格式定义

```text
INT8 主 MLA cache row，一层一个 token：

offset 0   ~ 511    c_kv[512]，signed INT8         512 B
offset 512 ~ 527    scale[4]，FP32                  16 B
offset 528 ~ 655    k_rope[64]，BF16               128 B
---------------------------------------------------------
总计                                                 656 B
```

量化分组：

```text
group_size = 128
512 / 128 = 4 groups
```

量化公式沿用当前 indexer INT8 的约定：

```text
scale_g = max(max(abs(x_g)), 1e-4) / 127
q_g     = round_half_away_from_zero(x_g / scale_g)
q_g     = clamp(q_g, -128, 127)
x_hat_g = float(q_g) * scale_g
```

### 4.2 Torch reference 建议代码

建议先在测试或 DSA quant 模块中加入不追求性能的 reference。它是后续 Triton/CUDA 算子的真值来源。

```python
import torch


def quantize_mla_kv_int8_ref(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    group_size: int = 128,
):
    # k_nope: [N, 1, 512], BF16
    # k_rope: [N, 1, 64], BF16
    assert k_nope.shape[-1] == 512
    assert k_rope.shape[-1] == 64
    assert k_nope.dtype == torch.bfloat16
    assert k_rope.dtype == torch.bfloat16

    x = k_nope.squeeze(1).float().reshape(-1, 4, group_size)
    amax = x.abs().amax(dim=-1)
    scale = amax.clamp_min(1e-4) / 127.0

    y = x / scale.unsqueeze(-1)
    y = torch.where(y >= 0, torch.floor(y + 0.5), torch.ceil(y - 0.5))
    q = y.clamp(-128, 127).to(torch.int8).reshape(-1, 512)

    nope_bytes = torch.cat(
        [
            q.contiguous().view(torch.uint8),
            scale.contiguous().view(torch.uint8).reshape(-1, 16),
        ],
        dim=-1,
    ).unsqueeze(1)  # [N, 1, 528]

    rope_bytes = k_rope.contiguous().view(torch.uint8).reshape(-1, 1, 128)
    return nope_bytes, rope_bytes


def dequantize_mla_kv_int8_ref(packed: torch.Tensor):
    # packed: [N, 1, 656], uint8
    row = packed.reshape(-1, 656)
    q = row[:, :512].contiguous().view(torch.int8).float().reshape(-1, 4, 128)
    scale = row[:, 512:528].contiguous().view(torch.float32).reshape(-1, 4)
    k_nope = (q * scale.unsqueeze(-1)).reshape(-1, 1, 512).to(torch.bfloat16)
    k_rope = row[:, 528:656].contiguous().view(torch.bfloat16).reshape(-1, 1, 64)
    return k_nope, k_rope
```

第一阶段只验这几个不变量：

- 输出行宽严格为 656 B；
- 4 个 scale 的位置正确；
- INT8 正负号解释正确；
- `k_rope` 写前写后 byte-exact；
- 全零输入不会产生除零、NaN 或 Inf。

---

## 5. 第二步：配置、容量计算和 Pool 分配

### 5.1 当前源码：DSA 只允许 BF16/FP8

来源：`python/sglang/srt/server_args.py:3586`。

```python
if self.kv_cache_dtype == "bf16":
    self.kv_cache_dtype = "bfloat16"
assert self.kv_cache_dtype in [
    "bfloat16",
    "fp8_e4m3",
], "DeepSeek DSA only supports bf16/bfloat16 or fp8_e4m3 kv_cache_dtype"
```

来源：`python/sglang/srt/model_executor/model_runner.py:2425`。

```python
elif self.server_args.kv_cache_dtype in ("bf16", "bfloat16"):
    self.kv_cache_dtype = torch.bfloat16
else:
    raise ValueError(
        f"Unsupported kv_cache_dtype: {self.server_args.kv_cache_dtype}."
    )
```

### 5.2 建议修改

```python
# server_args.py
assert self.kv_cache_dtype in [
    "bfloat16",
    "fp8_e4m3",
    "int8",
]

# model_runner.py
elif self.server_args.kv_cache_dtype == "int8":
    self.kv_cache_dtype = torch.int8
```

基础版本固定：

```text
int8 -> dsa_prefill_backend=flashmla_sparse
int8 -> dsa_decode_backend=flashmla_kv
```

### 5.3 当前源码：packed row 只对 FP8 生效

来源：`python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py:241`。

```python
if kv_cache_dtype == torch.float8_e4m3fn:
    return (
        kv_lora_rank
        + kv_lora_rank // quant_block_size * 4
        + qk_rope_head_dim * rope_storage_dtype.itemsize
    )

return kv_cache_dim
```

来源：`python/sglang/srt/mem_cache/memory_pool.py:2367`。

```python
self.dsa_kv_cache_store_fp8 = (
    use_dsa
    and dtype == torch.float8_e4m3fn
    and override_kv_cache_dim is not None
)
self.kv_cache_dim = (
    override_kv_cache_dim
    if self.dsa_kv_cache_store_fp8
    else (kv_lora_rank + qk_rope_head_dim)
)
```

只给 `calculate_mla_kv_cache_dim()` 增加 INT8 不够。因为 pool 仍然只有在 `dsa_kv_cache_store_fp8=True` 时才接受 override，INT8 最后仍会分配成 576。

### 5.4 建议的最小修改

```python
self.dsa_kv_cache_store_int8 = (
    use_dsa
    and dtype == torch.int8
    and override_kv_cache_dim is not None
)
self.dsa_kv_cache_store_quantized = (
    self.dsa_kv_cache_store_fp8 or self.dsa_kv_cache_store_int8
)

if self.dsa_kv_cache_store_int8:
    self.store_dtype = torch.uint8

self.kv_cache_dim = (
    override_kv_cache_dim
    if self.dsa_kv_cache_store_quantized
    else (kv_lora_rank + qk_rope_head_dim)
)
```

然后让 `calculate_mla_kv_cache_dim()` 对 FP8 和 INT8 scaled layout 都返回 656：

```python
if kv_cache_dtype in (torch.float8_e4m3fn, torch.int8):
    return (
        kv_lora_rank
        + kv_lora_rank // 128 * 4
        + qk_rope_head_dim * torch.bfloat16.itemsize
    )
```

### 5.5 容量估算必须同步修改

当前 `DefaultPoolConfigurator._compute_cell_size()` 主要使用：

```python
cell_size = (
    (model_config.kv_lora_rank + model_config.qk_rope_head_dim)
    * num_layers
    * kv_size
)
```

如果 `kv_size=1`，会把 INT8 主 cache 错算成 576 B。基础版本应为 INT8 单独计算：

```python
if is_deepseek_dsa(model_config.hf_config) and kv_cache_dtype == torch.int8:
    main_cache_bytes = (
        model_config.kv_lora_rank
        + model_config.kv_lora_rank // 128 * 4
        + model_config.qk_rope_head_dim * 2
    )
    cell_size = main_cache_bytes * num_layers
```

然后继续追加现有 indexer cache 开销。

### 5.6 Pool 分配验收

当前主 buffer 创建源码位于 `memory_pool.py:2388`：

```python
self.kv_buffer = [
    torch.zeros(
        (self.size + self.page_size, 1, self.kv_cache_dim),
        dtype=self.store_dtype,
        device=self.device,
    )
    for _ in range(self.layer_num)
]
```

INT8 模式必须满足：

```python
assert pool.kv_cache_dim == 656
assert pool.store_dtype == torch.uint8
assert pool.kv_buffer[0].shape[-1] == 656
assert pool.kv_buffer[0].dtype == torch.uint8
```

---

## 6. 第三步：主 MLA Cache INT8 写入

### 6.1 当前源码

写入口：`python/sglang/srt/mem_cache/memory_pool.py:2483`。

```python
def set_mla_kv_buffer(
    self,
    layer: RadixAttention,
    loc: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
):
```

当前 FP8 scaled layout 的写法是很好的参考：

```python
elif self.dsa_kv_cache_store_fp8:
    cache_k_nope_fp8, cache_k_rope_fp8 = quantize_k_cache_separate(
        cache_k_nope, cache_k_rope
    )

    set_mla_kv_buffer_triton(
        self.kv_buffer[layer_id - self.start_layer],
        loc,
        cache_k_nope_fp8,
        cache_k_rope_fp8,
    )
```

其含义是：

```text
先量化并生成两个 byte tensor：528 B NoPE+scale，128 B RoPE；
再复用已有 set_mla_kv_buffer_triton 写入指定物理 loc。
```

### 6.2 INT8 基础版本修改

新增 Triton 接口：

```python
def quantize_k_cache_int8_separate(
    k_nope: torch.Tensor,   # [N, 1, 512] BF16
    k_rope: torch.Tensor,   # [N, 1, 64] BF16
) -> tuple[torch.Tensor, torch.Tensor]:
    # return:
    # nope_part [N, 1, 528] uint8
    # rope_part [N, 1, 128] uint8
    ...
```

在 pool 增加：

```python
elif self.dsa_kv_cache_store_int8:
    cache_k_nope_int8, cache_k_rope_bytes = (
        quantize_k_cache_int8_separate(
            cache_k_nope,
            cache_k_rope,
        )
    )

    set_mla_kv_buffer_triton(
        self.kv_buffer[layer_id - self.start_layer],
        loc,
        cache_k_nope_int8,
        cache_k_rope_bytes,
    )
```

基础版本不需要修改现有 scatter 算子，因为它本质上按字节复制两个输入区段。新增工作的重点是 INT8 quant kernel 和正确的 packed 输出。

### 6.3 写后校验

每次 kernel 单测应模拟真实写入：

```text
生成 BF16 k_nope/k_rope
    -> quantize_k_cache_int8_separate
    -> set_mla_kv_buffer_triton(buffer, loc, ...)
    -> buffer[loc]
    -> Torch reference dequant
    -> 与原 BF16 k_nope/k_rope 比较
```

必须额外验证 scatter 地址：

- 非连续 `loc`；
- 重复前后未被写入的 slot 不变化；
- `k_rope` byte-exact；
- N=1、N=16、N=512。

---

## 7. 第四步：Prefill 从 INT8 Cache 读取

### 7.1 基础版只保留 MLA sparse

INT8 不加入当前 `set_dsa_prefill_impl()` 的 MHA dtype 白名单，因此：

```text
use_mha = False
dsa_prefill_impl = flashmla_sparse
```

这样不需要修改 `forward_mha.py`，只处理 `dsa_backend.forward_extend()`。

### 7.2 无 prefix prefill

无 prefix 时，本批刚算出来的 `k/k_rope` 仍是 BF16。正确做法是：

```text
一份送入 INT8 quant write，保存给未来 decode；
另一份直接拼成 BF16 [k, k_rope]，供本次 flashmla_sparse 使用。
```

不应做：

```text
BF16 -> INT8 写 cache -> 立即读出并反量化 -> attention
```

那会引入不必要的量化读回开销。

### 7.3 有 prefix prefill

有 prefix 时，历史 token 已经只存在 INT8 cache 中，需要 paged dequant。

当前 FP8 代码位于 `dsa_backend.py:1652` 附近：

```python
if topk_transform_method == TopkTransformMethod.RAGGED:
    if any(forward_batch.extend_prefix_lens_cpu):
        page_table_1_flattened = self.forward_metadata.page_table_1_flattened
        kv_cache = dequantize_k_cache_paged(
            kv_cache, page_table_1_flattened
        )
    else:
        kv_cache = _cat([k, k_rope], dim=-1)
    page_table_1 = topk_indices
```

INT8 复用这个控制流，只替换反量化函数：

```python
if self.dsa_kv_cache_store_int8:
    kv_cache = dequantize_k_cache_int8_paged(
        kv_cache,
        page_table_1_flattened,
    )
else:
    kv_cache = dequantize_k_cache_paged(
        kv_cache,
        page_table_1_flattened,
    )
```

还要把 `get_topk_transform_method()` 的条件从 FP8 扩展为所有 packed cache：

```python
if (
    self.dsa_kv_cache_store_quantized
    and self.dsa_prefill_impl == "flashmla_sparse"
    and forward_mode == ForwardMode.EXTEND
):
    return TopkTransformMethod.RAGGED
```

### 7.4 INT8 paged dequant 算子

接口建议与当前 FP8 保持一致：

```python
def dequantize_k_cache_int8_paged(
    quant_k_cache: torch.Tensor,          # uint8 [..., 656]
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    # return BF16 [num_selected_tokens, 1, 576]
    ...
```

当前 FP8 实现的地址拆分可直接参考：

```python
input_nope_q = quant_k_cache[:, :512]
input_nope_s = quant_k_cache[:, 512:528].view(torch.float32)
input_rope = quant_k_cache[:, 528:656].view(torch.bfloat16)
```

INT8 的差别只有：

```text
FP8：input_nope_q 按 E4M3 解释
INT8：input_nope_q 按 signed int8 解释
```

输出仍然是 BF16 576 维，因此后面的 `_forward_flashmla_sparse()` 不需要修改。

---

## 8. 第五步：FlashMLA Decode INT8 Loader

### 8.1 当前调用链

```text
DeepseekSparseAttnBackend.forward_decode()
    -> token_to_kv_pool.set_mla_kv_buffer()     写当前 token
    -> token_to_kv_pool.get_key_buffer()        得到 packed pool
    -> transform_index_page_table_decode()      top-k 转物理位置
    -> _forward_flashmla_kv()
    -> flash_mla_with_kvcache()
    -> C++ extension
    -> FlashMLA CUDA kernel
```

### 8.2 当前 Python 源码

`dsa_backend.py:1975` 的关键调用：

```python
o, _ = flash_mla_with_kvcache(
    q=q_input,
    k_cache=kv_cache,
    cache_seqlens=cache_seqlens,
    head_dim_v=v_head_dim,
    tile_scheduler_metadata=sched_meta,
    num_splits=None,
    softmax_scale=sm_scale,
    indices=indices,
    block_table=torch.empty(
        (q_all.shape[0], 0),
        dtype=torch.int32,
        device=q_all.device,
    ),
    is_fp8_kvcache=self.dsa_kv_cache_store_fp8,
)
```

当前接口只能表达：

```text
is_fp8_kvcache=False  -> BF16
is_fp8_kvcache=True   -> FP8
```

它不能表达第三种 INT8 格式。

### 8.3 必要接口改动

建议把 bool 替换为 format ID：

```text
0 = BF16_PLAIN
1 = FP8_G128_F32SCALE_BF16ROPE
2 = INT8_G128_F32SCALE_BF16ROPE
```

Python 调用：

```python
o, _ = flash_mla_with_kvcache(
    ...,
    cache_format=MLA_KV_CACHE_FORMAT_INT8,
)
```

需要同步修改：

- `sgl-kernel/python/sgl_kernel/flash_mla.py`；
- `sgl-kernel-custom/python/sgl_kernel_custom/flash_mla.py`；
- `sgl-kernel-custom/csrc/flashmla_extension.cc`；
- 部署实际使用的 FlashMLA CUDA 源和构建版本。

基础版本也可以临时增加第二个 bool，例如 `is_int8_kvcache`，但 format ID 更清楚，而且不会产生 FP8/INT8 两个 bool 同时为真的非法状态。

### 8.4 CUDA loader 需要完成的工作

对每个 top-k 物理 token：

```text
row = kv_cache[token_index]，row stride = 656 B

load row[0:512]      -> signed INT8 c_kv
load row[512:528]    -> 4 × FP32 scale
load row[528:656]    -> 64 × BF16 k_rope

每 128 个 INT8 乘对应 scale，得到 dequantized c_kv
```

Attention 计算：

```text
score = dot(q_nope[512], dequant(c_kv[512]))
      + dot(q_rope[64], k_rope[64])

softmax 后：
output += probability * dequant(c_kv[512])
```

`c_kv` 同时参与 score 和 latent value accumulation。Loader 应尽量复用已经反量化的数据，不要为 K 和 V 分别执行一次反量化。

INT8 基础版的 Q 仍保持 BF16 576 维：

```text
q_nope[512] + q_rope[64]
```

不要直接复制当前平台 FP8 分支中 `q_all[..., :512]` 的特殊 ABI；只有 INT8 CUDA kernel 明确定义为 512-only 时才能这样做。

### 8.5 Decode 验收

同一批 Q、top-k 和物理 page table 下运行两次：

```text
BF16 cache -> 当前 BF16 FlashMLA decode -> output_bf16
INT8 cache -> 新 INT8 FlashMLA decode  -> output_int8
```

比较：

- attention output max/mean absolute error；
- relative error；
- 是否存在 NaN/Inf；
- batch=1 和 batch=16；
- sequence length 小于和大于 top-k。

---

## 9. 第六步：完整 BF16 Reference 对比

测试应逐层推进，不要直接从最终生成结果开始定位。

### 9.1 第一层：Cache reconstruction

```text
原始 BF16 c_kv
    -> INT8 quant/write/read/dequant
    -> reconstructed BF16 c_kv
```

检查每组 scale、最大误差和平均误差。`k_rope` 必须 byte-exact。

### 9.2 第二层：单层 Attention

固定：

- Q；
- cache token 内容；
- top-k indices；
- page table；
- softmax scale。

分别调用 BF16 和 INT8 cache attention，比较 512 维 latent output。

### 9.3 第三层：完整模型

分别运行：

```text
BF16 主 cache baseline
INT8 主 cache implementation
```

比较：

- prefill 最后一层 hidden state；
- decode 每步 attention output；
- logits cosine/relative error；
- greedy token match；
- 是否可以连续生成多个 token。

误差阈值应由业务精度要求确定。基础功能阶段至少要保证数值稳定、没有地址错误，并且误差符合 INT8 group-wise quantization 的预期，而不是追求 bitwise 一致。

---

## 10. 文件级工作清单

| 文件 | 基础版本修改内容 |
|---|---|
| `python/sglang/srt/server_args.py` | DSA 接受 `int8`；固定使用当前 prefill/decode backend |
| `python/sglang/srt/model_executor/model_runner.py` | 将 `int8` 转为运行时逻辑 dtype |
| `python/sglang/srt/model_executor/pool_configurator.py` | 主 cache 按 656 B/layer/token 计算容量 |
| `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` | INT8 `calculate_mla_kv_cache_dim()` 返回 656 |
| `python/sglang/srt/mem_cache/memory_pool.py` | INT8 packed flag、uint8 buffer、INT8 写入分支 |
| `python/sglang/srt/layers/attention/dsa/quant_k_cache.py` 或新 INT8 模块 | Torch reference 和 Triton INT8 quant pack |
| `python/sglang/srt/layers/attention/dsa/dequant_k_cache.py` 或新 INT8 模块 | Torch reference 和 Triton paged INT8 dequant |
| `python/sglang/srt/layers/attention/dsa_backend.py` | 保存 INT8 flag；prefill dequant；decode 传 cache format |
| `sgl-kernel/python/sgl_kernel/flash_mla.py` | FlashMLA Python API 增加 INT8 format |
| `sgl-kernel-custom/python/sgl_kernel_custom/flash_mla.py` | custom Python API 同步 |
| `sgl-kernel-custom/csrc/flashmla_extension.cc` | C++ operator schema 同步 |
| FlashMLA CUDA 源 | INT8 row loader、分组反量化、score/value accumulation |
| DSA kernel/attention tests | pack、scatter、paged dequant、prefill、decode、BF16 对比 |

---

## 11. 总结

GLM-5.2 当前每层把 `c_kv[512] + k_rope[64]` 作为主 MLA KV cache。BF16 下每 token 每层占 1152 B。INT8 基础版本不改变模型计算，只改变 cache 存储边界：`c_kv` 按 128 分组量化为 512 B INT8，保存 4 个 FP32 scale，`k_rope` 保持 64 个 BF16，最终形成 656 B packed row。

写入侧在 `MLATokenToKVPool.set_mla_kv_buffer()` 增加 INT8 quant+scatter；prefill 无 prefix 时直接使用当前 BF16 KV，有 prefix 时对选中的 INT8 page 做反量化，然后复用现有 `flashmla_sparse`；decode 侧扩展 `flashmla_kv`，让 CUDA loader 直接解析 INT8 latent、FP32 scale 和 BF16 RoPE。

Indexer 已经使用独立的 INT8 cache，它只负责产生 top-k，不需要改。完成 pool、量化写、prefill paged dequant 和 FlashMLA INT8 decode loader，再通过 BF16 cache reference 验证 cache reconstruction、attention output 和完整模型 logits，基础版本就形成闭环。
