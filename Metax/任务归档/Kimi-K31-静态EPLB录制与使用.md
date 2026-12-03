---
task_id: kimi-k31-static-eplb
title: Kimi-K31：静态 EPLB 录制与使用
created: 2026-12-03
updated: 2026-12-03
status: recording-and-loading-verified-comparison-incomplete
---

# Kimi-K31：静态 EPLB 录制与使用

## 1. 已完成什么

针对 MACA 上 Kimi-K3.1 W4A8 的 fake-prefill decode，已经完成专家访问统计录制、无效统计排除、3K/128K 分组统计保存，以及启动时加载统计生成静态专家布局。本文依据脚本、manifest、原始 benchmark 和服务日志整理；没有重新启动服务或提交任务。

当前有两份可用文件，按输入长度分开使用，不需要合并：

| 负载 | 静态初始化输入文件 | 覆盖的客户端并发 | 统计 shape / dtype | 观测专家访问次数总和 |
| --- | --- | --- | --- | ---: |
| 3K→1K | `/external/ai/share/yunlei/k31_eplb/record_01_recovered_3k/expert_counts_3k.pt` | 1 / 16 / 32 / 64 | `[93, 896]` / int64 | 22,194,816 |
| 128K→1K | `/external/ai/share/yunlei/k31_eplb/record_128k_02/expert_counts_all.pt` | 1 / 2 / 4 | `[93, 896]` / int64 | 1,875,328 |

这里的“覆盖并发4”表示录制时发起了该并发上限的请求，不等于 GPU 实际同时运行了4条128K请求。录制阶段的128K KV容量只能支持每个DP约1条，此限制见后文。

最近一次已核对的 case32 中，EPLB ON 的7个点完成，OFF 的7个点启动超时，因此尚无完整同条件 A/B 结果，不能认定静态 EPLB 有性能收益。

## 2. 静态 EPLB 到底在做什么

MoE 每层根据路由结果选择逻辑专家，不同专家收到的 token 数可能不同。EPLB 利用专家访问统计调整逻辑专家在 EP rank 上的放置，目标是减少专家负载不均衡及相互等待；收益仍取决于真实路由、通信拓扑和工作负载。

这次 `.pt` 的内容是 `{"logical_count": tensor}`，不是模型权重、完整请求轨迹，也不是已经固定好的物理布局。当前源码的加载路径为：

```text
--init-expert-location /绝对路径/统计.pt
  → torch.load(..., map_location="cpu", weights_only=True)
  → 发现 logical_count
  → ExpertLocationMetadata.init_by_eplb
  → 根据统计、当前 EP/节点拓扑和 EPLB 算法计算专家映射
  → 按映射加载专家权重，后续使用该静态布局
```

如果文件包含的是 `physical_to_logical_map`，源码走的是 `init_by_mapping`；与本次统计文件触发的 `init_by_eplb` 不同。

正式对比使用以下设置：

```bash
--ep-num-redundant-experts 0
--ep-dispatch-algorithm static
```

冗余专家为0，表示不增加额外物理专家副本；它不会禁止在原有专家槽位之间重新分配专家。本次896个逻辑专家、EP32时，每rank仍为28个专家槽位，尽量只比较放置策略的变化，避免引入额外权重显存和复制策略。没有启用在线 `--enable-eplb`，运行中不会因为本次设置自动周期性重新平衡。

## 3. 从讨论到实际落地的选择

| 阶段 | 问题与选择 | 实际落地及限制 |
| --- | --- | --- |
| 没有静态文件 | 先录制路由统计，再用于启动初始化 | 新增可手动运行的 `server.sh`、`bench.sh`，不创建另一套 runtime |
| 负载口径 | 用户要求在 fake-prefill 条件下录制 | 服务用 fake PD decode，bench 加 `--fake-prefill` |
| 参数和存储 | 沿用用户的TP32/EP32/attn-DP2命令，固定录制与日志目录 | 脚本位于 `/sw_home/m01084/yunlei/scripts/k31`，产物在 `/external/ai/share/yunlei/k31_eplb` |
| 统计为空 | 先检查请求是否真的执行，而不是直接归因 recorder | 发现早期128K请求被容量检查拒绝，保留有效3K统计，排除失败点 |
| 长输入录制 | 缩小并发/graph上限，并尝试mem-frac 0.81 | 128K录制成功，但实际KV仍不足以同时运行每DP两条128K请求 |
| 是否合并3K/128K | 用户实际测试也分开执行 | 各保留一份统计；两个文件都能被直接加载，不强制合并 |
| 正式使用 | 比较默认布局与录制统计生成的布局 | case32显式固定static dispatch和冗余专家0，3K/128K分别指向对应PT |

fake-prefill 跳过真实 prefill 和 prompt KV 传输，但后续 decode 的 MoE 仍运行，因此可以录制合成 decode 的专家访问分布。这个分布不能替代真实上下文的路由分布，也不能用作精度结论。

## 4. 录制脚本如何运行

### 4.1 执行位置与入口

在已完成 MACA 环境初始化、源码安装的两个容器中执行。脚本不会申请陆吾资源、创建容器或安装源码。

两个节点都要能以相同绝对路径访问脚本和输出目录。`DIST_INIT_ADDR` 应为 node-rank 0 的节点间可访问地址；示例历史地址为 `10.0.82.15:5000`，换机器必须两端一起更改。

```bash
cd /sw_home/m01084/yunlei/scripts/k31

# 节点0，保留前台终端。运行名换成尚未使用的名称。
DIST_INIT_ADDR=10.0.82.15:5000 bash server.sh 0 record_3k_new

# 节点1，在另一个容器终端执行；运行名和地址一致。
DIST_INIT_ADDR=10.0.82.15:5000 bash server.sh 1 record_3k_new

# 服务就绪后，节点0另开终端。
bash bench.sh record_3k_new 3k
```

两侧server都需要运行，不要求等rank0启动完成后才启动rank1。bench只在rank0执行，访问 `127.0.0.1:32432`；没有自动启动或停止服务。

调用链只有一层：`server.sh → python -m sglang.launch_server`；`bench.sh → 管理接口与 python -m sglang.benchmark.serving`。

### 4.2 关键服务参数

`server.sh` 保留原始模型、并行、量化和backend参数。这里列关键参数片段，完整命令以脚本为准：

```bash
--model-path /mxstorage/pde_ai/models/llm/Kimi/Kimi-K3.1-Pro_RTN-W48A8/vllm_quant_model
--tp-size 32 --ep-size 32 --attn-dp-size 2 --enable-dp-lm-head
--disaggregation-mode decode --disaggregation-transfer-backend fake
--expert-distribution-recorder-mode stat
--expert-distribution-recorder-buffer-size 256
--init-expert-location trivial --ep-num-redundant-experts 0
```

录制目录由 `SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR` 指向该运行的 `raw_stats/`。脚本默认 `RECORD_MODE=1`；正式性能测试设为0，避免录制缓存和采样带来的额外开销。

`--admin-api-key` 是SGLang管理接口认证，与陆吾账号无关。两个server和bench必须使用同一个值。现有脚本已使用一致的测试默认值；需要覆盖时，在对应终端提供同一个 `ADMIN_API_KEY` 环境变量即可。笔记不保存具体密钥。

### 4.3 固定bench矩阵

| 输入/输出 token | 并发上限 | 请求数 |
| --- | ---: | ---: |
| 3072 / 1024 | 1 / 16 / 32 / 64 | 3 / 48 / 96 / 192 |
| 131072 / 1024 | 1 / 2 / 4 | 3 / 6 / 12 |

`num-prompts=3×并发`；`random-range-ratio=1.0`、`seed=42`、`warmup-requests=0`，维持默认ignore_eos，让每条请求输出1024 tokens。两组可分别运行：

```bash
bash bench.sh record_3k_new 3k
bash bench.sh record_128k_new 128k
```

bench先检查 `/server_info` 的实际输入上限和KV容量，再按每个测试点执行：

```text
start_expert_distribution_record
→ benchmark
→ stop_expert_distribution_record
→ dump_expert_distribution_record
→ 校验请求、输出及非零统计
→ 合并已经成功的点
```

管理接口可用POST手动调用；下面仅展示接口形式，执行前需在终端设置与server一致的管理密钥：

```bash
BASE_URL=http://127.0.0.1:32432
curl --fail -X POST -H "Authorization: Bearer ${ADMIN_API_KEY}" \
  "$BASE_URL/start_expert_distribution_record"
# 在两次调用之间运行目标benchmark。
curl --fail -X POST -H "Authorization: Bearer ${ADMIN_API_KEY}" \
  "$BASE_URL/stop_expert_distribution_record"
curl --fail -X POST -H "Authorization: Bearer ${ADMIN_API_KEY}" \
  "$BASE_URL/dump_expert_distribution_record"
```

不要在 `bench.sh` 外额外start一次，再让bench重复start。直接使用bench时，上述接口由它管理。

### 4.4 统计shape和采样含义

每点原始 `logical_count` 为三维，含义为 `[缓冲forward步, 层维, 逻辑专家]`；本次窗口默认256，层维93、逻辑专家896。未填满的窗口可能有零行，较长运行会覆盖窗口外的旧步。

256不是请求数量，也不保证覆盖全部请求。原始统计先沿forward步求和得到 `[93, 896]`，再将各成功点实际观测的访问次数相加；没有对不同并发点做等权归一化。

最终PT只保存二维访问次数，启动布局计算器接受这一格式。需要扩大采样窗口时可设置 `RECORD_BUFFER_SIZE`，两节点取相同值；窗口缓存在GPU，增大窗口会增加显存和采样成本。

## 5. “专家统计为空或无效”的定位

最早 `record_01` 的3K四个点有非零统计，但128K第一个点的统计全零。服务日志显示：

- `max_total_num_tokens=116352`，实际输入限制不足128K。
- 128K请求再加fake handoff后需要131073个输入token，已超出当时上限。
- 请求未执行正常decode，无法得到有效专家统计。
- 当时看似很快的 `0.43s / 7198 tok/s` 是拒绝请求后的假成功指标，不能当作模型性能。

因此不能仅检查HTTP 200、脚本退出码或 `completed`。现有bench还检查每条请求的TTFT大于0、没有错误、输出长度均为1024，以及统计非空、非负、总和大于0。

修正后的3K文件只由四个有效3K点生成，128K失败点被排除；随后单独录制128K，才得到第二份有效文件。原README中的“未启动GPU”和“128K待验证”是脚本开发早期状态，不能覆盖后续真实日志与产物证明的进展。

### 长输入的容量调整与实际边界

当时重启128K录制服务使用：

```bash
# 节点0；节点1把rank改为1，运行名与所有参数保持一致。
MEM_FRACTION_STATIC=0.81 MAX_RUNNING_REQUESTS=32 CUDA_GRAPH_BS=16 \
  bash server.sh 0 record_128k_new

# 两侧服务就绪后，rank0执行。
bash bench.sh record_128k_new 128k
```

历史 `record_128k_02` 实际日志：`max_total_num_tokens=195136`，每DP运行请求上限16，实际capture `bs=[16]`，启动完成剩余显存约3.20 GB。

一条128K→1K请求加handoff并按64-token页对齐，约需132160个KV token；每DP同时两条约需264320。195136只够每DP一条，所以客户端并发4时出现排队：该点benchmark记录Concurrency约3.67，不能解释为GPU同时运行4条。

原3K服务请求graph BS64、全局max-running-requests64，而实际记录capture为 `[32]`，不能只看命令中的64。本次TP16 attention分组相关路径存在BS对齐/过滤，不能照搬1/2/4作为有效capture集合。

`mem-fraction-static`影响池预算；graph大小影响运行显存。仅缩小graph不保证KV池自动增大，因为本次实现中KV分配在capture之前；只改context-len也不会扩大实际KV池。0.81是这次录制的尝试和实测参数，不是所有OOM的通用解法。

## 6. 使用现有PT，不重新录制

### 6.1 两类负载分别加载

在两个节点提供相同文件路径，并在每次实验结束后正常停止本次服务、确认释放资源，再启动下一组。以下使用新的运行名：

```bash
cd /sw_home/m01084/yunlei/scripts/k31

# 3K静态布局：节点0。
RECORD_MODE=0 \
INIT_EXPERT_LOCATION=/external/ai/share/yunlei/k31_eplb/record_01_recovered_3k/expert_counts_3k.pt \
  bash server.sh 0 static_3k_new

# 节点1：同样环境变量和运行名，rank改成1。
RECORD_MODE=0 \
INIT_EXPERT_LOCATION=/external/ai/share/yunlei/k31_eplb/record_01_recovered_3k/expert_counts_3k.pt \
  bash server.sh 1 static_3k_new

# 两侧就绪后，节点0另一个终端。
RECORD_MODE=0 bash bench.sh static_3k_new 3k
```

128K使用其专用PT；服务参数示例沿用当时128K录制条件，仍须先检查实际容量：

```bash
# 节点0；节点1使用完全相同环境变量，把rank改为1。
RECORD_MODE=0 MEM_FRACTION_STATIC=0.81 MAX_RUNNING_REQUESTS=32 CUDA_GRAPH_BS=16 \
INIT_EXPERT_LOCATION=/external/ai/share/yunlei/k31_eplb/record_128k_02/expert_counts_all.pt \
  bash server.sh 0 static_128k_new

# 服务就绪后，节点0执行。
RECORD_MODE=0 bash bench.sh static_128k_new 128k
```

这些是手动复现命令，本轮整理没有执行。需要明确指定dist地址时，在两节点命令中加相同的 `DIST_INIT_ADDR`。

### 6.2 怎样做公平的OFF/ON对比

两侧都关闭录制，不启用在线EPLB，并固定其余变量：

```bash
# OFF服务关键参数。
--init-expert-location trivial --ep-dispatch-algorithm static --ep-num-redundant-experts 0

# ON服务关键参数；3K/128K换成各自对应PT。
--init-expert-location /对应负载的统计.pt --ep-dispatch-algorithm static --ep-num-redundant-experts 0
```

使用相同模型/代码、TP/DP/EP、mem-frac、KV dtype、graph与请求上限、负载及实际并发。录制开启的一侧不能直接作为正式性能基线。

现有 `server.sh` 在PT输入时显式加static dispatch；trivial分支没有显式加这一项。要求严格固定两侧dispatch时，使用已经两侧显式固定的case32配置，不把脚本的默认值当成已核实证据。

`SGLANG_LOG_EXPERT_LOCATION_METADATA=1` 会打印映射信息；ON还应看到：

```text
init_expert_location from init_by_eplb using ServerArgs.init_expert_location
```

这条日志加上实际PT参数和正常推理，可以证明统计加载路径生效；本身不能证明负载更均衡或吞吐提高。

### 6.3 现有ModelZoo case32

配置文件：

```text
/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/config_perf_32_decode_tp32dp2_eplb_off_on.json
```

它为3K/128K各设置OFF与ON服务，两侧均为static dispatch、冗余专家0、fake-prefill，只有 `--init-expert-location` 在默认布局和对应统计PT之间切换。入口保持原形式：

```bash
bash /sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/code/tools/luwu_distributed_kimik31_config.sh \
  /sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/config_perf_32_decode_tp32dp2_eplb_off_on.json
```

该命令用于已交付的陆吾容器，由平台提供节点和网络环境变量，不是平台提交命令，也不应直接在缺少这些变量的普通宿主机执行。

## 7. 已验证的结果与尚未验证的收益

| 证据 | 观察 | 能得出的结论 |
| --- | --- | --- |
| 两份统计manifest及PT校验 | 3K四点、128K三点；非零统计；shape `[93,896]` | 两份统计可供对应负载初始化 |
| `static_3k_01/server_rank0.log` | 出现 `init_by_eplb`，服务就绪，并至少完成并发1/16两个点 | 历史上已实际加载统计并执行推理；不称全部矩阵完成 |
| 2026-12-03已核对的case32 | ON七点完整，OFF七点启动超时 | ON路径跑通，尚不能给同组EPLB收益结论 |

case32 ON的输出吞吐，单位tok/s：

| 输入/输出 | 客户端并发上限 | 输出吞吐 |
| --- | ---: | ---: |
| 3K / 1K | 1 / 16 / 32 / 64 | 8.64 / 122.44 / 228.69 / 413.82 |
| 128K / 1K | 1 / 2 / 4 | 7.78 / 15.27 / 29.87 |

这是此前已检查的那次运行，不表示本轮重新查询了所有后续任务。没有完整OFF同条件数据，不把不同日期、不同参数、录制开启与关闭的结果拼成性能提升结论。

## 8. 产物与源码索引

- 脚本：`/sw_home/m01084/yunlei/scripts/k31/server.sh`、`/sw_home/m01084/yunlei/scripts/k31/bench.sh`、`README_eplb.txt`。
- 原3K录制结果及逐点原始PT：`/external/ai/share/yunlei/k31_eplb/record_01/bench/3k_1k_c*/`。
- 有效3K统计和排除说明：`/external/ai/share/yunlei/k31_eplb/record_01_recovered_3k/record_manifest_3k.json`。
- 128K统计、逐点结果和服务日志：`/external/ai/share/yunlei/k31_eplb/record_128k_02/`。
- 首次静态加载实测日志：`/external/ai/share/yunlei/k31_eplb/static_3k_01/server_rank0.log`。
- case32已核对运行日志：`/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/outputs/k31/Kimi-K31-W4A8/config_perf_32_decode_tp32dp2_eplb_off_on/20261203_034215.U79tPb/run.log`。
- 本轮沿用的结果核对报告：`/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/decode_perf_tasks_20261130/results_review_20261203.md`。
- 当前源码：`python/sglang/srt/eplb/expert_location.py`负责统计/映射加载和初始布局；`expert_distribution.py`负责录制与dump；`entrypoints/http_server.py`提供三个管理接口。仓库根为 `/external/ai/share/yunlei/repo/sglang`。

文件指纹：

```text
3K    28f8d191e1ba372f1875e8fc2f6d59e38214c8c684c7f8c756db99d5f309e0a1
128K  a20a9a447ecc6b7b5d90ae295364c6bd0fb80619dddddaeb29e2ca63d33ead78
```

继续工作时先核对原文件及相应日志。后续补测结果和最终EPLB收益在本篇更新，不再创建另一篇版本笔记。
