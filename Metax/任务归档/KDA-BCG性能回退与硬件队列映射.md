---
task_id: maca-kda-bcg-hwq-regression
title: KDA BCG 性能回退与硬件队列映射
created: 2026-12-10
updated: 2026-12-16
---

# KDA BCG 性能回退与硬件队列映射

## 当前结论与阅读顺序

**在本次 Kimi-K3.1 INT4 整网七点测试中，关闭 breakable prefill CUDA Graph（BCG）并保留当前计算流的 host 同步，吞吐最高。** 3K 输入、并发 32 时，原 eager 回读为 8661.91 tok/s，去掉逐层回读并在 forward 末尾同步后为 9209.95 tok/s，提升 6.33%。保持同步再开启 BCG 得到 8959.13 tok/s，较同步版 eager 低 2.72%。

早期的大幅回退可以在无模型、无通信 kernel、无 graph 的单测中复现。MACA 直接派发开启（DD1）时，计算未完成，另一条流提前提交对计算的间接等待。若二者位于同一 pipe 的不同硬件队列，计算 kernel 可能明显变慢。推迟等待的提交或把两条流分到不同 pipe，均可在已验证场景中恢复。驱动历史工单提到队列频繁切换，本次没有测得内部切换次数。

第 1～6 节说明流依赖、原始 trace、独立复现和队列调配。第 7 节说明为何最终选择 host 同步、同步加在哪里。第 8 节给出整网七点中位数。第 9 节单独分析两边都同步后仍有的小幅差距，这部分尚未定因。

## 1. 先明确流、队列和等待方向

|符号|含义|
|---|---|
|F|forward 计算流，提交模型计算或 graph replay|
|S|模型中的 scheduler 流；未使用独立 PP 通信流时，相关发送路径沿用它。单测用普通流模拟|
|M|模型中 MCCL 执行通信的流；单测用普通 GPU stream 模拟，只提交等待，不运行通信 kernel|
|C|图捕获时使用的流，不能自动等同于 replay 提交流 F|
|ready|F 完成计算后记录的事件|
|E|S 等待 ready 后记录的事件，随后由 M 等待|
|HWQ|硬件队列，mcTracer 字段为 Hardware queue ID|
|pipe|该队列所属的硬件通路，mcTracer 字段为 Pipe ID；同一 pipe 下可以有多个 HWQ|
|DD0 / DD1|进程启动前设置 `MACA_EXT_DIRECT_DISPATCH=0 / 1`，与 BCG 开关是两个独立变量|

实际依赖链：

```text
F：计算 / graph replay → record(ready)
                            ↓
S：                  wait(ready) → record(E)
                                      ↓
M：                              wait(E) → 通信（模型）
                                           无通信（单测）
```

是 M 间接依赖 F，不是 F 主动调用 wait 等 M。异常之处是：M 上尚未满足的等待，会伴随同 pipe 的 F 计算变慢。

软件依赖仍然存在，换 pipe 没有让 M 越过事件提前执行。改变的是映射和硬件调度干扰。

SGLang 代码对应入口：

- `python/sglang/srt/model_executor/model_runner.py`：创建 `forward_stream`。
- `python/sglang/srt/managers/scheduler.py`：创建 `schedule_stream`，进入调度循环。
- `python/sglang/srt/managers/scheduler_pp_mixin.py::_pp_launch_batch`：在 F 上运行 batch，随后记录完成事件。
- 同文件 `_pp_send_output_to_next_stage`：最后一级 PP 用完成事件作为 `ready_event`，异步发送输出。
- 同文件 `_pp_send_dict_to_next_stage`：当前通信上下文先等待 ready_event，再调用发送。
- `python/sglang/srt/distributed/parallel_state.py`：异步路径调用 `torch.distributed.isend`。

库内部 `record(E,S)` 和 `wait(E,M)` 的精确事件配对来自独立 native interceptor。当前 mcTracer API 记录缺少相应事件句柄时，不能仅靠 API 名称相邻就配对 E。

## 2. 原模型 trace 已经看到了什么

采集配置：12层 PP2TP2，BCG ON，3K输入、输出1、c32、32个请求；DD0/DD1分别运行。以下是 PP1TP0 的实际映射，两种 DD 设置相同：

|角色|stream ID|HWQ|pipe|优先级|
|---|---:|---:|---:|---|
|F|16|208|2|Normal|
|S|31|212|3|Normal|
|M|12|209|2|High|
|C|28|208|2|Normal|

F、M 是同 pipe、不同 HWQ。相应 PP0 的 F、M 位于不同 pipe。这里的编号仅属于本批次、本进程，不能套用到新运行。

重新离线核对 PP1TP0 的 GPU 事件：排除初始化和小 chunk，再排除首尾大 chunk，比较中间9个大 chunk forward。对应 kernel 的 grid/block/mem签名一致；这些字段不能单独代替完整shape/dtype记录。

|Kernel 原始名称|每份样本数|DD0 单次中位数|DD1 单次中位数|DD1/DD0|
|---|---:|---:|---:|---:|
|`l2norm_fwd_kernel`|72|576.441 μs|1506.652 μs|2.614|
|`_causal_conv1d_fwd_kernel`|36|2739.451 μs|5456.241 μs|1.992|

因此，这组模型 trace 确认 DD0 的这些关键 kernel 更快，且恢复没有伴随 F/M 映射变化。不能将局部 kernel 加速比直接当作整网吞吐加速比。

原始 JSON：

- [DD0 PP1TP0](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/mctracer_streamview83_20261209/model_traces/dd0_PP1TP0_pid34376.json)
- [DD1 PP1TP0](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/mctracer_streamview83_20261209/model_traces/dd1_PP1TP0_pid38087.json)
- [本次窗口与计时核对](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/mctracer_streamview83_20261209/dd0_dd1_kernel_timing_check_20261210.json)

DD1是工具原生完整输出。DD0因工具后处理异常，使用同批次、同PID的API/GPU原件与Stream原件生成派生合并文件，未修改原事件字段、时间戳和ID；来源SHA与合并记录保留在原目录，不能称为原生完整导出。

## 3. 独立单测如何对应整网

单测不依赖 SGLang、模型权重、分布式进程组或 MCCL。保留实际 F→S→M 等待链，以相同输入/输出上的 norm 作为计算负载。

- BF16输入 `[393216,128]`，固定grid24576/block512，形状来自脚本。
- 每轮1040次相同norm；graph版本是5个图，每图208次。
- 流初始化顺序和数量固定；改变目标等待流、DD、优先级、队列配额或标记。
- O：不向目标M/P提交等待；M：向选定M提交等待；P：改为另一条固定软件流提交等待；Oreturn：恢复无目标等待。
- P只是一个对照流的名称，不保证在所有配额下都快。

核心隔离结果：

|改变项|结果与含义|
|---|---|
|M换到另一pipe|恢复，支持映射因素|
|DD1改DD0，保持映射|恢复，DD运行模式有影响|
|eager、不捕获且无CPU回读|仍能复现，graph不是必要条件|
|先CPU回读/同步计算，再提交M等待|恢复，等待提交时机有影响|
|M使用Low优先级，仍与F同pipe|仍慢约45%，High优先级不是必要条件|
|完全去掉通信kernel，仅保留等待|仍可复现，实际通信带宽竞争不是必要条件|

这里的“不是必要条件”只针对已验证的复现，不代表所有模型路径行为完全相同。

## 4. 手工队列配额有效，但不是通用修复

节点10.0.82.15、die1、MACA3.10.0.12.exp；固定DD1，仅改变 `MACA_EXT_PRIORITY_QUEUE_POLICY`。

|值|实际High/Normal/Low HWQ数量|观察|
|---|---|---|
|0 或 0x844|8/4/4|原High、Low目标均能触发|
|0x5A1|5/10/1|原High目标仍与F同pipe，仍慢；Low目标分开后恢复|
|0x484|4/8/4|原High、Low目标与F分开，均恢复；另一条P流与F同pipe，转而变慢|

无profiler，每轮1040次norm，单位ms：

|策略/目标|O|M|P|Oreturn|
|---|---:|---:|---:|---:|
|0 / High|602.093|1566.108|602.078|602.082|
|0 / Low|602.086|871.017|602.060|602.080|
|0x484 / High|602.074|602.079|1555.607|602.087|
|0x484 / Low|602.094|602.104|1579.944|602.140|

所以，0x484是当前固定初始化的恢复候选，不能设成所有模型/PP/TP的默认值。流数量、创建顺序和实际活跃流变化后，需要重新核对。

## 5. UMD Jira 补充了哪一层解释

[MC3-7071](https://jira.metax-tech.com/browse/MC3-7071)记录了vLLM新增异步流后，DD1出现回退：活跃流同pipe时慢，调整配额分到不同pipe后恢复。一个模型有效的配额，在另一个模型上并不一定有效。工单还记录了Low/Normal同pipe的情况，与本轮Low等待流仍触发相符。

固件分析评论368896指出：同pipe执行时，计算队列与等待BarrierAnd的队列反复切换；不同pipe场景更快；推迟BarrierAnd提交后，两种场景差异明显缩小。文中的IB是indirect buffer，不是InfiniBand。

[MC3-8175](https://jira.metax-tech.com/browse/MC3-8175)承接改进，按流的活跃程度自适应调配HWQ。方案在合适的同步点、利用已有队列资源尽力调整，不强制迁移无法安全清空的队列；不是完整的流依赖图优化器。

合入说明明确要求：

```text
MACA_WIP_STREAM_HWQ_MAPPING_MODE=1
nvtag "ActiveStreamsToHwQueues_Balanced"
```

工单标记Done/Fixed，修复版本SW_SDK_1243，评论确认于2026-06-26进入master。这表示自动调配功能完成，不表示所有同pipe等待问题都被彻底消除。环境变量默认是1，也不证明框架已经发出标记并成功迁移。

## 6. NVTX 自动调配在独立单测中的效果

NVTX的push/pop是同一CPU线程上的区间标记，不是GPU事件，不创建流，也不自动同步GPU。本例字符串由MACA runtime识别为监控通知，不需要运行mcTracer才生效。

标记放在图捕获之后，覆盖四轮真实预热：

```python
torch.cuda.nvtx.range_push("ActiveStreamsToHwQueues_Balanced")
try:
    # 提交F计算，以及S、M的真实依赖等待。
    # 在预热中调用mcStreamSynchronize(NULL)，提供调配机会。
    # 等待本轮完成，然后继续预热。
    ...
finally:
    torch.cuda.nvtx.range_pop()
```

三组都执行相同预热和NULL stream同步，只改变mode和标记。正式计时段不新增同步、不新增CPU回读。无profiler每阶段排除首轮，取后3轮中位数：

|mapping mode|标记|O|M|P|Oreturn|
|---|---|---:|---:|---:|---:|
|0|有|602.112|1575.898|602.088|602.079|
|1|无|602.081|1574.472|602.084|602.068|
|1|有|602.086|602.087|602.095|602.093|

单位ms。实验组四轮预热为1584.061、602.120、602.109、602.105 ms。正式M阶段提交等待时，E仍未完成；数值校验通过。

mcTracer配对采集记录到：

|角色|无标记|有标记|
|---|---|---|
|F / stream15|HWQ4 / pipe1|预热中迁移为HWQ12 / pipe3|
|M / stream17|HWQ6 / pipe1|不变|
|S / stream30|HWQ8 / pipe2|不变|
|C / stream27|HWQ4 / pipe1|不变|

迁移的是F，而非M。C仍留在原队列，所以不能把捕获流标签当作F的当前映射。

- [无标记trace](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/nvtx_tune15_20261210/mode1_notag_trace/tracer_out_20261210133211/tracer_out-58547.json)
- [有标记trace](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/nvtx_tune15_20261210/mode1_tag_trace/tracer_out_20261210133245/tracer_out-58643.json)

有标记trace中，F迁移时间为1796880781070065537 ns，正式阶段起点为1796880782891783589 ns，迁移先于正式计时。打开Stream View的Stream15可看到两段映射。

### 重放入口

在具备本轮依赖且GPU空闲的目标容器中，以下命令会实际运行GPU单测。输出文件必须尚不存在：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate base
cd /external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/nvtx_tune15_20261210
export MACA_VISIBLE_DEVICES=1 MACA_EXT_DIRECT_DISPATCH=1 MACA_EXT_PRIORITY_QUEUE_POLICY=0

MACA_WIP_STREAM_HWQ_MAPPING_MODE=1 python nvtx_probe.py \
  --target high --m-slot 2 --execution graph --probe --rounds 3 \
  --tune-tag --output repeat_tag.json

# 对照：其它设置相同，去掉标记。
MACA_WIP_STREAM_HWQ_MAPPING_MODE=1 python nvtx_probe.py \
  --target high --m-slot 2 --execution graph --probe --rounds 3 \
  --output repeat_notag.json
```

`--probe`查询E是否尚未完成；脚本输出逐轮时间、配置、流ID和预热结果。要采集映射，在Python命令前加`mcTracer -t api,stream`并使用新输出路径；mcTracer会另生成tracer_out目录，脚本的--output不是mcTracer输出开关。

## 7. 从裁剪模型到整网，为什么最终选 host 同步

### 7.1 NVTX 能改变映射，但整网恢复不稳定

在 SGLang 的 PP 调度循环里，GPU worker 从真实 prefill 开始观察计算、跨流等待和发送，在前几次迭代提供默认流同步点。观察窗口结束后停止打标和调配同步。下文的 NVTX4 指前 4 次 prefill 迭代的调配预算，与客户端预热次数无关。

12 月 10 日在 83 上跑 12 层 PP2TP2，BCG 开启，DD1，3K c32、96 个请求。固定 mapping mode 为 1 时，无调配的三轮平均输入吞吐为 8600.16 tok/s，加 NVTX4 后为 10521.50 tok/s。保留相同标记和同步、只把 mode 改为 0，结果为 8559.48 tok/s。另一次使用运行时默认映射配置的 NVTX4 复测为 10876.73 tok/s。

裁剪模型的 mcTracer 记录解释了为什么不能只看“调配已完成”日志。PP1 TP0 上的 F 和 M 起初都在 pipe 2，第一次调配后一起迁到 pipe 3，此后才分到 pipe 3 和 pipe 1。另采的 Torch Profiler 中，同一 launch 签名的 l2norm 单次中位数从 1508.50 降到 576.46 μs，causal conv 从 5517.95 降到 2740.35 μs。性能、算子时间和映射分别采集。

12 月 11 日在 RoCE 上跑完整 PP8TP4、CP4 模型。以下是同一任务的 3K c32 单轮正式结果，每个配置另跑预热。历史记录中的 J 指完整 BCG replay 后等待当前计算流一次。

| 配置 | 输入吞吐（tok/s） |
|---|---:|
| DD1，BCG OFF，原回读 | 8668.12 |
| DD1，BCG ON，replay 后同步 | 8949.93 |
| DD1，BCG ON，NVTX4 | 6603.93 |
| DD0，BCG ON | 8750.03 |

另在 12/15 双机上，32 个 rank 全部报告 NVTX4 窗口完成，3K c32 三轮平均仅 6270.01 tok/s。前移 c32 预热、等流水线填满再打标、仅在窗口内同步计算流，均未稳定恢复。共享目录中还保留了机器到期后完成的 NVTX32 重启数据，三轮为 5351.05、3626.71、3912.04 tok/s。资源独占性无法复核，这组三轮仅作记录，不能据此量化增加次数的影响。

**结论**　NVTX 在裁剪模型中有效。整网缺少逐 rank 的完整映射证据，无法判断哪些等待流实际迁移成功。最终保留 host 同步方案，NVTX 调配实现另存为 [patch](/external/ai/share/yunlei/AgentWork/k31_pp_host_sync_cleanup_20261212/67c68bd856_nvtx.patch)，当前同步方案无需配置调配次数。

[裁剪模型性能与映射](/external/ai/share/yunlei/AgentWork/kda_nvtx_sglang83_20261210/README.md) · [默认映射复测](/external/ai/share/yunlei/AgentWork/kda_nvtx_sglang83_20261210/default_mode_sweep/README.md) · [整网四组结果](/external/ai/share/yunlei/AgentWork/k31_case26_roce_fourarms_20261211/final_verified_results.json) · [双机 NVTX4](/external/ai/share/yunlei/AgentWork/k31_nvtx_full1215_20261211/nvtx4_original_verified.json) · [NVTX32 原始记录](/external/ai/share/yunlei/AgentWork/k31_nvtx_full1215_20261211/runs/nvtx32_restart1/summary.jsonl)

### 7.2 为什么减少同步后还要保留一次

原来 eager KDA 每层读取设备标量 `int(query_start_loc[-1])`。CPU 需要等 GPU 产出这个值，后续等待也就晚一些提交。KDA 退出图后性能恢复，曾让人怀疑是 KDA 在图内执行效率差。去掉逐层回读的 eager 对照进一步缩小了问题范围。

12 月 11 日，15 号机同组 die，12 层 PP2TP2，3K c32，关闭 BCG，DD1。每组完整预热一次再测三轮。

| eager 路径 | 输入吞吐三轮均值（tok/s） | 相对原回读 |
|---|---:|---:|
| 每层读设备标量 | 11036.32 | 基线 |
| 复用 token 元数据，末尾不等待 | 9094.24 | −17.60% |
| 复用 token 元数据，forward 末尾等待一次 | 11623.01 | +5.32% |

PP1 TP0 的 causal conv 在相同 grid `[3,384,72]` 下，单次中位数依次为 2661.12、5400.45、2672.64 μs。同步版补采 trace 使用了另一组 die，支持相同趋势。另一个同服务 BCG 实验保持图、地址和流不变，按“关闭同步 → 开启同步 → 关闭同步”切换，吞吐为 8555.12 → 11515.69 → 8553.75 tok/s。

这两组对照分别说明，eager 也会遇到原来的退化，调整 CPU 提交等待的时机就能恢复。逐层回读带来多次 CPU 停顿。将等待集中到当前 stage 的计算末尾，既能减少停顿，又能让接下来的 PP 等待在计算完成后提交。

[双机 BCG 可逆实验](/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/prefill_perf_tasks_20261130/j_normal_dual_20261208/dual_validation_report.md) · [eager 三组实测](/external/ai/share/yunlei/AgentWork/k31_prefill_host_sync_20261211/REPORT.md) · [Torch Profiler 原始路径](/external/ai/share/yunlei/AgentWork/k31_prefill_host_sync_20261211/trace_index.json)

### 7.3 最终代码怎么执行

以下链接对应 12 月 16 日工作区。同步修复的本地提交为 `40f64144b6a`，历史 rebase 会改变提交哈希。先用 [模型范围检查](/external/ai/share/yunlei/repo/sglang/python/sglang/srt/model_executor/runner_utils/prefill_host_sync.py#L18) 判断 Kimi-K3.1、compressed-tensors 和至少一组 INT4 权重。该 checkpoint 在 `compression_config` 保存 INT4、INT8 混合权重信息，因此要复用加载器的 `resolve_checkpoint_quant_spec`。只看 `hf_quant_config` 会漏掉它。两节点均已用[实物配置](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/attempts/scope_metadata/evidence/scope_fix_confirmed.json)核对。

1. **eager**　在 [KDA backend](/external/ai/share/yunlei/repo/sglang/python/sglang/srt/layers/attention/linear/kda_backend.py#L1161) 优先读取 `forward_metadata.logical_num_tokens`，缺失时保留设备标量回读兜底。正常情况下 CPU 序列长度已足够计算 token 数。[EagerRunner](/external/ai/share/yunlei/repo/sglang/python/sglang/srt/model_executor/runner/eager_runner.py#L395) 在普通 forward 或 CP forward 返回后调用同步函数。
2. **BCG**　在 [breakable backend](/external/ai/share/yunlei/repo/sglang/python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py#L311) 的 `self._graphs[shape_key].replay()` 返回后调用一次同步函数，覆盖当前 stage 本次 replay 的所有分段。图外仍可执行后续处理，例如末级的 logits 计算。
3. **PP 调度**　CPU 在 F 上等已提交的工作完成，再继续执行调度器后续逻辑。非末级发送 hidden states，末级回传结果。[PP 发送路径](/external/ai/share/yunlei/repo/sglang/python/sglang/srt/managers/scheduler_pp_mixin.py#L1089) 的事件依赖和异步发送保持原样。这里没有把 isend 改成阻塞 send，也没有等待所有 GPU 或所有 PP stage。

[同步函数](/external/ai/share/yunlei/repo/sglang/python/sglang/srt/model_executor/runner_utils/prefill_host_sync.py#L41) 的核心代码如下。

```python
if (
    supported_model
    and envs.SGLANG_ENABLE_PREFILL_HOST_SYNC.get()
    and is_maca()
    and get_parallel().pp_size > 1
    and forward_mode.is_extend_without_speculative()
    and not torch.cuda.is_current_stream_capturing()
):
    torch.cuda.current_stream().synchronize()
```

[开关默认值](/external/ai/share/yunlei/repo/sglang/python/sglang/srt/environ.py#L2089) 为 True，显式设置 `SGLANG_ENABLE_PREFILL_HOST_SYNC=0` 可关掉新增的等待。PP1、decode、target verify 和捕获期间不执行这次同步。模型限制作用于新增等待。临时强制回读开关已删除，关闭 host 同步不会恢复旧版逐层回读。

## 8. 整网七点结果与实际选型

12 月 12 日 RoCE 任务 `3a180083-ff57-475f-8a46-7a24fd05fd28` 使用两台机器、32 个逻辑 GPU，完整 Kimi-K3.1 W4A8，PP8TP4、prefill CP4 interleave。固定 DD1、NVTX 调配关闭、chunk 8192、KV INT8、Mamba BF16/320、mem-frac 0.81，关闭 radix cache 和 decode graph。BCG ON 使用 breakable，捕获桶为 3072、6144、8192。

输入 3K 和 128K 分别为 3072 和 131072 token，输出 1 token。c 表示设定并发，正式请求数为 3×并发。随机负载，seed 42，未开 profiler。每组先预热 8 轮 3K c32，其他六点各预热 1 轮。42 轮预热和 63 轮正式测试全部通过，两个节点均记录到 BCG 命中。表中只取每点三轮正式输入吞吐的中位数，单位 tok/s。

| 输入与并发 | OFF 原回读 | OFF＋同步 | OFF＋同步相对原回读 | ON＋同步 | ON＋同步相对 OFF＋同步 |
|---|---:|---:|---:|---:|---:|
| 3K c1 | 1114.79 | **1142.34** | +2.47% | 1119.71 | -1.98% |
| 3K c16 | 5948.96 | **6385.22** | +7.33% | 6194.47 | -2.99% |
| 3K c32 | 8661.91 | **9209.95** | +6.33% | 8959.13 | -2.72% |
| 3K c64 | 9431.44 | **9988.37** | +5.90% | 9730.96 | -2.58% |
| 128K c1 | 6535.21 | **6969.23** | +6.64% | 6905.69 | -0.91% |
| 128K c2 | 8474.54 | **8963.79** | +5.77% | 8922.57 | -0.46% |
| 128K c4 | 8745.28 | **9267.58** | +5.97% | 9188.13 | -0.86% |

第一组比例同时包含“去掉强制逐层回读”和“末尾加一次同步”两项变化。第二组比例在双方都有同步的条件下比较 BCG 开关。比例均由未四舍五入的中位数相除再减 1。

**选型**　这七个点中，关闭 BCG 并保留 host 同步的吞吐最高。3K c32 从 8661.91 提高到 9209.95 tok/s，启用 BCG 后为 8959.13 tok/s。若必须使用 BCG，保留同步仍可规避已复现的大幅退化。

数据来自冻结快照 `67c68bd856ee` 加当时两处工作区修改，包含用于对照的回读开关。随后移除了临时开关和 NVTX 补丁，并把同步改为默认开启。七点结果对应实测快照，后续 rebase 的版本未凭此重新验收。长输入的裁剪模型在基线和候选上都出现过重复输出波动，整网精度尚未由这组性能实验验证。

[逐轮数据](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/performance_results.csv) · [结果与原始文件索引](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/final_verified_summary.json) · [同口径旧版结果](/external/ai/share/yunlei/AgentWork/k31_readback_fullmatrix_roce_20261212/final_verified_summary.json) · [启动与测量流程](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/replay.md) · [Excel 明细与对比](/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/prefill_perf_tasks_20261130/result_summary_latest_20261201/prefill_results.xlsx)

Excel 的性能明细保留输入吞吐中位数所在轮次，TTFT 等其他指标也取该轮。Excel 对比页两列提升都以原回读为基线，本节最后一列则专门比较两组同步路径。

## 9. 两边都同步后，为什么 BCG 仍慢一点

**确认到的范围**　两次整网七点实验中，3K c32 的 ON＋同步相对 OFF＋同步分别低 2.79% 和 2.72%。新版每个点的三轮 ON 吞吐都低于该点最慢的一轮 OFF＋同步。3K 差距较稳定，128K 的差距均小于 1%。两次任务节点组合不同，测试顺序固定，每点只有三轮，不能据此确定所有环境下的差值。

### 9.1 用正式运行日志核对分批

在 [run.log](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/attempts/scope_metadata/runs/20261212_174826.irH2mB/run.log) 找到对应的 `[BENCH]` 和 `[VERIFIED]`，从 `Starting main benchmark run` 之后按 PP0、ATTN_CP0、TP0 过滤 `Prefill batch`，只统计正式请求。可以直接比较 3K c32 第一轮 [OFF＋同步](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/attempts/scope_metadata/runs/20261212_174826.irH2mB/run.log#L46686)、[ON＋同步](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/attempts/scope_metadata/runs/20261212_174826.irH2mB/run.log#L79304) 和 [128K c4 ON＋同步](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/attempts/scope_metadata/runs/20261212_174826.irH2mB/run.log#L94130)。

| ON＋同步，每轮 | PP0 的 batch 数 | 恰好 8192 token | 图命中数 |
|---|---:|---:|---:|
| 3K c32 | 37 | 11（29.73%） | 37 |
| 128K c4 | 192 | 181（94.27%） | 185 |

3K c32 三轮配对中，OFF 与 ON 的每批序列数、token 数和顺序都一致。以第一轮为例，前几批为 3072、8164、8192、8098、8192、8170。将每轮前 6 批、后 4 批排除，保留第 7～33 批。第一轮中间 27 批共 220655 个日志 token，按最近可用桶估算为 221184 行，多 529 行，约 0.24%。这个估算只描述 token 行数，各算子处理有效行和补齐行的方式不同。

在同一窗口，先取每轮 PP0 日志推进吞吐的中位数，再对三轮取中位数，OFF＋同步约 10886.73，ON＋同步约 10603.90 tok/s，低 2.60%。这说明中段已有差距。推进指标包含等待和调度，不能换算为纯 GPU kernel 耗时。仅按补齐行数等比例增加计算的解释也不充分。

### 9.2 有哪些线索，哪些仍待证明

12 月 12 日正式测试没有采集对应的 profiler trace。下表来自 [12 月 6 日的历史 trace 分析](/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/prefill_perf_tasks_20261130/profile_case26_steps24_ib_kda_eager_20261206/analysis_3k_c32_20261206/report.md#L77)，当时两组都让 KDA 走 eager，和这次两边都加同步的配置不同。历史 PP7 TP0 的数据为每步事件耗时之和，不能直接相加后解释端到端差额。

| 历史观察 | OFF → ON | 这次优先核对什么 |
|---|---|---|
| FlashMLA sparse | 50.826 → 65.616 ms/step | 同一 launch 签名中 grid 4088 慢约 41.5%，grid 4096 仅慢约 2.2%。检查有效行、topk 布局和参数 |
| copy kernel | 5.224 → 7.450 ms/step | 静态输入、输出 buffer 的额外写入是否落在关键路径 |
| GPU memcpy | 0.534 → 2.183 ms/step | 对照实际字节数与重叠区间 |
| quant、KDA conv | 51.433 → 51.437、12.375 → 12.377 ms/step | 当时没有再现早期成倍退化，本轮仍需核对 |

BCG 在 [加载 batch](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/attempts/scope_metadata/source/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py#L2000) 时选择捕获桶并填充静态 buffer。[DSA indexer](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/attempts/scope_metadata/source/python/sglang/srt/layers/attention/dsa/dsa_prefill_cuda_graph.py#L184) 写入固定地址的 topk 结果并处理无效行。[KDA 图路径](/external/ai/share/yunlei/AgentWork/k31_updated_fullmatrix_roce_20261212/attempts/scope_metadata/source/python/sglang/srt/layers/attention/linear/kda_prefill_graph.py#L120) 按桶和序列上限分配固定表与 grid。上述代码提供候选机制。历史 grid 不能代表本次完整 shape、stride 或 dtype，旧 trace 也不能证明这次 2.72% 来自某个算子。

**最小补测，尚未执行**　固定同一份代码、同一组节点、DD1、host 同步开启，只切 BCG。先交叉运行 OFF → ON → ON → OFF，各自充分预热，复核 3K c32 和 128K c4 的无 profiler 吞吐。另采四组 Torch Profiler，逐 rank 对齐实际 token、序列组成、CP 局部有效行与桶大小，分开比较满桶和非满桶。先看慢 stage 的计算流耗时并集、未隐藏通信和空闲时间，再核对 DSA、KDA、copy 及 CPU 元数据准备。如果 DSA 差异集中在非满桶，继续固定输入和地址，单独改变 topk 有效行与布局。只有干预后相应算子和关键路径差距同步收窄，才把它列为已证实原因。

## 10. mcTracer 的可复用用法与智能体沉淀

三种记录要分开：GPU kernel的dur是执行持续时间；mcGraphLaunch等API的dur是CPU调用时间；Stream View长条是队列映射生命周期。已验证版本的原生ts/dur单位为ns，不要与torch profiler通常使用的μs混淆。

同一个stream可能有多段映射，必须按时间保留。每个device的busy应取kernel区间并集，不能把重叠kernel直接求和当wall time，更不能跨rank直接相加。

采集优先使用：

```bash
mcTracer -t api,stream python repro.py
```

在本轮3.10.0.12.exp工具中，`--merge`不受支持；参数应以实际帮助为准。mcTracer用于抓数据，旧JSON通过viewer或离线脚本查看。多进程采集需正常退出目标服务，等待worker与工具完整导出；不可先杀tracer。缺Stream View不能直接归因于graph，不同辅助进程只有metadata可能正常。诊断性退出/GDB绕过方案受版本限制，不作为默认生产修改。

本轮已新增并安装 `maca-mctracer` 技能，接入 `maca-sglang-workflow` 与MACA助手角色。含采集/导出、API/GPU/映射判读、NVTX调配说明及独立离线脚本。已用真实模型DD0、NVTX迁移trace验证，并检查整数ns、每device重叠并集、窗口过滤和拒绝覆盖行为；未提交技能库Git。

- [技能入口](/sw_home/m01084/yunlei/Tools/metax_model_master_skills/skills/maca-mctracer/SKILL.md)
- [离线脚本](/sw_home/m01084/yunlei/Tools/metax_model_master_skills/skills/maca-mctracer/scripts/inspect_trace.py)

## 证据与交付索引

以下是本机/共享文件系统路径；在Windows或GitHub页面上查看笔记时，需要对应挂载或复制产物，链接不会自动下载服务器文件。

|材料|路径|
|---|---|
|模型映射与原复现说明|[STREAMVIEW_FINDINGS.md](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/mctracer_streamview83_20261209/STREAMVIEW_FINDINGS.md)|
|Low优先级单测|[priority15 REPORT.md](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/priority15_20261210/REPORT.md)|
|队列配额对照|[queue_policy15 REPORT.md](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/queue_policy15_20261210/REPORT.md)|
|NVTX完整说明及脚本|[nvtx_tune15 README.md](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/nvtx_tune15_20261210/README.md)|
|NVTX单测包|[umd_nvtx_tune_repro_20261210.tar.gz](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/umd_nvtx_tune_repro_20261210.tar.gz)|
|队列配额单测包|[umd_queue_policy_repro_20261210.tar.gz](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/umd_queue_policy_repro_20261210.tar.gz)|
|精确事件配对|[isend_native_chain.json](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/evidence/isend_native_chain.json)|
|智能体技能安装与验证|[skill_mctracer_20261210](/external/ai/share/yunlei/AgentWork/kda_bcg_report_20261209/skill_mctracer_20261210)|

各节结果按实验时间和配置分别引用。第 7～9 节附后续整网结果、实测快照与待验证项。
