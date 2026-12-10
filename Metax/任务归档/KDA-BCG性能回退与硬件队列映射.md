---
task_id: maca-kda-bcg-hwq-regression
title: KDA BCG 性能回退与硬件队列映射
created: 2026-12-10
updated: 2026-12-10
---

# KDA BCG 性能回退与硬件队列映射

## 本轮范围与结论

本篇整理本轮围绕 KDA breakable prefill CUDA Graph（BCG）回退的核心证据：mcTracer 的流映射与 kernel 计时、DD0/DD1 对比、等待流优先级、队列配额、UMD 历史问题以及 NVTX 自动调配。旧32层单轮结果不再展开。早期“让 KDA prefill 退出 graph 后恢复”是排查起点，本轮重点解释触发条件并验证更直接的恢复方法。

当前高置信度结论是：在已复现的 MACA DD1 场景中，计算尚未完成时，另一条流提前提交对该计算的间接等待；当两条流使用同一 pipe 下的不同硬件队列时，计算 kernel 可明显变慢。改变映射使它们分处不同 pipe，或推迟等待的提交，能在单测中恢复。DD0 在相同映射下也恢复。

这不是“graph 必然使 KDA kernel 变慢”：没有 graph、没有通信 kernel 的独立单测也能复现。早期 eager 路径的 CPU 回读会同步计算，改变等待提交时机；退出 graph 的恢复不应简单解释成算子实现不同。

UMD 历史 Jira 给出的机制是同 pipe 内频繁 queue switch。本轮具有等待、映射和性能干预证据，但没有直接测量本次复现的内部 queue-switch 次数。历史案例突出 kernel 间 gap，而本轮主要看到 kernel 持续时间增加，需要保留这一差别。

最新进展：在 MACA 3.10.0.12.exp 的独立单测中，`MACA_WIP_STREAM_HWQ_MAPPING_MODE=1` 配合指定 NVTX 标记和预热同步点，实际迁移了计算流，消除了退化；正式计时段没有新增同步。整网的插入位置、各 rank 调配成功率及吞吐收益尚未验证。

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

- [DD0 PP1TP0](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/mctracer_streamview83_20261209/model_traces/dd0_PP1TP0_pid34376.json)
- [DD1 PP1TP0](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/mctracer_streamview83_20261209/model_traces/dd1_PP1TP0_pid38087.json)
- [本次窗口与计时核对](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/mctracer_streamview83_20261209/dd0_dd1_kernel_timing_check_20261210.json)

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

## 6. NVTX 自动调配：本轮已经验证成功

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

- [无标记trace](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/nvtx_tune15_20261210/mode1_notag_trace/tracer_out_20261210133211/tracer_out-58547.json)
- [有标记trace](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/nvtx_tune15_20261210/mode1_tag_trace/tracer_out_20261210133245/tracer_out-58643.json)

有标记trace中，F迁移时间为1796880781070065537 ns，正式阶段起点为1796880782891783589 ns，迁移先于正式计时。打开Stream View的Stream15可看到两段映射。

### 重放入口

在具备本轮依赖且GPU空闲的目标容器中，以下命令会实际运行GPU单测。输出文件必须尚不存在：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate base
cd /external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/nvtx_tune15_20261210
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

## 7. SGLang 集成建议与未完成项

本轮没有修改SGLang生产代码。拟议插入层是每个scheduler rank的PP调度循环：

1. 第一次代表性prefill提交前push。
2. 保持区间跨越forward、PP发送和等待；不能只包model.forward，因为发送可能延迟到后续microbatch。
3. 代表性预热结束，确认pipeline及跨rank通信能够安全排空后，提供调配同步点，再pop。
4. 正式请求保持原异步路径，不逐batch加全局同步。

tokenizer或客户端中的NVTX标记不能代替GPU worker中的标记。`server_is_idle`仅反映调度循环观察，不能直接作为所有GPU工作和通信完成的证明。

下一步有价值的验证是：相同预热的mode0+tag、mode1无tag、mode1+tag三组整网对照；检查每个rank真实映射、等待仍存在、输出正确，并用无profiler性能验证收益。还需要看不同PP/TP、流初始化和活跃流组合下是否稳定生效。

因此目前可推荐继续验证自动调配路线，但不能称已完成整网修复，也不能保证任意位置只加push/pop就有效。

## 8. mcTracer 的可复用用法与智能体沉淀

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
|模型映射与原复现说明|[STREAMVIEW_FINDINGS.md](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/mctracer_streamview83_20261209/STREAMVIEW_FINDINGS.md)|
|Low优先级单测|[priority15 REPORT.md](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/priority15_20261210/REPORT.md)|
|队列配额对照|[queue_policy15 REPORT.md](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/queue_policy15_20261210/REPORT.md)|
|NVTX完整说明及脚本|[nvtx_tune15 README.md](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/nvtx_tune15_20261210/README.md)|
|NVTX单测包|[umd_nvtx_tune_repro_20261210.tar.gz](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/umd_nvtx_tune_repro_20261210.tar.gz)|
|队列配额单测包|[umd_queue_policy_repro_20261210.tar.gz](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/umd_queue_policy_repro_20261210.tar.gz)|
|精确事件配对|[isend_native_chain.json](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/evidence/isend_native_chain.json)|
|智能体技能安装与验证|[skill_mctracer_20261210](/external/ai/share/yunlei/repo/sglang/kda_bcg_report_20261209/skill_mctracer_20261210)|

较早报告代表当时结论；本篇已纳入后续Low优先级、配额和NVTX证据。原始trace与实验记录保持不改，不用后续结论伪装成早期已经确认的事实。
