---
task_id: kimi-k31-case24-dynamic-chunking
title: Kimi-K31 case24：动态 chunk 启动采样与拟合
created: 2026-12-03
updated: 2026-12-03
status: stage-closed-with-unresolved-fit
---

# Kimi-K31 case24：动态 chunk 启动采样与拟合

## 当前结论

本阶段按用户要求收尾。采样规则已在本地修改，并在最新 case24 GPU 任务中执行；二次拟合仍因 a<0 被拒绝，动态 chunking 未成功启用，不能给出性能收益结论。本阶段保留代码和失败证据，不继续修改或提交任务。case26 的 graph/DeepGemm dtype 问题属于另一工作范围。

## 目标与验收

case24 比较 prefill 的 dynamic chunking OFF/ON，仅切换 --enable-dynamic-chunking。重点分析之前的“预测器拟合失败”，改善启动采样，再检查原任务。

验收应同时满足：采样完成、出现 Predictor ready 且没有禁用回退、运行时使用动态 chunk、OFF/ON 同条件 benchmark 有完整指标。本阶段只完成采样规则实现与采样执行验证，没有达到后续验收。

## 讨论与实际操作

| 阶段 | 问题与决定 | 实际结果 |
| --- | --- | --- |
| 旧采样分析 | 用户要求解释 feature、采样点及负二次系数，绘制 ABC 图 | 用旧任务真实数据还原：128点采样，排除第一个点后127点拟合，a<0 |
| 采样改进 | 用户明确要求改采样规则、修改代码并重提24 | 改为覆盖实际 chunk 范围、长度对齐、每点预热2次/测量3次取中位数；保留 a>0 检查 |
| 验证与提交 | 用户要求确认本地代码并查看结果 | 本地4项隔离验证通过；最新24真实采样完成，但拟合失败，所有rank禁用预测器 |
| 最新图与收尾 | 用户要求重画ABC图，随后阶段总结归档 | 最新33点、参数、图和必要日志已整理；正式笔记待预览确认 |

## Feature 与计时口径

启动时用合成输入 profiling，拟合 f(L)=aL²+bL+c。预测阶段对已有长度 H 求下一块 x，使 f(H+x)-f(H) 接近目标耗时；目标为 f(base_chunk)-f(0)。结果经过平滑、base_chunk/4 下限、页对齐及其它容量约束。base_chunk=8192 时正常预测路径的下限为2048，不表示旧版2048以下的采样点未参与拟合。

计时从 batch.prepare_for_extend() 前开始，覆盖 batch准备、必要的H2D、ForwardBatch构造与 model_runner.forward，设备同步完成后停止。它是同步墙钟耗时，不是单个kernel时间，也不是HTTP端到端TTFT。PP0各TP rank采样，以全局rank0广播的采样数据供所有rank拟合；图展示 PP0/TP0。

f(H+x)-f(H) 是当前预测器采用的建模关系；合成整段prefill拟合能否准确预测带历史KV的实际chunk，仍需要另行验证。

## 代码修改

仓库：`/external/ai/share/yunlei/repo/sglang`，复核时分支 `mx/master-1.0.0`，HEAD `0d950980f389b9cd5cd715a778f6540dff2abf94`。HEAD不能代替未提交源码标识，实际提交快照以以下SHA256为准。

本阶段涉及：

- `python/sglang/srt/managers/scheduler_components/dynamic_chunk_sizer.py`
- `test/registered/unit/managers/scheduler_components/test_dynamic_chunk_sizer.py`

采样上限取 base_chunk×1.25、模型context和请求映射容量的最小值；按 max(page_size,64) 对齐。下限取受限base的1/4并向上对齐。在区间生成32个候选长度，显式加入base长度、去重后从大到小测试。因此本次得到33点，范围2048–10240，包含8192。

每个长度重新创建合成请求，预热2次，再测量3次取中位数。所有预热后的中位数进入拟合，包括两个端点；异常时在finally中释放已准备请求的KV和状态。保持无约束二次最小二乘以及 a<=0 拒绝条件，没有强行改正系数，也没有放开失败检查。

当次提交的生产文件SHA256：`4549dfa5aa057c73a6aa5070c3412d05627dfce06b9e92e74f4f57eabb126455`。收尾复核本地该文件与提交快照逐字节相同。SGLang代码未在本阶段commit/push；其它已有本地修改不在本阶段交付范围。

## 最新任务与日志对账

| 项目 | 实际记录 |
| --- | --- |
| case | 24，Dynamic chunking OFF/ON |
| 平台任务ID | `ae9f7b6b-f21e-4a90-8506-8e67abcaf2af` |
| 集群 | C600-Cluster-IB，ID 27 |
| 镜像 | `harbor.sh.mxcr.io/ai-release/maca/sglang:0.5.21-maca.ai3.10.0.7-exp-torch2.10-py310-ubuntu24.04-amd64` |
| 配置SHA256 | `43d7e659c1cdde9832e3d84973136f037f8da579f152d55fd259b8dbc3b346c1` |
| 并行与主要条件 | PP8 TP4，2节点/32卡，PCP OFF，base chunk8192，主KV INT8，mem fraction0.81 |
| 实际结果目录 | `/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/outputs/k31/Kimi-K31-W4A8/config_perf_24_prefill_pp8tp4_dynamic_chunking_off_on/20261203_003325.up4fys` |
| 提交记录 | `/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/prefill_perf_tasks_20261130/submissions/24/attempt-sampling-20261202_222617-1aacbbb5` |

run.log中的JOB_ID与本批次回执一致。旧格式的case.json里可能保留上一任务的嵌套submission，不能据此覆盖当前批次的state/回执与run.log身份。平台状态文件保存的是提交时QUEUEING快照；本总结依据实际日志与结果，不把快照当成当前平台状态。

## 新旧数据与拟合结果

| 项目 | 之前手动任务 | 最新24 |
| --- | --- | --- |
| 结果目录名 | 20261201_224714.yGiVIf | 20261203_003325.up4fys |
| task ID | 53b243d6-a69f-43e1-818c-ee889be39fe4 | ae9f7b6b-f21e-4a90-8506-8e67abcaf2af |
| 采样/拟合点数 | 128/127，排除首点 | 33/33，全部保留 |
| 实际拟合长度范围 | 80–10160 | 2048–10240 |
| 二次系数 a，ms/token² | -4.4672134541e-7 | -8.0012686521e-8 |
| 二次拟合RMSE，ms | 8.876748 | 4.046003 |
| 线性拟合RMSE，ms | 9.518740 | 4.067499 |
| 预测器 | 拟合拒绝 | 拟合拒绝 |

最新拟合为：

```text
f(L) = -8.0012686521e-8 × L² + 0.0822783873 × L + 83.62722793  [ms]
g(L) =  0.0813004780 × L + 86.14413874                       [ms]
```

8192点实测中位数为743.925620 ms。10240点第一次预热为221242.328 ms，没有进入拟合；该点正式三次测量的中位数为917.293149 ms。改进后仍出现负a，不能把首轮冷启动认定为唯一原因。新旧实验的采样范围和统计方法不同，RMSE变化不等于服务性能提升。

## ABC图怎么读

![最新24号ABC图](/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/prefill_perf_tasks_20261130/case24_stage_archive_20261203/artifacts/plots/latest/k31_case24_latest_ABC.png)

- A：33个灰点为实际测量中位数，红线为二次拟合f，蓝虚线为对同一33点独立做最小二乘得到的参考直线g。
- B：同一批实测点减去g，红线为f-g，用于观察微弱曲率。减去直线只用于展示，没有改变生产拟合算法。
- C：f′(L)=2aL+b，是拟合函数的导数，不是另一组实测采样。斜率从0.081951降至0.080640 ms/token，始终为正，纵轴已放大。负a表示向下弯曲，不表示负耗时。

在这33点上，二次与线性拟合RMSE仅差约0.0215 ms；观察到的曲率很弱，不能证明真实带历史KV的chunk成本必须按该负曲率变化，也不能直接外推至128K。

## 验证及未通过项

1. CPU隔离验证4项通过，涵盖采样范围/对齐/容量约束、预热与中位数、保留预热后端点及forward失败释放。GPU与重依赖导入边界有替代，不是完整pytest或GPU正确性测试。
2. 真实GPU日志确认33个采样完成。node0与node1各16条拟合拒绝，共32 rank禁用预测器；这是共享采样数据导致的一致结果，不是32次独立拟合实验。
3. 最新OFF/ON各7个benchmark点，共14点，结果CSV性能指标均为空、对应结果文本为空；原任务exit_code=1，无法比较TTFT/吞吐。
4. 两臂日志均出现 `http.client.BadStatusLine: SSH-2.0-OpenSSH_9.6p1 Ubuntu-3ubuntu13.20`，说明HTTP路径收到了SSH banner。具体误连的地址/端口或转发原因尚未证实；该故障与a<0分别记录。

## 后续继续的入口

本阶段不执行以下动作，后续按新授权继续：先确认HTTP客户端真正连接的地址/端口及服务路由；再以实际带历史KV的chunk成本检查模型适配，讨论线性回退或约束拟合等方案并验证。不能仅删除a>0检查就认定修复。若重新做OFF/ON实验，先证明ON真正启用，再比较同条件正式指标。

原任务配置入口：

```bash
bash /sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/code/tools/luwu_distributed_kimik31_config.sh /sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/config_perf_24_prefill_pp8tp4_dynamic_chunking_off_on.json
```

上面仅供后续定位调用链，不在归档时执行。

## 证据与阶段产物

- 阶段工作区：`/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/prefill_perf_tasks_20261130/case24_stage_archive_20261203`。
- 独立详细汇报：`/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/prefill_perf_tasks_20261130/case24_stage_archive_20261203/work-report.md`。
- 精选产物包：`/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/prefill_perf_tasks_20261130/case24_stage_archive_20261203/delivery/k31_case24_stage_20261203.tar.gz`，附SHA256清单；包括最终补丁/源码、隔离验证、真实采样与必要失败日志、原始结果CSV、新旧图及配置。
- 最新PP0/TP0采样原日志：`/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/outputs/k31/Kimi-K31-W4A8/config_perf_24_prefill_pp8tp4_dynamic_chunking_off_on/20261203_003325.up4fys/modelzoo/20261203_003808/Kimi-K3.1-Pro_RTN-W48A8/logs/Kimi_K31_W4A8_perf_24_dynamic_chunking_on_server1_node0_10.0.82.24.log`，第2861行为33点汇总；证据摘录保留原行号。
- 图表脚本：`/sw_home/m01084/dsv4_flash/ModelZoo.LLM.Inference/sgl/models/Kimi/Kimi-K31-W4A8/prefill_perf_tasks_20261130/case24_stage_archive_20261203/artifacts/plots/latest/plot_samples.py`；依赖Python、NumPy和Matplotlib，可访问原结果目录时只读重画，不启动模型。
- 之前已追加24/25结果的工作簿仍在 `.../prefill_perf_tasks_20261130/result_summary_latest_20261201/prefill_results.xlsx`；本次收尾未改写工作簿。

笔记正文引用Linux阶段产物路径；附件不随本篇单文件Git提交上传，Windows副本需要访问该归档才能打开附件。

可复用候选为“启动采样中位数与拟合诊断ABC图”：已有真实日志处理验证，但尚未参数化为通用脚本或更新技能库。后续如需沉淀可单独触发，不影响本阶段收尾。
