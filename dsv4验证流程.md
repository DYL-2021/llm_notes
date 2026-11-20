---
tags:
  - agent
  - dsv4
time: 2026-09-21T13:39:00
---
## 1. 连接机器

远程连接目标业务机器（服务部署节点：**10.0.81.61**），确保服务器网络、权限正常，可正常执行 docker 及 python 相关命令。

## 2. 前置环境准备，安装包等操作

确认服务器硬件设备、挂载目录、docker 环境正常，清理环境冲突，准备部署所需代码与模型资源。

**2.1 代码路径确认**

本次部署使用代码路径：`/external/ai/share/yunlei/repo/sglang/`
替换代码的方式可在容器内执行：/external/ai/share/yunlei/scripts/sgl.sh

**2.2 环境预处理**

若服务器存在同名容器（`dyl_kvcache`），需先删除旧容器，避免创建冲突，再执行新容器创建操作。

## 3. 执行命令

依次执行容器创建命令、服务启动命令，完成环境初始化与服务部署。

**3.1 创建业务容器（10.0.81.61 节点）**

清理重复容器后，执行如下 docker 命令创建并进入容器：

```bash
docker run -it --net=host --uts=host --ipc=host --device=/dev/dri --device=/dev/mxcd \
--device=/dev/infiniband --privileged=true \
--group-add video --security-opt seccomp=unconfined --security-opt apparmor=unconfined --shm-size 100gb --ulimit memlock=-1 \
--name dyl_kvcache \
-v /mnt/:/mnt/ \
-v /pde_ai/:/pde_ai/ \
-v /mxstorage:/mxstorage \
-v /external:/external \
-v /sw_home/:/sw_home/ \
-v /idfs/:/idfs/ \
harbor.sh.mxcr.io/ai-release/maca/sglang:0.5.14-maca.ai3.8.2.119-torch2.10-py310-ubuntu22.04-amd64 \
/bin/bash
```

**3.2 启动 SGLang 服务**

进入容器后，执行以下命令启动推理服务：

```bash
python3 -m sglang.launch_server \
--trust-remote-code \
--disable-piecewise-cuda-graph \
--model-path /mxstorage/pde_ai/models/model_quant_opt/DeepSeek/DeepSeek-V4-Flash_FlexSMQ-AWQ_W8A8/vllm_quant_model/ \
--disable-radix-cache \
--tp 8 \
--mem-fraction-static 0.82 \
--kv-cache-dtype int8 \
--cuda-graph-max-bs 64 \
--chunked-prefill-size 8192 \
--quantization w8a8_int8 \
--speculative-algorithm EAGLE  --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 

## 4. 结果处理

服务启动完成且无报错后，进行功能可用性验证：向部署的模型服务发送问答请求，检查服务是否可以正常接收请求、输出合规回答，以此确认服务部署成功、运行正常。

## 5. 工作目录
如果有生成内容，可以在`/external/ai/share/yunlei/新建一个路径