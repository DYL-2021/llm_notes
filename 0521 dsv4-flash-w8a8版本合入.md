---
tags:
  - sglang
  - dsv4
  - 版本更新适配
---
基础镜像：harbor.sh.mxcr.io/m01149/ljy0521:sglang-0.5.21-maca.ai3.10.0.1-1014

```
docker run -it --net=host --uts=host --ipc=host --device=/dev/dri --device=/dev/mxcd  --device=/dev/infiniband --privileged=true \

                         --group-add video --security-opt seccomp=unconfined --security-opt apparmor=unconfined --shm-size 100gb --ulimit memlock=-1 \

                         --name dyl_0521_1014  \

  -v /mnt/:/mnt/ \

  -v /pde_ai/:/pde_ai/ \

  -v /mxstorage:/mxstorage \

  -v /external:/external \

   -v /sw_home/:/sw_home/ \

   -v /idfs/:/idfs/ \

                        harbor.sh.mxcr.io/m01149/ljy0521:sglang-0.5.21-maca.ai3.10.0.1-1014     \

                         /bin/bash
```

目标 u1-u3 + mtp

w8a8 + mtp model:
/mxstorage/pde_ai/models/model_quant_opt/DeepSeek/DeepSeek-V4-Flash_FlexSMQ-AWQ_W8A8/vllm_quant_model/

w8a8+dpark model : 
/mxstorage/pde_ai/models/llm/DeepSeek/DeepSeek-V4-Flash-DSpark-W8A8-INT8

环境变量：
```
export MACA_VISIBLE_DEVICES=0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15  
export MX_ENABLE_DEQUANT_BF16=true  
export MACA_SMALL_PAGESIZE_ENABLE=1  
export TRITON_ENABLE_MACA_OPT_MOVE_DOT_OPERANDS_OUT_LOOP=1  
export TRITON_ENABLE_MACA_CHAIN_DOT_OPT=1  
export MACA_EXT_DIRECT_DISPATCH=1  
export PYTORCH_ENABLE_PG_HIGH_PRIORITY_STREAM=1  
export SGLANG_DSPARK_SEPARATE_EMBED_AND_LMHEAD=True  
export SGLANG_OPT_USE_ONLINE_COMPRESS=True  
export SGLANG_EXPERIMENTAL_ONLINE_C128_DSPARK=1  
export SGLANG_DSPARK_KERNEL_COMMIT_KV_PROJ=torch  
export SGLANG_ENABLE_SHARED_EXPERTS_MULTI_STREAM=1  
export MACA_DBG_GRAPH_OPTIMIZE_POLICY=0x1  
export MACA_EXT_GRAPH_LAUNCH_MODE=3  
export MACA_EXT_MCCL_QUEUE_NUM=1  
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0  
export MX_SGLANG_GLOO_OPT=1  
export SGLANG_OPT_USE_JIT_EP_ACTIVATION=True  
export MX_ENABLE_FUSE_ACT_FP8_QUANT=True  
export MXSHMEM_DISABLE_CUDA_VMM=1  
export MXSHMEM_SYMMETRIC_SIZE=3g  
export SGLANG_DEEPEP_BF16_DISPATCH=True  
export MX_DSV4_PAGED_MQA_LOGITS_BACKEND=triton  
export GLOO_SOCKET_IFNAME=ens59f0  
export MCCL_SOCKET_IFNAME=ens59f0

export MXSHMEM_HCA_LIST=mlx5_2:1,mlx5_4:1
export MX_ENABLE_FUSE_ACT_FP8_QUANT=False
export SGLANG_DSPARK_SEPARATE_EMBED_AND_LMHEAD=False
export SGLANG_DSV4_TRITON_FLASHMLA_KV=1
export SGLANG_ENABLE_JIT_DEEPGEMM=1
```
基础命令：

   --quantization w8a8_int8
```
DPTP
sglang serve  --trust-remote-code --disable-prefill-cuda-graph --model-path /mxstorage/pde_ai/models/llm/DeepSeek/DeepSeek-V4-Flash-DSpark-W8A8-INT8  --tp 8 --dp-size 8 --enable-dp-attention --enable-dp-lm-head --mem-fraction-static 0.7 --cuda-graph-max-bs-decode 64 --cuda-graph-bs-decode 1 2 4 8 16 32 64 --chunked-prefill-size 8192 --kv-cache-dtype bf16  --port 9899

DETPEP
sglang serve --trust-remote-code --disable-prefill-cuda-graph --model-path /mxstorage/pde_ai/models/llm/DeepSeek/DeepSeek-V4-Flash-DSpark-W8A8-INT8  --tp 8 --dp-size 8 --enable-dp-attention --enable-dp-lm-head --mem-fraction-static 0.7 --cuda-graph-max-bs-decode 64 --cuda-graph-bs-decode 1 2 4 8 16 32 64 --chunked-prefill-size 8192 --kv-cache-dtype bf16  --ep-size 16 --moe-dense-tp-size 1 --moe-a2a-backend deepep --deepep-mode low_latency  --moe-runner-backend deep_gemm --port 9899
```

最终命令
```
sglang serve  --trust-remote-code --disable-prefill-cuda-graph --model-path /mxstorage/pde_ai/models/llm/DeepSeek/DeepSeek-V4-Flash-DSpark-W8A8-INT8  --tp 16 --dp-size 16 --enable-dp-attention --enable-dp-lm-head --mem-fraction-static 0.7 --cuda-graph-max-bs-decode 64 --cuda-graph-bs-decode 1 2 4 8 16 32 64 --chunked-prefill-size 8192 --speculative-algorithm=DSPARK --kv-cache-dtype int8 --enable-hierarchical-cache --hicache-ratio 2 --ep-size 16 --moe-dense-tp-size 1 --moe-a2a-backend deepep --deepep-mode low_latency  --moe-runner-backend deep_gemm --port 9899
```