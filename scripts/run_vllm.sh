# VLLM_ATTENTION_BACKEND=FLASH_ATTN 
# Tensor parallel size must match the number of GPUs visible via CUDA_VISIBLE_DEVICES (one ID = one GPU).

# Model non-thinking: Qwen/Qwen3-VL-2B-Instruct

# Model thinking: Qwen/Qwen3-4B-Thinking-2507

# Model evaluation: openai/gpt-oss-20b

CUDA_VISIBLE_DEVICES=3,4 vllm serve openai/gpt-oss-20b \
	--tensor-parallel-size 2 \
	--max-model-len 50000 \
	--api-key f6f7fec07f372b7bd5eb196bbca0f3f4 \
	--gpu-memory-utilization 0.65 \
	--trust-remote-code \
	--mm-processor-cache-type shm \
	--limit-mm-per-prompt '{"image":5}' \
	--allowed-local-media-path / \
	--port 1037 \
    --no-enable-prefix-caching \
	--enable-chunked-prefill \
	--reasoning-parser openai_gptoss \
	--async-scheduling \
	--quantization mxfp4 # mxfp4, mxfp8, mxfp16, mxfp32 \
	# --mm-processor-kwargs '{"min_pixels":3136,"max_pixels":10035200}' \
	# --enable-auto-tool-choice \
	# --async-scheduling \
	# --tool-call-parser openai \
	# --reasoning-parser openai_gptoss \
	# --reasoning-parser qwen3 \