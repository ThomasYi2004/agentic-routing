Use uv to run script and manage dependencies:
```bash
uv run scripts/example_run.py
```

Code execution runs through Docker. To set up Docker for code execution, run:
```bash
docker build -t agent-docker docker/
```

Paper search is a tool (currently not included in any agent) that uses OCR to read research papers. Before running OCR, you need to set up the OCR model by running:
```bash
CUDA_VISIBLE_DEVICES=0,1 nohup vllm serve deepseek-ai/DeepSeek-OCR \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.75 \
  --max-num-seqs 4 \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --logits_processors vllm.model_executor.models.deepseek_ocr:NGramPerReqLogitsProcessor \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0 &
```
(or something similar based on your GPU availability)

Difficulty Estimates for weak/strong model  
<img src="image.png" width="48%">
<img src="image-1.png" width="48%">

Filter Effectiveness for weak/strong model  
<img src="image-3.png" width="48%">
<img src="image-2.png" width="48%">