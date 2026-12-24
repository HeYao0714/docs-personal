//性能
python3 -m sglang.benchmark.serving --backend sglang \
    --host 192.168.25.216 --port 30000 \
    --model /home/weights/GLM-5.2-w4a8 \
    --dataset-name random --random-input-len 65536 --random-output-len 1 \
    --random-range-ratio 1 --max-concurrency 1 --num-prompts 1 --seed 1
//精度
evalscope eval \
  --model glm-5 \
  --api-url http://192.168.25.209:30000/v1 \
  --api-key EMPTY \
  --datasets gsm8k \
  --eval-batch-size 16 \
  --timeout 14400 \
  --stream \
  --generation-config '{"temperature": 0.0, "top_p": 0.95, "max_tokens": 32768}' \
  --work-dir /home/jxx/npu_layer_split/gsm8k_dsv4
