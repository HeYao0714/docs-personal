sgl-eval run gsm8k \
  --base-url http://127.0.0.1:30080/v1 \
  --num-examples 1319 \
  --from-dataset  /mnt/share/w00948925/gsm8k.jsonl \
  --num-threads 32 \
  --max-tokens 4096 \
  --temperature 0


sgl-eval run gpqa \
  --base-url http://127.0.0.1:30000/v1 \
  --from-dataset /mnt/share/w00948925/KimiK3.2/pcp/gpqa_diamond_sgl_eval.jsonl \
  --num-examples 198 \
  --num-threads 16 \
  --max-tokens 32768 \
  --temperature 0 \
  --n-repeats 1 \
  --out-dir /mnt/share/w00948925/KimiK3.2/pcp/gpqa_results
