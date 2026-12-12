python -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill http://61.47.19.68:10000 \
    --decode  http://61.47.19.69:10001 \
    --host 61.47.19.68  \
    --port 9903 \
    --health-check-interval-secs 3600 \
    --mini-lb \
