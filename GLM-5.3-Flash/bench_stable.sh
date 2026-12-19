#!/usr/bin/env bash
# 新跑一轮并统计稳态：bash bench_stable.sh 128 256
# 复用已有全量结果：bash bench_stable.sh --reuse /path/to/RESULT_DIR
set -eo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/bench_total.sh"

if [[ $# == 2 && $1 == --reuse ]]; then
    cd "$2"
    source ./env.sh
else
    bench_run "$@"
fi

# outputs/default 中第一轮为预热，第二轮为正式压测。复制后统计，保留原始 total 表。
runs=(outputs/default/*/performances/*/gsm8k.json)
if [[ ${#runs[@]} != 2 || ! -f ${runs[1]} ]]; then
    echo "未找到完整的预热和正式压测结果" >&2
    exit 1
fi
stamp=${runs[1]#outputs/default/}
stamp=${stamp%%/*}
report=$(mktemp -d "$PWD/report_stable_XXXXXX")
cp -a "outputs/default/$stamp" "$report/"
echo "STABLE_DIR=$report"
ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf \
    --mode perf_viz --summarizer stable_stage --work-dir "$report" \
    --reuse "$stamp" --debug --num-warmups 0 2>&1 | tee "$report/stable.log"
bench_summary stable "$report"
