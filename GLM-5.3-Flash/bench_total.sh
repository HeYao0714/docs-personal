#!/usr/bin/env bash
# 在 AISBench 工作目录执行。128 或 128k 表示 131072 token，也可直接传 131072。
# bash bench_total.sh 128 256
set -eo pipefail

bench_run() {
    if [[ $# != 2 || ! $2 =~ ^[1-9][0-9]*$ ]]; then
        echo "用法 bash $0 <输入长度，如 128k 或 131072> <并发数>" >&2
        return 2
    fi
    case "$1" in
        16|64|128) length=$(($1 * 1024)) ;;
        *[kK]) k=${1%?}; [[ $k =~ ^[1-9][0-9]*$ ]] || return 2; length=$((k * 1024)) ;;
        *) [[ $1 =~ ^[1-9][0-9]*$ ]] || return 2; length=$1 ;;
    esac
    if (( length < 32 || length > 131072 )); then
        echo "输入长度须在 32 到 131072 token 之间" >&2
        return 2
    fi
    cc=$2
    count=$((8 * cc))
    cd "${BENCH_ROOT:-$PWD}"
    [[ -f aisbench_test.py && -f 128c64.jsonl ]] || {
        echo "请进入 AISBench 工作目录或设置 BENCH_ROOT" >&2; return 1; }
    exec 9>console.lock
    flock -n 9 || { echo "已有压测在运行" >&2; return 1; }
    result=$(mktemp -d "$PWD/dec8_x8_t${length}_c${cc}_XXXXXX")
    echo "RESULT_DIR=$result"
    echo "input=$length output=1024 concurrency=$cc requests=$count rate=0 prefix=1"

    # 仅修改本轮副本。保留原始 128K 样本和实测对话模板的 12 token 开销。
    python3 - "$result" "$length" "$count" <<'PY'
from pathlib import Path
import json, shutil, sys, urllib.request
from config import HOST_IP, HOST_PORT, MODEL_PATH, WORK_PATH

d=Path(sys.argv[1])
length,count=map(int,sys.argv[2:])
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def get(url):
    with client.open(url,timeout=10) as r:
        return json.load(r)
workers=get(f'http://{HOST_IP}:{HOST_PORT}/workers')
assert len(workers)==2 and all(w['runtime']['healthy'] and not w['runtime']['active_requests'] for w in workers), "请确认 P、D 服务健康且空闲"
urls={w['mode']:w['url'].rstrip('/') for w in workers}
info=get(urls['decode']+'/server_info')
assert info['attn_dp_size']==8 and info['tp_size']==8 and not info.get('enable_hierarchical_cache'), "请核对 DP8 和缓存配置"
metrics=urls['prefill']+'/metrics'
(d/'metrics.url').write_text(metrics)
for f in [*Path('.').glob('*.py'),Path('GSM8K.jsonl'),Path('picked_ids.txt'),Path('env.sh')]:
    shutil.copy2(f,d)
shutil.copytree('ais_bench',d/'ais_bench',symlinks=True)
(d/'config.py').write_text(Path('config.py').read_text().replace(WORK_PATH,str(d)))
with open('128c64.jsonl') as src:
    line=src.readline().rstrip('\r\n')+'\n'
if length!=131072:
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL_PATH,local_files_only=True)
    def enc(s): return tok.encode(s,add_special_tokens=False)
    r=json.loads(line)
    ids=enc(r['question'])
    assert len(ids)==131072-12
    q=tok.decode(ids[:length-20],clean_up_tokenization_spaces=False)
    q+=' a'*(length-12-len(enc(q)))
    assert len(enc(q))==length-12
    r['question']=q
    line=json.dumps(r,ensure_ascii=False)+'\n'
(d/'customp.jsonl').write_text(line)
with (d/'custom.jsonl').open('w') as dst:
    for _ in range(count): dst.write(line)
with (d/'generate_dataset.py').open('a') as g:
    g.write("\ndef create_multi_prefix_dataset(*args, **kwargs):\n    import os\n    return os.path.abspath('customp.jsonl'), os.path.abspath('custom.jsonl')\n")
p=d/'aisbench_test.py'
s=p.read_text()
key='            save_result(0, npu_num, repeat_rate)'
assert s.count(key)==1, '请核对 AISBench 工具版本'
p.write_text(s.replace(key,key+"""
            import urllib.request
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(open('metrics.url').read(),timeout=10) as resp:
                open('before.metrics','wb').write(resp.read())
"""))
PY
    cd "$result"
    source ./env.sh
    python3 -u aisbench_test.py \
        --input_len "$length" --output_len 1024 --data_num "$count" \
        --concurrency "$cc" --request_rate 0 --test_type stream \
        --dataset_type prefix_cache --prefix_num 1 --prefix_test --repeat_rate 1 \
        --npu_num 8 --seed 204 2>&1 | tee console.log
    curl --noproxy '*' -fsS --max-time 10 "$(cat metrics.url)" -o after.metrics
    bench_summary total "$length" "$count"
}

bench_summary() {
    python3 - "$@" <<'PY'
from pathlib import Path
import csv, json, re, sys
mode=sys.argv[1]
if mode=='total':
    warm,p=sorted(Path('outputs/default').glob('*/performances/*/gsm8k.json'))
    length,count=map(int,sys.argv[2:])
    m=json.loads(p.read_text())
    assert json.loads(warm.read_text())['Success Requests']['total']==1
    assert m['Success Requests']['total']==count and m['Total Input Tokens']['total']==count*length and m['Total Generated Tokens']['total']==count*1024, '成功数或 token 数不匹配'
    def hits(tag):
        return sum(int(float(l.split()[-1])) for l in Path(tag+'.metrics').read_text().splitlines()
                   if l.startswith('sglang:prefill_effective_tokens_total{') and 'tp_rank="0"' in l and re.search('mode="[^"]+_hit"',l))
    print(f"Cache hit (total): {(hits('after')-hits('before'))*100/(length*count):.5f}%")
else:
    p,=Path(sys.argv[2]).glob('*/performances/*/gsm8k.json')
t=next(r for r in csv.reader(p.with_suffix('.csv').open()) if r[0]=='TPOT' and r[1]==mode)
v=float(str(json.loads(p.read_text())['Output Token Throughput'][mode]).split()[0])
print(f"{mode} | N={t[-1]} | output={v:.2f} token/s | per NPU={v/8:.2f} token/s | mean TPOT={t[2]}")
PY
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    bench_run "$@"
fi
