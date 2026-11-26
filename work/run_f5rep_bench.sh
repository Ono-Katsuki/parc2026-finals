#!/bin/zsh
# f5rep(T1/T2 提出、T2 1位)を提出モデルと**同じ 34 タスク**で測る(2026-09-09)。
#   目的: すべての曲線に欠けている起点を埋める。
#     ・9k の EE 0.217 が改善か悪化かを判定する基準
#     ・RETAIN 型マージに意味があるかの前提
#     ・Track 3 の提出物を差し替えるべきかの判断
#   採取を止めて枠を空け、終わったら再開する。1 エピソードずつで約 1 時間。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }

say "言語検査の終了を待つ"
while pgrep -f "probe_lang_v2[.]py" > /dev/null || pgrep -f "run_lang_probe2[.]sh" > /dev/null; do sleep 30; done
say "採取を一時停止(多様性順なので途中で止めても偏らない)"
pkill -f "harvest_search[.]py"; pkill -f "rh_official[.]py"; sleep 3
say "  停止確認 search=$(ps aux | grep -c '[h]arvest_search.py') rh=$(ps aux | grep -c '[r]h_official.py')"

say "f5rep を展開"
rm -rf work/f5zip; mkdir -p work/f5zip
unzip -q -o ~/Downloads/sub_t12_f5rep27000.zip -d work/f5zip || { say "★ 展開失敗"; exit 1; }
work/venv_oft/bin/python work/f5zip/policy_server.py --port 8015 > work/logs/srv_f5bench.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do
  curl -s -o /dev/null http://127.0.0.1:8015/ && break
  grep -q Traceback work/logs/srv_f5bench.log && { say "★ 起動失敗"; tail -12 work/logs/srv_f5bench.log; exit 1; }
  sleep 5
done
say "  起動(空き $(df -g / | tail -1 | awk '{print $4}')GB)"

CH=work/logs/chunks_f5bench; rm -rf $CH; mkdir -p $CH
files=(${(f)"$(ls work/t3_bench/*.bddl)"}); i=1; k=0
while (( i <= ${#files} )); do
  k=$((k+1)); d=$CH/c$k; mkdir -p $d
  for f in ${files[$i,$((i+4))]}; do ln -sf "$PWD/$f" "$d/"; done
  venv/bin/python work/eval_t3_policy.py --bddl-dir $d --server-url http://127.0.0.1:8015 \
    --limit 0 --episodes 1 --max-steps 300 --out $CH/f5_c$k.json > $CH/f5_c$k.log 2>&1
  say "  chunk $k $(grep -oE '★ 成功 [0-9]+/[0-9]+' $CH/f5_c$k.log | tail -1)"
  i=$((i+5))
done
kill $SRV 2>/dev/null; sleep 5
rm -rf work/f5zip
echo "$(date '+%Y-%m-%d %H:%M') rm work/f5zip (15GB、f5rep の展開物。Downloads の zip から再作成可)" >> ~/deletion_ledger.txt
say "F5REP_BENCH_DONE"
venv/bin/python - <<'PY2'
import json, glob, collections, statistics as st
def cls(r):
    if r.get('done') and r.get('collided'): return "衝突で失格"
    if r.get('done'): return "成功"
    if r.get('ee_to_obj_min',9) > 0.10: return "近づけない"
    if r.get('obj_lift_max',0) <= 0.02: return "触れたが掴めない"
    t,t0=r.get('obj_to_target',-1),r.get('obj_to_target0',-1)
    if t<0 or t0<=0: return "掴んだが不明"
    return "掴んだが運べない" if t>=t0*0.8 else "運んだが置けない"
def per(rs):
    b=collections.defaultdict(list)
    for x in rs: b[x["task"]].append(x)
    return {t:{"ee":min(v["ee_to_obj_min"] for v in vs),"lift":max(v["obj_lift_max"] for v in vs),
               "ok":sum(v["done"] and not v["collided"] for v in vs)} for t,vs in b.items()}
new=[]; old=[]
for f in sorted(glob.glob("work/logs/chunks_f5bench/f5_c*.json")): new+=json.load(open(f))
for f in sorted(glob.glob("work/logs/chunks/bench_c*.json")): old+=json.load(open(f))
for nm,rs in (("f5rep (T1/T2 1位)",new),("t3oft 45k (提出)",old)):
    c=collections.Counter(cls(r) for r in rs)
    print(f"{nm:20} n={len(rs):3} " + " ".join(f"{k}:{v}" for k,v in c.most_common()))
a,b=per(new),per(old); com=[t for t in a if t in b]
print(f"\n同じ {len(com)} タスクでの対応比較")
print(f"  f5rep    EE中央 {st.median([a[t]['ee'] for t in com]):.3f} / 掴み {sum(1 for t in com if a[t]['lift']>0.02)} / 成功 {sum(a[t]['ok'] for t in com)}")
print(f"  45k      EE中央 {st.median([b[t]['ee'] for t in com]):.3f} / 掴み {sum(1 for t in com if b[t]['lift']>0.02)} / 成功 {sum(b[t]['ok'] for t in com)}")
print(f"  f5rep の方が近づけたタスク {sum(1 for t in com if a[t]['ee']<b[t]['ee'])}/{len(com)}")
PY2
say "採取を再開"
nohup venv/bin/python work/harvest_search.py --inits 15 >> work/logs/harvest_pass2.log 2>&1 &
say "F5_CHAIN_DONE"
