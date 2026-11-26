#!/bin/zsh
# 採取完了 → f5rep(T1/T2 提出モデル)を逆転タスクで測る → 削除 → π 学習(2026-09-09)。
#   狙い: T2 1位のモデルの「基礎能力」が逆転タスクに及んでいるかを知る。
#   ★ 対応比較にするため、bench2 でなく **提出モデルを測ったのと同じ work/t3_bench 34 タスク**を使う。
#   ★ Mac RAM 24GB: policy_server(15GB) と π 学習(21GB) は同居不可。順番に回す。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }

say "採取の終了を待つ"
while pgrep -f "harvest_search[.]py" > /dev/null || pgrep -f "rh_official[.]py" > /dev/null \
   || pgrep -f "make_pool_init[.]py" > /dev/null || pgrep -f "run_harvest_full[.]sh" > /dev/null; do sleep 120; done
say "採取 完了 ($(ls work/pool_t3_broad/*.npz 2>/dev/null | wc -l | tr -d ' ') タスク)"

say "1) f5rep を展開 (15GB)"
rm -rf work/eval_t12zip; mkdir -p work/eval_t12zip
unzip -q -o ~/Downloads/sub_t12_f5rep27000.zip -d work/eval_t12zip || { say "★ 展開失敗"; exit 1; }
say "   空き $(df -g / | tail -1 | awk '{print $4}')GB"

say "2) サーバ起動"
work/venv_oft/bin/python work/eval_t12zip/policy_server.py --port 8012 > work/logs/srv_f5rep.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do
  curl -s -o /dev/null http://127.0.0.1:8012/ && break
  grep -q Traceback work/logs/srv_f5rep.log && { say "★ サーバ起動失敗"; tail -12 work/logs/srv_f5rep.log; exit 1; }
  sleep 5
done
say "   起動"

say "3) 同じ 34 タスクで測る(5 タスクずつ。1 プロセスだと 21 本目で落ちる)"
CH=work/logs/chunks_f5rep; rm -rf $CH; mkdir -p $CH
files=(${(f)"$(ls work/t3_bench/*.bddl)"}); n=${#files}; i=1; k=0
while (( i <= n )); do
  k=$((k+1)); d=$CH/c$k; mkdir -p $d
  for f in ${files[$i,$((i+4))]}; do ln -sf "$PWD/$f" "$d/"; done
  venv/bin/python work/eval_t3_policy.py --bddl-dir $d --server-url http://127.0.0.1:8012 \
    --limit 0 --episodes 2 --max-steps 300 --out $CH/f5rep_c$k.json > $CH/f5rep_c$k.log 2>&1
  say "  chunk $k $(grep -oE '★ 成功 [0-9]+/[0-9]+' $CH/f5rep_c$k.log | tail -1)"
  i=$((i+5))
done
kill $SRV 2>/dev/null; sleep 5
say "F5REP_BENCH_DONE"
venv/bin/python - <<'PY'
import json, glob, collections, statistics as st
def cls(r):
    if r.get('done') and r.get('collided'): return "衝突で失格"
    if r.get('done'): return "成功"
    if r.get('ee_to_obj_min',9) > 0.10: return "近づけない"
    if r.get('obj_lift_max',0) <= 0.02: return "触れたが掴めない"
    t,t0 = r.get('obj_to_target',-1), r.get('obj_to_target0',-1)
    if t<0 or t0<=0: return "掴んだが不明"
    return "掴んだが運べない" if t >= t0*0.8 else "運んだが置けない"
new=[]; old=[]
for f in sorted(glob.glob("work/logs/chunks_f5rep/f5rep_c*.json")): new+=json.load(open(f))
for f in sorted(glob.glob("work/logs/chunks/bench_c*.json")): old+=json.load(open(f))
for nm,rs in (("f5rep(T1/T2)",new),("t3oft 45k(提出)",old)):
    c=collections.Counter(cls(r) for r in rs)
    print(f"{nm:18} n={len(rs):3} " + " ".join(f"{k}:{v}" for k,v in c.most_common()))
    print(f"{'':18} EE最短中央 {st.median([r['ee_to_obj_min'] for r in rs]):.3f}  掴み {sum(r['obj_lift_max']>0.02 for r in rs)}")
# 対応比較(同じタスク)
bn={}; bo={}
for r in new: bn.setdefault(r['task'],[]).append(r['ee_to_obj_min'])
for r in old: bo.setdefault(r['task'],[]).append(r['ee_to_obj_min'])
com=[t for t in bn if t in bo]
win=sum(1 for t in com if min(bn[t])<min(bo[t]))
print(f"\n同じタスク {len(com)} 本で f5rep の方が近づけた: {win}")
PY
say "4) f5rep を削除して π 学習へ"
rm -rf work/eval_t12zip
echo "$(date '+%Y-%m-%d %H:%M') rm work/eval_t12zip (15GB、sub_t12_f5rep27000.zip の展開物。Downloads の zip から再作成可)" >> ~/deletion_ledger.txt
say "   空き $(df -g / | tail -1 | awk '{print $4}')GB"
zsh work/run_pi_broad.sh > work/logs/pi_broad_chain.log 2>&1
