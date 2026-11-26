#!/bin/zsh
# 採取 → π 学習(本命) → 診断2本(2026-09-09)。
#   ★ ご指示どおり π を先に回す。診断はどちらも今日の行動を変えないので後ろに置く。
#   診断1: OFT 45k を**旧 holdout の成立 31 タスク**で測る → 既存の 27k のタスク別データと対応比較
#          (27k 0.202 は旧 holdout、45k 0.259 は新ベンチで、物差しが違って比較できていなかった)
#   診断2: f5rep(T1/T2 提出、T2 1位)を同じ 31 タスクで測る → 基礎能力が逆転タスクに及ぶか
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date "+%m/%d %H:%M") $*" }

say "=== π 学習(採取の完了待ちを含む) ==="
zsh work/run_pi_broad.sh > work/logs/pi_broad_chain.log 2>&1
say "PI_DONE rc=$?"
grep -E "★ 成功|bench2|旧 holdout" work/logs/pi_broad_chain.log | tail -6

# 成立検査を通った 31 タスクだけを物差しにする
rm -rf work/t3_holdout31; mkdir -p work/t3_holdout31
venv/bin/python - <<'PY2'
import json, shutil
from pathlib import Path
v=json.loads(Path("work/t3_holdout50/VALIDATE.json").read_text())
ok=[r["task"] for r in v if r.get("ok")]
for t in ok: shutil.copy(f"work/t3_holdout50/{t}.bddl", f"work/t3_holdout31/{t}.bddl")
json.dump({t:{"mechanism":"old_holdout"} for t in ok}, open("work/t3_holdout31/BENCH.json","w"), indent=1)
print(f"  物差し {len(ok)} タスク")
PY2

diag() {  # diag <名前> <zipパス>
  local nm=$1 zp=$2
  say "--- 診断 $nm を展開"
  rm -rf work/diagzip; mkdir -p work/diagzip
  unzip -q -o "$zp" -d work/diagzip || { say "★ 展開失敗 $nm"; return 1; }
  work/venv_oft/bin/python work/diagzip/policy_server.py --port 8013 > work/logs/srv_$nm.log 2>&1 &
  local SRV=$!
  for i in $(seq 1 120); do
    curl -s -o /dev/null http://127.0.0.1:8013/ && break
    grep -q Traceback work/logs/srv_$nm.log && { say "★ 起動失敗 $nm"; return 1; }
    sleep 5
  done
  local CH=work/logs/chunks_$nm; rm -rf $CH; mkdir -p $CH
  local files i k d
  files=(${(f)"$(ls work/t3_holdout31/*.bddl)"}); i=1; k=0
  while (( i <= ${#files} )); do
    k=$((k+1)); d=$CH/c$k; mkdir -p $d
    for f in ${files[$i,$((i+4))]}; do ln -sf "$PWD/$f" "$d/"; done
    venv/bin/python work/eval_t3_policy.py --bddl-dir $d --server-url http://127.0.0.1:8013 \
      --limit 0 --episodes 2 --max-steps 300 --out $CH/${nm}_c$k.json > $CH/${nm}_c$k.log 2>&1
    say "   $nm chunk $k $(grep -oE "★ 成功 [0-9]+/[0-9]+" $CH/${nm}_c$k.log | tail -1)"
    i=$((i+5))
  done
  kill $SRV 2>/dev/null; sleep 5
  rm -rf work/diagzip
  echo "$(date "+%Y-%m-%d %H:%M") rm work/diagzip ($nm の展開物、Downloads の zip から再作成可)" >> ~/deletion_ledger.txt
  say "DIAG_${nm}_DONE"
}
diag t3oft45k ~/Downloads/sub_t3_45000.zip
diag f5rep    ~/Downloads/sub_t12_f5rep27000.zip

say "=== 3 者の対応比較(同じ 31 タスク) ==="
venv/bin/python - <<'PY3'
import json, glob, collections, statistics as st
def per(rs):
    b=collections.defaultdict(list)
    for x in rs: b[x["task"]].append(x)
    return {t:{"ee":min(v["ee_to_obj_min"] for v in vs),
               "lift":max(v["obj_lift_max"] for v in vs),
               "ok":sum(v["done"] and not v["collided"] for v in vs)} for t,vs in b.items()}
d={}
d["OFT 27k"]=per(json.load(open("records/2026-09-08/t3_t3oft27000_holdout.json")))
for nm,g in (("OFT 45k","work/logs/chunks_t3oft45k/*.json"),("f5rep","work/logs/chunks_f5rep/*.json")):
    rs=[]
    for f in sorted(glob.glob(g)): rs+=json.load(open(f))
    if rs: d[nm]=per(rs)
com=set.intersection(*[set(v) for v in d.values()])
print(f"共通タスク {len(com)}")
print(f"{'モデル':10} {'成功':>4} {'掴み':>4} {'近づけない%':>10} {'EE中央':>8}")
for k,v in d.items():
    c=[v[t] for t in com]
    print(f"{k:10} {sum(x['ok'] for x in c):4} {sum(1 for x in c if x['lift']>0.02):4} "
          f"{100*sum(1 for x in c if x['ee']>0.10)/len(c):9.0f}% {st.median([x['ee'] for x in c]):8.3f}")
if "OFT 45k" in d:
    a,b=d["OFT 27k"],d["OFT 45k"]
    w=sum(1 for t in com if b[t]["ee"]<a[t]["ee"])
    print(f"\n45k の方が近づけたタスク {w}/{len(com)}  (過学習で接近が壊れるなら 45k が負けるはず)")
PY3
say "ALL_DONE"
