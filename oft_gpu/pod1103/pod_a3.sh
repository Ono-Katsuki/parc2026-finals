#!/bin/bash
# ★ 11/04 A の 3 本目: 手本を増やす(T3 7,832 + T2 5,713)。手は Qwen の位置で動くので課題を問わず手本に使える(PAI「手の上限は手本」)。手続きの手そのものの提出は規約(タスク固有の FSM・主指令は学習済みモデル)に触れかねないので取り下げ。
#   位置の書き込みは T2 の判定の後(GPU)。比べる相手: apx u40 1/80・cond3 8/40、apx_nt。
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; O=/work/a3; M=/work/t3mix/mix2; mkdir -p $O $M
say() { echo "$(date -u '+%m/%d %H:%M:%S') A3: $*"; }
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PARC_FIN=/work/finrepo MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
FIX=$K/work/evalcfg/r3_instr_fix.json; G=t3grid,t3r2,t3lang,t2all; cd $K
for g in t3grid t3r2 t3lang; do ln -sfn /work/t3mix/mix/$g $M/$g; done
ln -sfn $P/r3gen/dgte_t2sm2 $M/t2all
$PY -c "import json; g = json.load(open('/work/t3mix/mix/GROUPS.json')); g['t2all'] = 3; json.dump(g, open('$M/GROUPS.json', 'w')); print(g)"
[ -s $O/feats.pt ] || { say "特徴"; $PY oft_gpu/t3lite.py feats --out $O --feats feats.pt --mix $M --groups $G --stride 3 --workers 6 --img-size 126 --instr-fix $FIX 2>&1 | grep -E "手本|FEATS_DONE|Error"; }
say "T2 の判定を待つ"
until grep -q "Pod T2 memG" $P/pod_compare.txt 2>/dev/null; do sleep 60; done
[ -s $O/feats.pt.goalpx.npy ] || { say "位置を書き込む"; $PY oft_gpu/pod1103/vlm_label.py --mix $M --groups $G --out $O --adapter /work/t3g/ft_q4b --batch 16 2>&1 | grep -E "LABEL_DONE|Error" ; }
[ -s $O/feats.pt.goalpx.npy ] || { say "★ 位置が無い"; exit 1; }
for spec in "a3:8712:" "a3_nt:8713:--text-off"; do
  IFS=: read -r tag port ex <<< "$spec"
  [ -f $O/head_$tag.pt ] || $PY oft_gpu/t3lite.py train --out $O --feats feats.pt --head head_$tag.pt --qwen Qwen/Qwen2.5-0.5B --epochs 15 --batch 2048 --lr 1e-3 --goal-px $ex 2>&1 | grep -E "epoch 15|Error"
  $PY oft_gpu/t3lite.py serve --out $O --head head_$tag.pt --port $port --instr-fix $FIX --vlm-adapter /work/t3g/ft_q4b > $O/srv_$tag.log 2>&1 &
  SP=$!
  for _ in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$port/health && break; grep -q Traceback $O/srv_$tag.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$port/health || { say "★ サーバ $tag"; tail -3 $O/srv_$tag.log; kill $SP; continue; }
  $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$port --max-steps 300 --limit 0 --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $O/u40_$tag.json > $O/eval_u40_$tag.log 2>&1
  $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$port --max-steps 300 --limit 0 --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --out $O/cond3_$tag.json > $O/eval_cond3_$tag.log 2>&1
  kill $SP; wait $SP 2>/dev/null
  $PY - $tag $O <<'PYS'
import json, sys
tag, O = sys.argv[1:3]
nd = {l.strip() for l in open("/work/kit/work/evalcfg/t3_u40_nodemo.txt") if l.strip()}
def line(nm, r):
    ee = sorted(x.get("ee_to_obj_min", 9) for x in r)
    print(f"RESULT {tag} {nm}: 成功 {sum(1 for x in r if x.get('done') and not x.get('collided'))}/{len(r)}・3cm 持ち上げ {sum(1 for x in r if (x.get('obj_lift_max') or 0) >= 0.03)}・最接近 中央 {ee[len(ee)//2]*100:.1f}cm・5cm 以内 {sum(e < .05 for e in ee)}・衝突 {sum(1 for x in r if x.get('collided'))}")
u = json.load(open(f"{O}/u40_{tag}.json")); line("u40", u); line("u40手本0", [x for x in u if any(k in x["task"] for k in nd)]); line("cond3", json.load(open(f"{O}/cond3_{tag}.json")))
PYS
done
say "A3_DONE"
