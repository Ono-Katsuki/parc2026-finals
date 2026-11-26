#!/bin/bash
# ★ 11/04 A の 2 本目: 手に指示文を見せない(--text-off)。usage: pod_a2.sh <tag> <ポート> <学習の追加引数...>
set -uo pipefail
tag=$1; PORT=$2; shift 2
K=/work/kit; PY=$HOME/venv_pi/bin/python; O=/work/a; FIX=$K/work/evalcfg/r3_instr_fix.json; cd $K
export HF_HOME=/workspace/hf OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PARC_FIN=/work/finrepo MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
[ -f $O/head_$tag.pt ] || $PY oft_gpu/t3lite.py train --out $O --feats feats.pt --head head_$tag.pt --qwen Qwen/Qwen2.5-0.5B --epochs 15 --batch 2048 --lr 1e-3 --goal-px "$@" 2>&1 | grep -E "epoch 15|Error"
$PY oft_gpu/t3lite.py serve --out $O --head head_$tag.pt --port $PORT --instr-fix $FIX --vlm-adapter /work/t3g/ft_q4b > $O/srv_$tag.log 2>&1 &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback $O/srv_$tag.log && break; sleep 5; done
curl -s -o /dev/null http://127.0.0.1:$PORT/health || { echo "★ サーバ $tag"; tail -3 $O/srv_$tag.log; kill $SP; exit 1; }
$PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT --max-steps 300 --limit 0 --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $O/u40_$tag.json > $O/eval_u40_$tag.log 2>&1
$PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT --max-steps 300 --limit 0 --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --out $O/cond3_$tag.json > $O/eval_cond3_$tag.log 2>&1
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
echo "A2_DONE $tag"
