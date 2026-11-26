#!/bin/bash
# usage: pod_qtool.sh <tag> <ver> <adapter> <port> : Qwen + 道具の手を u40・cond3 で
tag=$1; ver=$2; ad=$3; port=$4; K=/work/kit; PY=$HOME/venv_pi/bin/python; O=/work/qt; mkdir -p $O; cd $K
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PARC_FIN=/work/finrepo MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
$PY oft_gpu/pod1103/qwen_tool.py --adapter $ad --ver $ver --port $port > $O/srv_$tag.log 2>&1 &
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$port/health && break; grep -q Traceback $O/srv_$tag.log && break; sleep 5; done
curl -s -o /dev/null http://127.0.0.1:$port/health || { echo "★ サーバ $tag"; tail -3 $O/srv_$tag.log; kill $SP; exit 1; }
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
echo "QTOOL_DONE $tag"
