#!/bin/bash
# ★ 11/04 A: Qwen(4B + LoRA)が当てた掴む・置く位置で動く手(t3lite の頭)。特徴 → 位置を書き込む → 頭の学習 → T2 の判定の後に u40・cond3。比べる相手: 頭だけ u40 2/80・cond3 6/40、本当の位置 1/80(最接近 9.6cm)・3/40。
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; O=/work/a; mkdir -p $O
say() { echo "$(date -u '+%m/%d %H:%M:%S') A: $*"; }
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus PARC_FIN=/work/finrepo MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
FIX=$K/work/evalcfg/r3_instr_fix.json; cd $K
[ -s $O/feats.pt ] || { say "特徴"; $PY oft_gpu/t3lite.py feats --out $O --feats feats.pt --mix /work/t3mix/mix --groups t3grid,t3r2,t3lang --stride 3 --workers 6 --img-size 126 --instr-fix $FIX 2>&1 | grep -E "手本|FEATS_DONE|Error" ; }
[ -s $O/feats.pt.goalpx.npy ] || { say "位置を書き込む"; $PY oft_gpu/pod1103/vlm_label.py --mix /work/t3mix/mix --out $O --adapter /work/t3g/ft_q4b --batch 16 2>&1 | grep -E " 秒/枚|LABEL_DONE|Error" | tail -40; }
[ -s $O/feats.pt.goalpx.npy ] || { say "★ 位置が無い"; exit 1; }
for tag_args in "apx:" "apx_n:--feat-noise 0.1"; do
  tag=${tag_args%%:*}; ex=${tag_args#*:}
  [ -f $O/head_$tag.pt ] || $PY oft_gpu/t3lite.py train --out $O --feats feats.pt --head head_$tag.pt --qwen Qwen/Qwen2.5-0.5B --epochs 15 --batch 2048 --lr 1e-3 --goal-px $ex 2>&1 | grep -E "画面上|epoch 15|TRAIN_DONE|Error"
done
say "学習おわり → T2 の判定を待つ"
until grep -q T2TRAIN_DONE $P/t2train.log || grep -q "★" $P/t2train.log; do sleep 60; done
for tag in apx apx_n; do
  $PY oft_gpu/t3lite.py serve --out $O --head head_$tag.pt --port 8710 --instr-fix $FIX --vlm-adapter /work/t3g/ft_q4b > $O/srv_$tag.log 2>&1 &
  SP=$!
  for _ in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8710/health && break; grep -q Traceback $O/srv_$tag.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:8710/health || { say "★ サーバ $tag"; tail -3 $O/srv_$tag.log; kill $SP; continue; }
  $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8710 --max-steps 300 --limit 0 --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $O/u40_$tag.json > $O/eval_u40_$tag.log 2>&1
  $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8710 --max-steps 300 --limit 0 --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --out $O/cond3_$tag.json > $O/eval_cond3_$tag.log 2>&1
  kill $SP; wait $SP 2>/dev/null
  $PY - $tag $O <<'PYS'
import json, sys
tag, O = sys.argv[1:3]
for nm in ("u40", "cond3"):
    r = json.load(open(f"{O}/{nm}_{tag}.json")); ee = sorted(x.get("ee_to_obj_min", 9) for x in r)
    print(f"RESULT {tag} {nm}: 成功 {sum(1 for x in r if x.get('done') and not x.get('collided'))}/{len(r)}・3cm 持ち上げ {sum(1 for x in r if (x.get('obj_lift_max') or 0) >= 0.03)}・最接近 中央 {ee[len(ee)//2]*100:.1f}cm・5cm 以内 {sum(e < .05 for e in ee)}・衝突 {sum(1 for x in r if x.get('collided'))}")
PYS
done
say "A_DONE"
