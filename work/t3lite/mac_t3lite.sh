#!/bin/zsh
# ★ 11/03 t3lite(T3 の小さいモデル: 固定 DINOv2-small + 固定 Qwen の文の特徴 + 状態 → 8 step × 7 の MLP)を Mac で。
#   ユーザーの指示(3.8 は 27B 以上しか無い → 同じ作りの小型 Qwen3.5-0.8B と、元の Qwen2.5-0.5B を並べる)。
#   (1) 配合 work/t3lite/mix(build_mix.py、box の r3t3m_data.sh と同じ規則)
#   (2) 画像の特徴(oft_gpu/t3lite.py feats、コマの間引き 3 × 群の間引き)→ work/t3lite/out/feats.pt
#   (3) 学習: Qwen2.5-0.5B(層 12)→ head_q25.pt、Qwen3.5-0.8B(層 12)→ head_q35.pt
#   (4) 各頭をサーバに載せて cond3(40 課題・照明/背景+カメラ+ノイズ 3 重ね・学習外 init、box の π 90k は 10/40)を 1 本ずつ
#   usage: nohup zsh work/t3lite/mac_t3lite.sh > work/t3lite/mac_t3lite.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
L=work/t3lite; O=$L/out; PY=./venv/bin/python; PORT=8670
say() { echo "$(date -u '+%m/%d %H:%M:%S') mac_t3lite: $*"; }
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
FIX=work/evalcfg/r3_instr_fix.json
mkdir -p $O
if [ ! -f $L/mix/GROUPS.json ]; then
  say "(1) 配合"
  $PY $L/build_mix.py $L/mix || { say "★ 配合に失敗"; exit 1; }
fi
if [ ! -f $O/feats.pt ]; then
  say "(2) 画像の特徴"
  $PY oft_gpu/t3lite.py feats --out $O --mix $L/mix --groups t3grid,t3r2,t3lang --stride 3 --workers 4 --img-size 126 --instr-fix $FIX || { say "★ 特徴に失敗"; exit 1; }
fi
for spec in "q35:Qwen/Qwen3.5-0.8B:12" "q25:Qwen/Qwen2.5-0.5B:12"; do
  tag=${spec%%:*}; rest=${spec#*:}; qm=${rest%:*}; ql=${rest##*:}
  if [ ! -f $O/head_$tag.pt ]; then
    say "(3) 学習 $tag($qm 層 $ql)"
    $PY oft_gpu/t3lite.py train --out $O --qwen $qm --qwen-layer $ql --head head_$tag.pt --epochs 15 --batch 2048 --lr 1e-3 || { say "★ 学習 $tag に失敗"; continue; }
  fi
  R=$L/cond3_$tag.json
  [ -s $R ] && { say "$tag の cond3 は測り済み"; continue; }
  say "(4) サーバ $tag → cond3"
  $PY oft_gpu/t3lite.py serve --out $O --head head_$tag.pt --port $PORT --instr-fix $FIX > $L/srv_$tag.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback $L/srv_$tag.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバ $tag が起動しない"; tail -5 $L/srv_$tag.log; kill $SP 2>/dev/null; continue; }
  $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT --max-steps 300 --limit 0 \
      --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --out $R > $L/eval_cond3_$tag.log 2>&1
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
  $PY - $R <<'PYS'
import json, sys
r = json.load(open(sys.argv[1]))
ok = sum(1 for x in r if x.get("done") and not x.get("collided"))
g = [x for x in r if x.get("grasped") or x.get("grasp")]
print(f"  cond3 {ok}/{len(r)}・掴み {len(g)}・step 中央 {sorted(x.get('steps', 300) for x in r)[len(r) // 2] if r else '-'}")
PYS
done
say "MAC_T3LITE_DONE"
