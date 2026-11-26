#!/bin/bash
# ★ 11/02 リーダーボードの 8 本(T1_TASKS.csv の 4 課題 × init 0・1)を公式 pipeline で回し、本ごとに「対象物以外の物の最大の動き(mm、L1)と
#   その step」を記録する(pipeline の rollout.py を写して記録を足すだけ。採点の中身は変えない)。ユーザーの指示:
#   π は T1 LB で 8 本とも達成(全部 300 未満)したのに 0.525 = 2 本ぶん点が消えた。どの物が何 mm で 1mm 判定に落ちるか・成功した本の余裕を見る。
#   MODE G = 固定ノイズ(提出の形、box では決定的)/ E = 毎回違うノイズ(採点機の描画の違いで軌跡が分かれる代わりの揺れ)。K 回くり返す。
#   記録 records/2026-10-30/r3x.md。usage: bash ~/r3x/lb_dbg.sh <policy dir> <名前> [K 既定 1] [G|E] >> ~/data/parc/lb_dbg.log 2>&1
set -uo pipefail
POL=$1; NAME=$2; K=${3:-1}; MODE=${4:-G}; PORT=${LBD_PORT:-8662}; TR=${LBD_TRACK:-track1}; NE=${LBD_NE:-2}
# ★ LBD_OBS / LBD_ACT: 本番だけが足しているかもしれない観測ノイズ・行動ノイズ(配布の config.py は TRACK_PERTURBATIONS の値が消してある)を
#   T1/T2 に入れる(既定 0 = 配布版と同じ)。ユーザーの指示の切り分け。
LBD_OBS=${LBD_OBS:-0}; LBD_ACT=${LBD_ACT:-0}; export LBD_OBS LBD_ACT
KIT=/work/kit; FIN=/work/finrepo; D=/work/lbr_dbg; OUT=/work/lb_dbg/${NAME}_${MODE}_o${LBD_OBS}_a${LBD_ACT}; S=/work/lbd_srv_${NAME}_$MODE
say() { echo "$(date -u '+%m/%d %H:%M:%S') lb_dbg[$NAME $MODE]: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
# ★ LBD_SRV=gvss: R2 の T1 提出物(R1 + gvSS)と同じ OFT サーバ(finals_gvss、env なし = 提出の既定)。POL = 焼いた OFT の重み(/work/model_r1base)
LBD_SRV=${LBD_SRV:-pi}
if [ "$LBD_SRV" = gvss ]; then [ -f "$POL/config.json" ] && [ -f "$POL/action_head--150000_checkpoint.pt" ] || { say "★ $POL が OFT の重みでない"; exit 1; }
else [ -f "$POL/model.safetensors" ] || { say "★ $POL が無い"; exit 1; }; fi
[ -f "$FIN/pipeline/rollout.py" ] || { say "★ $FIN/pipeline が無い"; exit 1; }
# 1) pipeline の写し(rollout.py に記録を足す)
if [ ! -f "$D/.ok" ]; then
  rm -rf "$D"; mkdir -p "$D"
  for f in "$FIN"/*; do [ "$(basename "$f")" = pipeline ] || ln -s "$f" "$D/"; done
  cp -r "$FIN/pipeline" "$D/pipeline"; rm -rf "$D/pipeline/__pycache__"
  "$HOME/venv_parc/bin/python" - "$D/pipeline/rollout.py" <<'PYP' || { say "★ rollout.py の書き換えに失敗"; exit 1; }
import sys
p = sys.argv[1]; s = open(p).read()
reps = [
    ("import logging\n", "import json\nimport logging\n"),
    ("        object_max_disp: dict[str, float] = {}\n", "        object_max_disp: dict[str, float] = {}\n        _dbg_step: dict[str, int] = {}\n"),
    ("                        object_max_disp[name] = d\n", "                        object_max_disp[name] = d\n                        _dbg_step[name] = step + 1\n"),
    ("        collided = any(d > collision_threshold for d in object_max_disp.values())\n",
     "        collided = any(d > collision_threshold for d in object_max_disp.values())\n"
     "        logger.info(\"DISP %s ep=%d steps=%d done=%s collided=%s ooi=%s top=%s\", task_info.name, episode_id, total_steps, bool(done), collided,\n"
     "                    sorted(obj_of_interest), json.dumps({k: [round(v * 1000, 3), _dbg_step.get(k)] for k, v in sorted(object_max_disp.items(), key=lambda x: -x[1])[:5]}))\n"),
]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s)
PYP
  touch "$D/.ok"
fi
if [ ! -f "$D/.ok2" ]; then   # config.py: T1/T2 の摂動を環境変数から(0 なら配布版と同じ空の設定と同じ動き)
  "$HOME/venv_parc/bin/python" - "$D/pipeline/config.py" <<'PYC' || { say "★ config.py の書き換えに失敗"; exit 1; }
import sys
p = sys.argv[1]; s = open(p).read()
for t in ("TRACK1", "TRACK2"):
    a = f"    Track.{t}: PerturbationConfig(\n    ),\n"
    b = f"    Track.{t}: PerturbationConfig(observation_noise=float(os.environ.get('LBD_OBS', '0')), action_noise=float(os.environ.get('LBD_ACT', '0'))),\n"
    assert s.count(a) == 1, t
    s = s.replace(a, b)
assert "import os" in s
open(p, "w").write(s)
PYC
  touch "$D/.ok2"
fi
# 2) サーバ(lb_repro.sh と同じ finals_pi・env なし。G だけ PARC_GOLDEN=0)
for _ in $(seq 1 60); do [ "$(gpu_free)" -ge "${LBD_NEED:-20000}" ] && break; sleep 30; done
rm -rf "$S" "$OUT"; mkdir -p "$S/model_weights" "$OUT"
if [ "$LBD_SRV" = gvss ]; then
  cp "$KIT/finals_gvss/policy_server.py" "$S/"; ln -s "$KIT/finals_sub/vendor" "$S/vendor"; ln -s "$POL" "$S/model_weights/policy"
  for f in action_head--150000_checkpoint.pt proprio_projector--150000_checkpoint.pt; do ln -s "$POL/$f" "$S/model_weights/$f"; done
  mkdir -p "$S/model_weights/hf_cache"
  ( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin "$HOME/venv_parc/bin/python" policy_server.py --port "$PORT" > "$OUT/srv.log" 2>&1 ) &
else
  cp "$KIT/finals_pi/policy_server.py" "$S/"; ln -s "$KIT/finals_pi/vendor" "$S/vendor"; ln -s "$POL" "$S/model_weights/policy"
  ln -s "$KIT/finals_pi/model_weights/hf_cache" "$S/model_weights/hf_cache"
  GENV=""; [ "$MODE" = G ] && GENV="PARC_GOLDEN=0"
  ( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin $GENV "$HOME/venv_pi/bin/python" policy_server.py --port "$PORT" > "$OUT/srv.log" 2>&1 ) &
fi
SP=$!
for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; grep -q Traceback "$OUT/srv.log" && { say "★ サーバ起動失敗"; kill $SP; exit 1; }; sleep 5; done
say "サーバ起動(GPU の空き $(gpu_free) MiB)→ $TR × $NE 本/課題 × $K 回(観測ノイズ $LBD_OBS・行動ノイズ $LBD_ACT)"
for k in $(seq 1 "$K"); do
  ( cd "$D" && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH="/work/LIBERO-plus:$D" PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg PYTHONUNBUFFERED=1 && \
    "$HOME/venv_parc/bin/python" -m pipeline --server-url "http://127.0.0.1:$PORT" --track "$TR" --n-episodes "$NE" --output-dir "$OUT/run$k" --verbose ) > "$OUT/run$k.log" 2>&1
  say "  回 $k rc=$?"; grep -a -o 'DISP .*' "$OUT/run$k.log"
done
kill $SP 2>/dev/null; wait $SP 2>/dev/null
say "LB_DBG_DONE $OUT"
