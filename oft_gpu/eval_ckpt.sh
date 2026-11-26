#!/bin/bash
# 中間ckpt(学習途中のアダプタ)を単独でT3評価する。box_chain のレッグ機構に乗らない
# 「規模の曲線」を測るための道具。
#
#   bash eval_ckpt.sh ~/data/parc/runs/t3b_s0/ckpt_18000 t3b18k
#
# soup_from_adapters に同じアダプタを2回渡す(α/2×2 = Δ1回分)ので、レッグの soup と
# 同じ経路で焼き込まれる=比較可能。評価後にモデルを削除して / を空ける。
set -uo pipefail
CKPT=${1:?使い方: eval_ckpt.sh <ckptディレクトリ> <名前>}
NAME=${2:?名前が要る}
ROOT=${ROOT:-/work}
KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; FIN=$ROOT/finrepo
VENV=${VENV:-$HOME/venv_parc}; PY=$VENV/bin/python
P=$HOME/data/parc; RES=$P/results
M=$ROOT/model_ck_$NAME
SRV=$ROOT/srv_ck_$NAME

[ -d "$CKPT" ] || { echo "★ ckpt が無い: $CKPT"; exit 1; }
free=$(df -Pm / | tail -1 | awk '{print $4}')
[ "$free" -ge 20000 ] || { echo "★ / の空きが ${free}MB (<20GB)。中断"; exit 1; }

echo "=== $NAME: $CKPT を焼き込み ==="
"$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/oft_model" \
  --a "$CKPT" --b "$CKPT" --vendor "$KIT/finals_sub/vendor" --out "$M" || exit 1

rm -rf "$SRV"; mkdir -p "$SRV/model_weights/policy"
cp "$KIT/finals_sub/policy_server.py" "$SRV/"
ln -s "$KIT/finals_sub/vendor" "$SRV/vendor"
for f in "$M"/*; do
  case $f in *_checkpoint.pt) ln -s "$f" "$SRV/model_weights/";;
             *) ln -s "$f" "$SRV/model_weights/policy/";; esac
done
ln -s "$ROOT/payload/weights/soup/hf_cache" "$SRV/model_weights/hf_cache" 2>/dev/null || \
  ln -s "$ROOT/oft_model" "$SRV/model_weights/hf_cache" 2>/dev/null || true

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg
"$PY" "$SRV/policy_server.py" --port 8300 > "$P/srv_ck_$NAME.log" 2>&1 &
SP=$!
for _ in $(seq 1 60); do
  curl -s -o /dev/null http://127.0.0.1:8300/ && break
  grep -q Traceback "$P/srv_ck_$NAME.log" && { echo "★ サーバ起動失敗"; tail -8 "$P/srv_ck_$NAME.log"; kill $SP; exit 1; }
  sleep 5
done

PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" --bddl-dir "$KIT/work/t3_holdout" \
  --server-url http://127.0.0.1:8300 --limit 50 --episodes 2 \
  --out "$RES/t3_${NAME}_holdout.json" 2>&1 | tail -12
# ★ holdout_v2 = タスク同一・**指示だけ**公式スタイル。旧セットとの差が「指示の効き」。
#   同じモデルを両方で測ると、データの効果と指示の効果を分離できる。
[ -d "$KIT/work/t3_holdout_v2" ] && \
  PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" --bddl-dir "$KIT/work/t3_holdout_v2" \
    --server-url http://127.0.0.1:8300 --limit 50 --episodes 2 \
    --out "$RES/t3_${NAME}_holdout_v2.json" 2>&1 | tail -12
# ★ 公式4タスクは .pruned_init を注入して測る(box_chain と同じ理由)
PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" \
  --bddl-dir "$FIN/compe/t3/assets/bddl_files/libero_t3" \
  --init-dir "$FIN/compe/t3/assets/init_files/libero_t3" \
  --server-url http://127.0.0.1:8300 --limit 0 --episodes "${T3_OFFICIAL_EPS:-25}" \
  --out "$RES/t3_${NAME}_official.json" 2>&1 | tail -12
kill $SP 2>/dev/null; wait $SP 2>/dev/null

"$PY" - "$RES" "$NAME" <<'EOF'
import glob, json, os, sys
res, name = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(os.path.join(res, f"t3_{name}_*.json"))):
    rows = json.load(open(f))
    ok = sum(1 for r in rows if r["done"] and not r["collided"])
    lift = sum(1 for r in rows if r.get("obj_lift_max", 0) > 0.03)
    print(f"{os.path.basename(f):32s} n={len(rows):3d} 成功={ok:3d} "
          f"done={sum(1 for r in rows if r['done']):3d} 掴めた={lift:3d}")
EOF
rm -rf "$M" "$SRV"     # zipにしないので保持しない。/ を空ける
command -v parc-home-sync >/dev/null && parc-home-sync data-push || true
echo "=== $NAME 完了 ==="
