#!/bin/bash
# 公式T3の4タスクで「指示文の言い回し」だけを変えた A/B を回す。重みは一切触らない。
#
#   bash lang_ab.sh <モデルdir|TEMPLATE> <名前>
#
# ★ 仮説(独立監査 2026-08-31): ベースは「置き場から取り出す」を63.8%でこなすのに、
#   公式T3では物体に35cm以内へ近づかない。公式の指示
#   "take X off/out of Y and put it back on the table <空間修飾>" は
#   LIBERO-plusコーパス2,070文中**7文しか無い**言い回しで、方策が学習時に見ていない。
#   ゾーンは7〜11.5cmと広く運搬は18〜52cm＝どこへ置くかは空間修飾だけが決める。
#   → 指示をコーパス馴染みの形へ写すだけで動くなら、データ合成は的外れだったことになる。
set -uo pipefail
SRC=${1:?モデルdir か TEMPLATE}
NAME=${2:?名前}
ROOT=${ROOT:-/work}; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; FIN=$ROOT/finrepo
VENV=${VENV:-$HOME/venv_parc}; PY=$VENV/bin/python
P=$HOME/data/parc; RES=$P/results
M=$SRC
if [ "$SRC" = "TEMPLATE" ]; then M=$ROOT/payload/weights/soup/policy; fi
SRV=$ROOT/srv_lang_$NAME
rm -rf "$SRV"; mkdir -p "$SRV/model_weights/policy"
cp "$KIT/finals_sub/policy_server.py" "$SRV/"; ln -s "$KIT/finals_sub/vendor" "$SRV/vendor"
for f in "$M"/*; do case $f in *_checkpoint.pt) ln -s "$f" "$SRV/model_weights/";;
                              *) ln -s "$f" "$SRV/model_weights/policy/";; esac; done
HFC=$ROOT/payload/weights/soup/hf_cache
[ -d "$HFC" ] || HFC=$KIT/finals_sub/model_weights/hf_cache
ln -s "$HFC" "$SRV/model_weights/hf_cache"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg
"$PY" "$SRV/policy_server.py" --port 8400 > "$P/srv_lang_$NAME.log" 2>&1 &
SP=$!
for _ in $(seq 1 60); do curl -s -o /dev/null http://127.0.0.1:8400/ && break
  grep -q Traceback "$P/srv_lang_$NAME.log" && { echo "★サーバ起動失敗"; tail -8 "$P/srv_lang_$NAME.log"; kill $SP; exit 1; }
  sleep 5; done
for MODE in raw plain pickup; do
  echo "########## 指示モード: $MODE ##########"
  PARC_FIN="$FIN" PARC_LANG_MODE=$MODE "$PY" "$KIT/work/eval_t3_policy.py" \
    --bddl-dir "$FIN/compe/t3/assets/bddl_files/libero_t3" \
    --server-url http://127.0.0.1:8400 --limit 0 --episodes 4 \
    --out "$RES/lang_${NAME}_${MODE}.json" 2>&1 | tail -14
done
kill $SP 2>/dev/null; wait $SP 2>/dev/null
rm -rf "$SRV"
"$PY" - "$RES" "$NAME" <<'PYEOF'
import glob, json, os, sys
res, name = sys.argv[1], sys.argv[2]
print("\n=== 指示文A/B の結果 ===")
for m in ("raw", "plain", "pickup"):
    f = os.path.join(res, f"lang_{name}_{m}.json")
    if not os.path.exists(f): continue
    r = json.load(open(f))
    ok = sum(1 for x in r if x["done"] and not x["collided"])
    print(f"  {m:7s} n={len(r):3d} 成功={ok:2d} "
          f"掴めた={sum(1 for x in r if x.get('obj_lift_max',0)>0.03):2d} "
          f"触れた={sum(1 for x in r if x.get('ee_to_obj_min',9)<0.05):2d} "
          f"EE最接近中央値={sorted(x.get('ee_to_obj_min',9) for x in r)[len(r)//2]:.3f}m")
PYEOF
command -v parc-home-sync >/dev/null && parc-home-sync data-push || true
