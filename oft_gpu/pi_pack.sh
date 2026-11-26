#!/bin/bash
# ★ 11/02 R3 の最後の box: 各 Track の本命の ckpt から提出用 zip を作って確かめ、HF に退避する(作るだけ。提出はユーザーの了承の後)。
#   t1_pack.sh(10/31、T1 用)を Track 別に: 記録 records/2026-10-30/r3x.md「11/02 最後の箱」。
#   (1) pack_t1_pi.py --mode G --slim --zip(サーバの既定を固定ノイズ・[AUTOFIX] の print を削除・compile・ビルドパス・validate --static・sha256)
#   (2) validate_submission.py の動的スモーク(/health・/reset・/act)
#   (3) zip を展開したものをそのまま env なしで起動して評価レーンと照合
#       t1/t2: r3_envfree_check.py --srv-root(memG と同じ課題・init 0・seed 42 の先頭 60 課題。物差しの一覧は t1 = r3t1m_memE、t2 = <TAG>_memE)
#       t3   : eval_t3_policy.py を g60 の先頭 10 課題(レーンと同じ --cond-hard 種 961・/work/t3_g60_init)で → r3t3m_eval/<名前>_g60.json と課題ごとに照合
#   (4) HF HF_MODELS_USER/parc2026-models の pi/r3/<TAG>/sub_<track>_<名前>_G.zip へ
#   usage: setsid nohup bash ~/r3x/pi_pack.sh <ckpt dir> <名前> <TAG> <t1|t2|t3> >> ~/data/parc/pi_pack_<名前>.log 2>&1 < /dev/null &
#     名前は評価レーンの結果の名前: T1/T2 = <TAG>c<step>(results/r3_<名前>_memG)、T3 = <TAG>_<step>(r3t3m_eval/<名前>_g60.json)
set -uo pipefail
CK=$1; NAME=$2; TAG=$3; TR=$4
P=$HOME/data/parc; PY=$HOME/venv_pi/bin/python; PYP=$HOME/venv_parc/bin/python
OUT=/work/sub_${TR}_${NAME}_G; UNZ=/work/sub_unz_${NAME}
say() { echo "$(date -u '+%m/%d %H:%M') pi_pack[$NAME]: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
wait_gpu() { for _ in $(seq 1 120); do [ "$(gpu_free)" -ge "${1:-22000}" ] && return 0; sleep 60; done; say "★ GPU の空きが 2 時間 ${1:-22000} MiB に届かない"; return 1; }
case $TR in t1|t2|t3) ;; *) say "★ Track は t1/t2/t3"; exit 1;; esac
[ -f "$CK/model.safetensors" ] || { say "★ $CK が無い"; exit 1; }
PACK_ONLY=${PACK_ONLY:-0}   # ★ 11/02 1 = GPU を使う(2)(3)を飛ばす(リーダーボードに出す用。起動の確かめはリーダーボード自身。同じ作り方の T1 の zip は公式の採点を通った)
[ "$PACK_ONLY" = 1 ] || case $TR in
  t1|t2) [ -f "$P/results/r3_${NAME}_memG/DONE" ] || { say "★ 照合に使う評価 results/r3_${NAME}_memG が無い"; exit 1; };;
  t3) [ -s "$P/r3t3m_eval/${NAME}_g60.json" ] || { say "★ 照合に使う評価 r3t3m_eval/${NAME}_g60.json が無い"; exit 1; }
      [ -d /work/t3_g60_init ] && [ -d /work/t3_g60_bddl ] || { say "★ 物差し g60(/work/t3_g60_*)が無い"; exit 1; };;
esac
PK=/work/kit/oft_gpu/pack_t1_pi.py; [ -f ~/r3x/pack_t1_pi.py ] && PK=~/r3x/pack_t1_pi.py
VS=/work/kit/validate_submission.py; [ -f ~/r3x/validate_submission.py ] && VS=~/r3x/validate_submission.py
EF=~/r3x/r3_envfree_check.py; [ -f "$EF" ] || EF=/work/kit/oft_gpu/r3_envfree_check.py

say "(1) 作る $CK → $OUT.zip"
rm -rf "$OUT" "$OUT.zip"
( cd /work && "$PY" "$PK" --ckpt "$CK" --mode G --out "$OUT" --slim --zip ) 2>&1 | tail -25
[ -s "$OUT.zip" ] || { say "★ zip ができていない"; exit 1; }
SHA=$(sha256sum "$OUT.zip" | cut -d' ' -f1); say "zip $(du -h "$OUT.zip" | cut -f1) sha256 $SHA"

if [ "$PACK_ONLY" != 1 ]; then
wait_gpu 22000 || exit 1
say "(2) validate の動的スモーク(GPU の空き $(gpu_free) MiB)"
( cd /work && "$PY" "$VS" "$OUT.zip" --port 8931 2>&1 | tail -15 | cut -c1-240 )

say "(3) 展開したものを env なしで起動して照合"
rm -rf "$UNZ"; mkdir -p "$UNZ"
"$PYP" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$OUT.zip" "$UNZ" || { say "★ 展開に失敗"; exit 1; }
SRV=$UNZ; [ -f "$SRV/policy_server.py" ] || SRV=$(dirname "$(find "$UNZ" -maxdepth 3 -name policy_server.py | head -1)")
wait_gpu 22000 || exit 1
if [ "$TR" = t3 ]; then
  PORT=8941; B=/work/pack_t3_bddl_$NAME; rm -rf "$B"; mkdir -p "$B"
  ls /work/t3_g60_bddl | sort | head -10 | while read -r f; do ln -s "$(readlink -f "/work/t3_g60_bddl/$f")" "$B/$f"; done
  ( cd "$SRV" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin "$PY" policy_server.py --port "$PORT" > "$P/srv_pack_$NAME.log" 2>&1 ) &
  SP=$!
  for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$P/srv_pack_$NAME.log" && { say "★ サーバ起動失敗"; kill $SP; exit 1; }; sleep 5; done
  ( cd /work/kit && export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:/work/kit PARC_LIBERO=/work/LIBERO-plus \
      PYTHONUNBUFFERED=1 MPLBACKEND=Agg PARC_FIN=/work/finrepo && \
    "$PYP" work/eval_t3_policy.py --server-url "http://127.0.0.1:$PORT" --max-steps 300 --limit 0 --meta work/t3_grid/BENCH.json \
      --bddl-dir "$B" --episodes 1 --cond-hard --cond-seed 961 --init-dir /work/t3_g60_init --out "/work/pack_t3_$NAME.json" > "$P/pack_t3_eval_$NAME.log" 2>&1 )
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
  "$PYP" - "/work/pack_t3_$NAME.json" "$P/r3t3m_eval/${NAME}_g60.json" <<'PYC'
import json, sys
mine = {r["task"]: r for r in json.load(open(sys.argv[1]))}; lane = {r["task"]: r for r in json.load(open(sys.argv[2]))}
ts = [t for t in mine if t in lane]; key = lambda r: (r["done"], r["collided"], r["steps"])
same = sum(key(mine[t]) == key(lane[t]) for t in ts)
print(f"t3 照合 {len(ts)} 課題・成否/衝突/step 一致 {same}・成功 env なし {sum(mine[t]['done'] and not mine[t]['collided'] for t in ts)} / レーン {sum(lane[t]['done'] and not lane[t]['collided'] for t in ts)}")
for t in ts:
    if key(mine[t]) != key(lane[t]):
        print(f"   違い {t[:60]}: env なし {key(mine[t])} / レーン {key(lane[t])}")
PYC
  echo "  サーバが起動後に出した行: $(grep -cv '^\s*$' "$P/srv_pack_$NAME.log")(先頭 5 行)"; head -5 "$P/srv_pack_$NAME.log" | cut -c1-200
else
  LT=r3t1m; [ "$TR" = t2 ] && LT=$TAG
  f=$(gpu_free); EP=1; [ "${f:-0}" -ge 40000 ] && EP=2
  say "GPU の空き ${f} MiB → 並列 $EP(サーバ $SRV、一覧 ${LT}_memE)"
  "$PY" "$EF" --ckpt "$CK" --name "$NAME" --tag "$LT" --modes G --n 60 --par "$EP" --port0 8495 --out "/work/envfree_$NAME" --srv-root "$SRV" 2>&1 | tail -20
fi
fi   # PACK_ONLY

say "(4) HF へ退避"
HF_TOKEN=$(tr -d '\n' < "$P/.hf_token_models") "$PYP" - "$OUT.zip" "pi/r3/$TAG/sub_${TR}_${NAME}_G.zip" "$SHA" <<'PY'
import sys
from huggingface_hub import HfApi
src, dst, sha = sys.argv[1:4]
HfApi().upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id="HF_MODELS_USER/parc2026-models", repo_type="dataset",
                    commit_message=f"r3 candidate {dst} (sha256 {sha[:8]})")
print("HFUP_OK", dst)
PY
say "PI_PACK_DONE $NAME sha256 $SHA"
