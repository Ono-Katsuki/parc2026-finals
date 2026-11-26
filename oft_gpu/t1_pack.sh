#!/bin/bash
# ★ 10/31 T1 の提出候補を作って確かめ、HF に退避する(作るだけ。提出はユーザーの了承の後)。記録 records/2026-10-30/r3x.md。
#   r3t1m 96k のとき(10/31 朝)に手でやった手順をまとめたもの:
#   (1) pack_t1_pi.py --mode G --slim --zip(サーバの既定を固定ノイズ・[AUTOFIX] の print を削除・compile・ビルドパス・validate --static・sha256)
#   (2) validate_submission.py の動的スモーク(/health・/reset・/act)
#   (3) zip を展開したものをそのまま env なしで起動 → memE の先頭 60 課題で評価レーンの memG と照合(r3_envfree_check.py --srv-root)
#       並列は GPU の空きで決める(T3 と同じ GPU のときは 1 本)
#   (4) HF HF_MODELS_USER/parc2026-models の pi/r3/<タグ>/sub_t1_<名前>_G.zip へ
#   usage: setsid nohup bash ~/r3x/t1_pack.sh /work/pi/runs/pi_r3t1ms/ckpt_14000 r3t1msc14000 r3t1ms >> ~/r3x/t1_pack.log 2>&1 < /dev/null &
set -uo pipefail
CK=$1; NAME=$2; TAG=${3:-r3t1ms}
P=$HOME/data/parc; PY=$HOME/venv_pi/bin/python; OUT=/work/sub_t1_${NAME}_G; UNZ=/work/sub_unz_${NAME}
say() { echo "$(date '+%m/%d %H:%M') t1_pack[$NAME]: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
[ -f "$CK/model.safetensors" ] || { say "★ $CK が無い"; exit 1; }
[ -f "$P/results/r3_${NAME}_memG/DONE" ] || { say "★ 照合に使う評価 results/r3_${NAME}_memG が無い"; exit 1; }
PK=/work/kit/oft_gpu/pack_t1_pi.py; [ -f ~/r3x/pack_t1_pi.py ] && PK=~/r3x/pack_t1_pi.py
VS=/work/kit/validate_submission.py; [ -f ~/r3x/validate_submission.py ] && VS=~/r3x/validate_submission.py
EF=~/r3x/r3_envfree_check.py; [ -f "$EF" ] || EF=/work/kit/oft_gpu/r3_envfree_check.py

say "(1) 作る $CK → $OUT.zip"
rm -rf "$OUT" "$OUT.zip"
( cd /work && "$PY" "$PK" --ckpt "$CK" --mode G --out "$OUT" --slim --zip ) 2>&1 | tail -25
[ -s "$OUT.zip" ] || { say "★ zip ができていない"; exit 1; }
SHA=$(sha256sum "$OUT.zip" | cut -d' ' -f1); say "zip $(du -h "$OUT.zip" | cut -f1) sha256 $SHA"

# サーバを立てる(2)(3)は GPU の空き 22GB を待つ(T3・r3t2m と同じ GPU)
for _ in $(seq 1 90); do [ "$(gpu_free)" -ge 22000 ] && break; sleep 60; done
say "(2) validate の動的スモーク(GPU の空き $(gpu_free) MiB)"
( cd /work && "$PY" "$VS" "$OUT.zip" --port 8931 2>&1 | tail -15 | cut -c1-240 )

say "(3) 展開したものを env なしで起動して照合"
rm -rf "$UNZ"; mkdir -p "$UNZ"
"$HOME/venv_parc/bin/python" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$OUT.zip" "$UNZ" || { say "★ 展開に失敗"; exit 1; }
SRV=$UNZ; [ -f "$SRV/policy_server.py" ] || SRV=$(dirname "$(find "$UNZ" -maxdepth 3 -name policy_server.py | head -1)")
for _ in $(seq 1 90); do [ "$(gpu_free)" -ge 22000 ] && break; sleep 60; done
f=$(gpu_free); EP=1; [ "${f:-0}" -ge 40000 ] && EP=2
say "GPU の空き ${f} MiB → 並列 $EP(サーバ $SRV)"
"$PY" "$EF" --ckpt "$CK" --name "$NAME" --modes G --n 60 --par "$EP" --port0 8495 --out "/work/envfree_$NAME" --srv-root "$SRV" 2>&1 | tail -20

say "(4) HF へ退避"
HF_TOKEN=$(tr -d '\n' < "$P/.hf_token_models") "$HOME/venv_parc/bin/python" - "$OUT.zip" "pi/r3/$TAG/sub_t1_${NAME}_G.zip" "$SHA" <<'PY'
import sys
from huggingface_hub import HfApi
src, dst, sha = sys.argv[1:4]
HfApi().upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id="HF_MODELS_USER/parc2026-models", repo_type="dataset",
                    commit_message=f"r3 T1 candidate {dst} (sha256 {sha[:8]})")
print("HFUP_OK", dst)
PY
say "T1_PACK_DONE $NAME sha256 $SHA"
