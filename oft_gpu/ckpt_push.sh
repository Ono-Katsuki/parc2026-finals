#!/bin/bash
# 学習中の途中 ckpt を保存直後に HF(HF_MODELS_USER)へ送ってローカルから消す(2026-09-25、ユーザーの指示)。
#   train_oft_sft.py が PARC_CKPT_HOOK=このファイル で保存ごとに背景起動する: ckpt_push.sh <ckpt_dir> <step> <n_steps>
#   最終 ckpt(step == n_steps)は触らない(chain が adapters/ に写して hf_up する)。PARC_CKPT_KEEP に含む step はローカルにも残す(r2longb の 36000)。
set -u
ck=$1; step=$2; n=$3
[ "$step" = "$n" ] && exit 0
run=$(basename "$(dirname "$ck")")            # <leg>_s<seed>
dst="adapters/$run/ckpt_$step"
tok=${HF_MODELS_TOKEN:-}; [ -n "$tok" ] || { [ -s "${PARC_P:-}/.hf_token_models" ] && tok=$(cat "$PARC_P/.hf_token_models"); }
[ -n "$tok" ] || { echo "(ckpt_push: トークン無し → $dst は上げない・消さない)"; exit 0; }
for try in 1 2 3; do
  HF_MODELS_TOKEN=$tok "${PYBOOT:-python3}" - "$ck" "$dst" <<'PYU' && ok=1 && break
import os, sys
from huggingface_hub import HfApi
src, dst = sys.argv[1:3]; api = HfApi(token=os.environ['HF_MODELS_TOKEN']); repo = os.environ['HF_MODELS']
api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(folder_path=src, path_in_repo=dst, repo_id=repo, repo_type='dataset', commit_message='add '+dst)
print('ckpt_push: HF 退避', dst, flush=True)
PYU
  ok=0; echo "(ckpt_push: 失敗 try $try → 60 秒後に再試行)"; sleep 60
done
[ "${ok:-0}" = 1 ] || { echo "★ ckpt_push: $dst の退避に失敗(ローカルに残す)"; exit 0; }
case " ${PARC_CKPT_KEEP:-} " in *" $step "*) echo "ckpt_push: $step はローカルにも保持";; *) rm -rf "$ck"; echo "ckpt_push: ローカル削除 $ck"
  # ★ 09/30: ~/data の側(本命の run)にあった ckpt は、再開点の push で S3 にも上がっている。S3 は消したものを反映しないので S3 からも消す
  case "$ck" in "${PARC_P:-/nonexistent}"/*) command -v aws >/dev/null && [ -n "${PARC_DATA_S3:-}" ] && aws s3 rm "$PARC_DATA_S3/${ck#${PARC_P}/}/" --recursive --region "${PARC_DATA_REGION:-us-east-1}" --only-show-errors || true;; esac;;
esac
