#!/bin/bash
# Mac 側: payload を組んで HF 私設 dataset repo へアップロードする。
#   bash oft_gpu/pack_payload.sh            # code+data+assets+weights 全部
#   bash oft_gpu/pack_payload.sh rev        # 反転プールだけ追加アップロード(採取完了後)
# アップロード先: $HF_REPO (既定 katsukiono/parc2026-box, private)
set -euo pipefail
H=$HOME/dev/PARC2026_pre
LP=$HOME/dev/LIBERO-plus
FIN=$HOME/dev/PARC2026_final
STG=${STG:-$HOME/dev/parc_payload}
HF_REPO=${HF_REPO:-katsukiono/parc2026-box}
PYV=$H/venv/bin/python
mkdir -p "$STG"/{code,data,assets,weights}

zst() { # zst <out.tar.zst> <dir> <tar引数...>  (dir に cd してから tar するのでグロブが効く)
  local out=$1 dir=$2; shift 2
  [ -f "$out" ] && { echo "skip(既存): $out"; return; }
  echo "tar: $out"
  (cd "$dir" && eval tar -cf - "$@") | zstd -T0 -5 -q -o "$out"
  du -sh "$out"
}

up() { # up <local> <repo内パス>
  echo "upload: $2"
  "$PYV" - "$1" "$2" <<EOF
import sys
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("$HF_REPO", repo_type="dataset", private=True, exist_ok=True)
p, dst = sys.argv[1], sys.argv[2]
import os
if os.path.isdir(p):
    api.upload_folder(folder_path=p, path_in_repo=dst, repo_id="$HF_REPO", repo_type="dataset")
else:
    api.upload_file(path_or_fileobj=p, path_in_repo=dst, repo_id="$HF_REPO", repo_type="dataset")
print("done:", dst)
EOF
}

if [ "${1:-}" = "rev" ]; then
  rm -f "$STG/data/pool_t3_rev.tar.zst"
  zst "$STG/data/pool_t3_rev.tar.zst" "$H/work" pool_t3_rev
  up "$STG/data/pool_t3_rev.tar.zst" data/pool_t3_rev.tar.zst
  exit 0
fi

# ★ 10/07 ラストラン: 余裕を残す先生の手本 work/pool_teacher_margin も入れる(無いと tar が止まる → 先に build_teacher_sft で作る)
if [ "${1:-}" = "kit" ]; then   # kit だけ作り直して上げる(Runpod 収集チェーンの更新用。zst() は既存を skip するので先に消す)
  rm -f "$STG/code/kit.tar.zst"
  # ★ 09/30 LIBERO-90 の変種(bddl / init / 物体配置の init)を kit に同梱する(box の LIBERO-plus には無い。ベンチ l90b と再生に要る)。
  #   git 管理外の work/l90x_assets に毎回写してから tar に入れ、box_chain が $LP へ写す
  rm -rf "$H/work/l90x_assets"; mkdir -p "$H/work/l90x_assets"/{bddl_files,init_files,init_files_newobj}
  cp -R "$LP/libero/libero/bddl_files/libero_90x" "$H/work/l90x_assets/bddl_files/"
  cp -R "$LP/libero/libero/init_files/libero_90x" "$H/work/l90x_assets/init_files/"
  cp -R "$LP/libero/libero/init_files/libero_newobj/libero_90x" "$H/work/l90x_assets/init_files_newobj/"
  echo "l90x_assets: $(du -sh "$H/work/l90x_assets" | cut -f1)"
  zst "$STG/code/kit.tar.zst" "$H" \
    "--exclude oft/model --exclude oft/venv --exclude '*__pycache__*'" \
    "--exclude finals_sub/model_weights/policy --exclude 'finals_sub/model_weights/*_checkpoint.pt' --exclude 'work/eval7_*' --exclude 'finals_pi/model_weights/policy*'" \
    "oft oft_gpu finals_sub finals_pi pipeline work/*.py work/*.sh work/lang_swap/*.py work/evalcfg work/eval7" \
    "work/repack/vendor work/repack/*.py work/t3_bal work/t3_gen work/t3_holdout work/pool_labels.csv compe work/l90x_assets work/dpo_pairs work/pool_teacher_dpo work/pool_teacher_path work/pool_teacher_sft work/pool_teacher_margin" \
    "work/teacher/*.py work/teacher/hphase work/teacher/hphase_l90 work/pool_human_lp40 finals_gvss finals_gvp1 finals_te"   # ★ 10/30 夜 L90 の先生(hphase_l90)も。10/30 先生(穴埋め)と後処理のサーバ(R1+gvSS の比べ)も。pool_human_lp40 は名前だけ使う(リンク)
  [ "${SKIP_UP:-0}" = 1 ] && { echo "SKIP_UP=1: upload しない → $STG/code/kit.tar.zst"; exit 0; }
  up "$STG/code/kit.tar.zst" code/kit.tar.zst
  echo "=== 完了(kit)。Runpod: HF_PAYLOAD=$HF_REPO bash /workspace/parc/kit/oft_gpu/runpod_collect.sh ==="
  exit 0
fi

if [ "${1:-}" = "pi" ]; then   # π T3 チェーン用: kit(finals_pi 込み) + 公式init起点プール5つ
  zst "$STG/code/kit.tar.zst" "$H" \
    "--exclude oft/model --exclude oft/venv --exclude '*__pycache__*'" \
    "--exclude finals_sub/model_weights/policy --exclude 'finals_sub/model_weights/*_checkpoint.pt' --exclude 'work/eval7_*' --exclude 'finals_pi/model_weights/policy*'" \
    "oft oft_gpu finals_sub finals_pi pipeline work/*.py work/*.sh work/lang_swap/*.py work/evalcfg work/eval7" \
    "work/repack/vendor work/repack/*.py work/t3_bal work/t3_gen work/t3_holdout work/pool_labels.csv compe"
  [ -s "$STG/data/pool_t3_official_all.tar.zst" ] || \
    zst "$STG/data/pool_t3_official_all.tar.zst" "$H/work" \
      "pool_t3_official pool_t3_official_j03 pool_t3_official_j03b pool_t3_official_v1a pool_t3_official_v1b"
  up "$STG/code/kit.tar.zst" code/kit.tar.zst
  up "$STG/data/pool_t3_official_all.tar.zst" data/pool_t3_official_all.tar.zst
  echo "=== 完了(pi)。box: HF_PAYLOAD=$HF_REPO bash /work/kit/oft_gpu/pi_chain.sh ==="
  exit 0
fi

echo "=== code ==="
zst "$STG/code/kit.tar.zst" "$H" \
  "--exclude oft/model --exclude oft/venv --exclude '*__pycache__*'" \
  "--exclude finals_sub/model_weights/policy --exclude 'finals_sub/model_weights/*_checkpoint.pt' --exclude 'work/eval7_*'" \
  "--exclude 'finals_pi/model_weights/policy*'" \
  "oft oft_gpu finals_sub finals_pi pipeline work/*.py work/*.sh work/lang_swap/*.py work/evalcfg work/eval7" \
  "work/repack/vendor work/repack/*.py" \
  "work/t3_bal work/t3_gen work/t3_holdout work/pool_labels.csv compe"
zst "$STG/code/libero_code.tar.zst" "$LP" \
  "--exclude libero/libero/assets --exclude .git --exclude '*__pycache__*' ."
zst "$STG/code/finrepo.tar.zst" "$FIN" "--exclude .git --exclude '*__pycache__*' ."

echo "=== data ==="
zst "$STG/data/dpo_data.tar.zst" "$H/work" dpo_data
zst "$STG/data/pool_pi05.tar.zst" "$H/work" pool_pi05
zst "$STG/data/pool_t3_scripted.tar.zst" "$H/work" "pool_t3_v5 pool_t3_v6 pool_t3_frypan"

echo "=== assets (9.4GB) ==="
zst "$STG/assets/libero_assets.tar.zst" "$LP/libero/libero" assets

echo "=== アップロード (小→大) ==="
up "$STG/code/kit.tar.zst" code/kit.tar.zst
up "$STG/code/libero_code.tar.zst" code/libero_code.tar.zst
up "$STG/code/finrepo.tar.zst" code/finrepo.tar.zst
up "$STG/data/dpo_data.tar.zst" data/dpo_data.tar.zst
up "$STG/data/pool_pi05.tar.zst" data/pool_pi05.tar.zst
up "$STG/data/pool_t3_scripted.tar.zst" data/pool_t3_scripted.tar.zst
up "$STG/assets/libero_assets.tar.zst" assets/libero_assets.tar.zst
echo "=== weights(soup 15GB, フォルダ直上げ) ==="
up "$H/finals_sub/model_weights" weights/soup
echo "=== 完了 ==="
echo "採取完了後: bash oft_gpu/pack_payload.sh rev"
