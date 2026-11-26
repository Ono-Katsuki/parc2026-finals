#!/bin/bash
# ★ 11/02 R2 の本番に出した OFT の提出物 2 本を box で作り直して HF に保存する(ユーザーの指示)。
#   材料(公開ベース・R1 = f5rep 27k・r2t1sel 18k のアダプタ)は HF に残っているが、提出できる zip はどこにも無く、
#   box が今日で終わると 15GB の重みを焼く機械が無くなる。LoRA の焼きはビット再現しない(同じ材料・同じ手順で機能は同じ)。
#   T1 = R1(/work/model_r1base = 公開ベース + f5rep ckpt_27000)+ finals_gvss → katsukiono/parc2026-box の subs/r2final/
#   T2 = R1 + r2t1sel_s0/ckpt_18000(HF_MODELS_USER)を焼いたもの + finals_gvp1 → HF_MODELS_USER/parc2026-models の oft/r2final/
#   検査: make_sub_zip.sh(compile・_name_or_path・20GB 以下)+ validate_submission.py --static。記録 records/2026-10-30/r3x.md。
#   usage: setsid nohup bash ~/r3x/save_r2_oft_zips.sh >> ~/data/parc/save_r2_oft.log 2>&1 < /dev/null &
set -uo pipefail
ROOT=/work; KIT=$ROOT/kit; P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python; VENDOR=$KIT/finals_sub/vendor
MK=~/r3x/make_sub_zip.sh; [ -f "$MK" ] || MK=$KIT/oft_gpu/make_sub_zip.sh
VS=$KIT/validate_submission.py; [ -f ~/r3x/validate_submission.py ] && VS=~/r3x/validate_submission.py
say() { echo "$(date -u '+%m/%d %H:%M:%S') save_r2_oft: $*"; }
up() {  # up <zip> <repo> <トークンのファイル> <リポ内の置き場>
  HF_TOKEN=$(tr -d '\n' < "$3") "$PY" - "$1" "$2" "$4" <<'PY'
import sys
from huggingface_hub import HfApi
src, repo, dst = sys.argv[1:4]
HfApi().upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=repo, repo_type="dataset",
                    commit_message=f"R2 final OFT submission rebuilt on 11/02: {dst}")
print("HFUP_OK", repo, dst)
PY
}
check() {  # check <zip>
  ( cd "$ROOT" && "$PY" "$VS" "$1" --static 2>&1 | grep -a -E "バリデーション結果|ERROR|WARN" | head -5 )
}
[ -f "$ROOT/model_r1base/.complete" ] || { say "★ R1 の重み $ROOT/model_r1base が無い"; exit 1; }

# T1 = R1 + finals_gvss
Z1=$ROOT/sub_r2final_t1_r1_gvss.zip
if [ ! -s "$Z1.sha256" ]; then
  say "T1 を作る(R1 + finals_gvss)"
  SUB_SERVER=$KIT/finals_gvss/policy_server.py bash "$MK" "$ROOT/model_r1base" "$Z1" 2>&1 | tail -6 || true
fi
[ -s "$Z1.sha256" ] || { say "★ T1 の zip ができていない"; exit 1; }
say "T1 zip $(du -h "$Z1" | cut -f1) sha256 $(cut -c1-16 < "$Z1.sha256")"; check "$Z1"
up "$Z1" katsukiono/parc2026-box "$HOME/hf_token_main.txt" subs/r2final/sub_t1_r1_gvss.zip || { say "★ T1 の HF への保存に失敗"; exit 1; }

# T2 = R1 + r2t1sel 18k + finals_gvp1
A=$ROOT/adapters_dl/r2t1sel_s0_ckpt_18000; M=$ROOT/merged_r2t1sel18k
if [ ! -f "$A/adapter_model.safetensors" ]; then
  say "r2t1sel 18k のアダプタを取る"
  HF_TOKEN=$(tr -d '\n' < "$P/.hf_token_models") "$PY" - "$A" <<'PY' || { say "★ r2t1sel のアダプタを取れない"; exit 1; }
import os, sys, shutil
from huggingface_hub import snapshot_download
dst = sys.argv[1]; tmp = dst + ".dl"
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["adapters/r2t1sel_s0/ckpt_18000/*"], local_dir=tmp)
os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.move(f"{tmp}/adapters/r2t1sel_s0/ckpt_18000", dst); shutil.rmtree(tmp, ignore_errors=True)
print("ok", sorted(os.listdir(dst))[:8])
PY
  for _f in "$A"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$A/$(basename "$_f" | sed 's/__/--/')"; done
fi
if [ ! -f "$M/.complete" ]; then
  say "焼く(R1 + r2t1sel 18k)"
  rm -rf "$M"
  "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/model_r1base" --a "$A" --b "$A" --vendor "$VENDOR" --out "$M" > "$ROOT/merge_r2t1sel18k_save.log" 2>&1 \
    && touch "$M/.complete" || { rm -rf "$M"; say "★ 焼きに失敗($ROOT/merge_r2t1sel18k_save.log)"; exit 1; }
fi
Z2=$ROOT/sub_r2final_t2_r2t1sel18k_gvp1.zip
if [ ! -s "$Z2.sha256" ]; then
  say "T2 を作る(R1 + r2t1sel 18k + finals_gvp1)"
  SUB_SERVER=$KIT/finals_gvp1/policy_server.py bash "$MK" "$M" "$Z2" 2>&1 | tail -6 || true
fi
[ -s "$Z2.sha256" ] || { say "★ T2 の zip ができていない"; exit 1; }
say "T2 zip $(du -h "$Z2" | cut -f1) sha256 $(cut -c1-16 < "$Z2.sha256")"; check "$Z2"
up "$Z2" HF_MODELS_USER/parc2026-models "$P/.hf_token_models" oft/r2final/sub_t2_r2t1sel18k_gvp1.zip || { say "★ T2 の HF への保存に失敗"; exit 1; }
say "SAVE_R2_OFT_DONE"
