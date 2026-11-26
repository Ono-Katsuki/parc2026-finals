#!/bin/zsh
# Pod のレグ(HF runs/pi_legs/pod_leg*/checkpoint)と Mac のレグ 1(bal_leg1)を Mac でまとめて評価し、提出 zip を作る(2026-09-12)。
#   1 タグずつ: HF から checkpoint を取得(10GB)→ eval_pi_ckpt.sh(公式 4×25 + ベンチ 34×2)→ make_t3pi_zip.sh → checkpoint を削除(HF に有り、台帳)
#   ディスク: 取得前に空き 22GB を要求。Downloads の zip は zip 側で最新 2 本に整理される想定(ここでも 3 本目以降を消す)。
#   使い方: nohup zsh work/eval_pod_legs.sh > work/eval_pod_legs.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
done_file=work/eval_pod_legs_done.txt; touch $done_file
while true; do
  # 候補: HF の pod_leg* + ローカルにある bal_leg*(Mac レグ)
  tags=$(./venv/bin/python - <<'PY'
from huggingface_hub import HfApi
import re
fs=HfApi().list_repo_files("katsukiono/parc2026-box", repo_type="dataset")
tags=sorted({m.group(1) for f in fs for m in [re.match(r"runs/pi_legs/(pod_leg\d+)/checkpoint/model\.safetensors$", f)] if m}, key=lambda t:int(t.replace("pod_leg","")))
print(" ".join(tags))
PY
)
  for d in work/sft_t3_bal_leg*/checkpoint(N) work/sft_t3_pod_leg*/checkpoint(N); do t=${d#work/sft_t3_}; t=${t%/checkpoint}; echo " $tags " | grep -q " $t " || tags="$tags $t"; done
  did=0
  for tag in ${=tags}; do
    grep -qx "$tag" $done_file && continue
    [ -f ~/Downloads/sub_t3pi_$tag.zip ] && [ -f work/eval_t3${tag}_official.json ] && { echo "$tag" >> $done_file; continue; }
    # 学習・評価中は待つ
    while pgrep -f "train_sft_pi05|eval_t3_policy[.]py|finals_pi/policy_server[.]py" > /dev/null; do sleep 120; done
    if [ ! -f work/sft_t3_$tag/checkpoint/model.safetensors ]; then
      free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -ge 22 ] || { say "★ 空き ${free}GB < 22GB。$tag の取得を見送り"; sleep 600; continue; }
      say "[$tag] HF から checkpoint 取得"
      ./venv/bin/python - "$tag" <<'PY' || { say "★ 取得失敗 $tag"; continue; }
import sys, os, shutil
from huggingface_hub import snapshot_download
tag=sys.argv[1]; ck=f"work/sft_t3_{tag}/checkpoint"; os.makedirs(ck, exist_ok=True)
p=snapshot_download("katsukiono/parc2026-box", repo_type="dataset", allow_patterns=[f"runs/pi_legs/{tag}/checkpoint/*"], local_dir="/tmp/hf_pi_legs")
src=os.path.join(p, "runs/pi_legs", tag, "checkpoint")
for f in os.listdir(src): shutil.move(os.path.join(src, f), os.path.join(ck, f))
print("fetched", sorted(os.listdir(ck)))
PY
    fi
    say "[$tag] 評価"
    zsh work/eval_pi_ckpt.sh "$tag" 1 2>&1 | grep -E "EVAL_PI_DONE|★" | tail -3
    say "[$tag] zip"
    zsh work/make_t3pi_zip.sh "$tag" 2>&1 | grep -E "T3PI_ZIP_DONE|★" | tail -2
    for old in $(ls -t ~/Downloads/sub_t3pi_*.zip 2>/dev/null | tail -n +3); do
      rm -f "$old" "$old.sha256"; echo "$(date '+%Y-%m-%d %H:%M') rm $old (提出 zip の旧レグ。HF の checkpoint から再生成可)" >> ~/deletion_ledger.txt
    done
    if [ -f work/eval_t3${tag}_official.json ] && [ -f ~/Downloads/sub_t3pi_$tag.zip ]; then
      case $tag in bal_leg*|pod_leg4) ./venv/bin/python - "$tag" <<'PY2' || say "★ HF 退避失敗 $tag(zip が実体)"
import sys, glob
from huggingface_hub import HfApi
tag=sys.argv[1]; api=HfApi(); rid="katsukiono/parc2026-box"
api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=f"work/sft_t3_{tag}/checkpoint", path_in_repo=f"runs/pi_legs/{tag}/checkpoint")
for f in glob.glob(f"work/eval_t3{tag}_*.json")+glob.glob(f"work/eval_t3{tag}_*.log")+[f"work/chain_{tag}.log"]:
    try: api.upload_file(path_or_fileobj=f, path_in_repo=f"runs/pi_legs/{tag}/"+f.split("/")[-1], repo_id=rid, repo_type="dataset")
    except Exception as e: print("skip", f, e)
print("HF_UP_OK", tag)
PY2
;; esac
      sha=$(shasum -a 256 work/sft_t3_$tag/checkpoint/model.safetensors | cut -c1-16)
      rm -rf work/sft_t3_$tag/checkpoint work/sft_t3_$tag/trained_params.partial.pt
      echo "$(date '+%Y-%m-%d %H:%M') rm work/sft_t3_$tag/checkpoint (+partial、約 10GB。π レグ $tag、sha $sha。HF runs/pi_legs/$tag/checkpoint に退避済み(Mac レグは HF 未退避なら zip が実体))" >> ~/deletion_ledger.txt
      echo "$tag" >> $done_file; did=1
    fi
  done
  [ "$did" = 0 ] && sleep 600
done
