#!/bin/zsh
# 10/04: π 自身の注釈(annot_pi_overnight.sh)が終わったら HF へ → マニフェストと kit を作り直す。最後に PI_FINISH_DONE(失敗は ★)。box の起動はそのあと
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
until grep -q "ANNOT_PI_DONE" work/logs/annot_pi_overnight.log 2>/dev/null; do sleep 120; done
say "注釈: $(grep -h ANNOT_DONE work/logs/annot_pool_mac_t12_pi*_?.log | tr '\n' ' ')"
for d in pool_mac_t12_pi_objpos pool_mac_t12_pi_rb_objpos; do
  n=$(ls work/$d 2>/dev/null | grep -c '\.objpos\.npz$'); say "$d: $n ファイル"
  [ "$n" -gt 0 ] || { say "★ $d が 0 ファイル"; exit 1; }
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" <<'PY' || { say "★ $d の HF 送付に失敗"; exit 1; }
import os, sys
from huggingface_hub import HfApi
d = sys.argv[1]
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", folder_path=f"work/{d}",
    path_in_repo=d, commit_message=f"{d}(10/04、π 自身の物の位置の注釈)")
print("UPLOAD_DONE", d)
PY
done
./venv/bin/python work/make_r2_manifest.py 2>&1 | grep -E "pool_mac_t12_pi|id|★" | tail -5
for d in pool_mac_t12_pi_objpos pool_mac_t12_pi_rb_objpos; do
  grep -q "\"$d\"" work/evalcfg/r2_manifest.json || { say "★ マニフェストに $d が入っていない"; exit 1; }
done
git add work/evalcfg/r2_manifest.json work/make_r2_manifest.py && git commit -q -m "マニフェスト: π 自身の物の位置の注釈を追加(pi_annot_finish.sh)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
HF_TOKEN=$(cat ~/.hf_token_main) bash oft_gpu/pack_payload.sh kit 2>&1 | tail -2
say "kit $(shasum -a 256 ~/dev/parc_payload/code/kit.tar.zst | cut -c1-12) / マニフェスト $(./venv/bin/python -c "import json; print(json.load(open('work/evalcfg/r2_manifest.json'))['id'])")"
say "PI_FINISH_DONE"
