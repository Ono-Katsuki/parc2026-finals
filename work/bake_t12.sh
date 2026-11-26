#!/bin/zsh
# T1/T2(f5rep ckpt_27000)。空きを見て「焼く→ベース削除→zip→焼き込み削除」の順に
setopt errexit
cd ~/dev/PARC2026_pre
R=$PWD; V=$R/work/venv_oft/bin/python; OUT=$HOME/Downloads
say() { echo "$(date '+%m/%d %H:%M') $*" }
free() { df -g / | tail -1 | awk '{print $4"G"}' }
say "1) ベース取得 (空き $(free))"
[ -e $R/work/oft_base/config.json ] || "$V" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata",
                  local_dir=os.path.expanduser("~/dev/PARC2026_pre/work/oft_base"), max_workers=8)
print("BASE_OK", flush=True)
PY
say "2) 焼き込み (空き $(free))"
"$V" "$R/oft_gpu/soup_from_adapters.py" --base "$R/work/oft_base" \
  --a "$R/work/adapters/f5rep/ckpt_27000" --b "$R/work/adapters/f5rep/ckpt_27000" \
  --vendor "$R/finals_sub/vendor" --out "$R/work/m_t12" 2>&1 | tail -2
"$V" - "$R/work/m_t12/config.json" <<'PY'
import json, sys
p=sys.argv[1]; c=json.load(open(p)); v=str(c.get("_name_or_path",""))
if v.startswith("/") or "home" in v or "Users" in v or "workspace" in v:
    c["_name_or_path"]="openvla-oft"; json.dump(c, open(p,"w"), indent=2)
PY
say "3) ベースを消して zip の枠を作る"
rm -rf "$R/work/oft_base"
echo "$(date '+%Y-%m-%d %H:%M') rm work/oft_base (15GB、公開 OFT ベース。Sylvest/... から再取得可。T1/T2 zip の枠)" >> ~/deletion_ledger.txt
say "   空き $(free)"
say "4) zip"
ROOT=$R/work/kitroot VENV=$R/work/venv_oft bash "$R/oft_gpu/make_sub_zip.sh" "$R/work/m_t12" "$OUT/sub_t12_f5rep27000.zip" 2>&1 | tail -5
rm -rf "$R/work/m_t12"
say "T12_DONE 空き $(free)"
ls -la $OUT/*.zip | awk '{print int($5/1000000)" MB", $9}'
