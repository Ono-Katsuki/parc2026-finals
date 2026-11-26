#!/bin/bash
# ★ 11/02 夜 Mac で T2 を測るための土台: HF の T2 候補 80k の zip(9.1GB)を落とし、policy(重み)と提出物の骨組み(重み以外)に分けて zip は消す。
#   ユーザーの指示。空き 23GB → 展開中 18GB・終わって 9GB 使用。
set -uo pipefail
cd ~/dev/PARC2026_pre/work/t2eval
echo "$(date -u +%H:%M:%S) dl start"
HF_TOKEN=$(tr -d '\n' < ~/.hf_token_models) ../../venv/bin/python - <<'PY' || { echo DL_FAIL; exit 1; }
from huggingface_hub import hf_hub_download
print(hf_hub_download("HF_MODELS_USER/parc2026-models", "pi/r3/r3t2m3/sub_t2_r3t2m3c80000_G.zip", repo_type="dataset", local_dir="dl"))
PY
Z=dl/pi/r3/r3t2m3/sub_t2_r3t2m3c80000_G.zip
echo "$(date -u +%H:%M:%S) sha"
sha=$(shasum -a 256 "$Z" | cut -c1-8); echo "sha $sha"; [ "$sha" = 4038015e ] || { echo BAD_SHA; exit 1; }
../../venv/bin/python - "$Z" <<'PY' || { echo EXTRACT_FAIL; exit 1; }
import sys, zipfile, os, shutil
z = zipfile.ZipFile(sys.argv[1])
mp = [n for n in z.namelist() if n.endswith("model_weights/policy/model.safetensors")]
assert len(mp) == 1, mp
pre = mp[0][: -len("model.safetensors")]
for d in ("policy_80k", "sub_template"):
    shutil.rmtree(d, ignore_errors=True)
n_pol = n_tpl = 0
for n in z.namelist():
    if n.endswith("/"):
        continue
    if n.startswith(pre):
        dst = "policy_80k/" + n[len(pre):]; n_pol += 1
    else:
        dst = "sub_template/" + n; n_tpl += 1
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with z.open(n) as s, open(dst, "wb") as d:
        shutil.copyfileobj(s, d, 1 << 24)
# 骨組みに policy の小さいファイル(重み以外)も残す(提出 zip を作り直すとき model.safetensors だけ差し替える)
os.makedirs("sub_template/" + pre, exist_ok=True)
for f in os.listdir("policy_80k"):
    if f != "model.safetensors":
        shutil.copy2("policy_80k/" + f, "sub_template/" + pre + f)
print("policy", sorted(os.listdir("policy_80k")), "template files", n_tpl, "prefix", pre)
PY
rm -f "$Z"
du -sh policy_80k sub_template
echo "$(date -u +%H:%M:%S) GET80K_DONE"
