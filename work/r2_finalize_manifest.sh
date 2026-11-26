#!/bin/zsh
# LIBERO-90 の追加再生(work/l90_replay_more.sh)が HF_DATA2_USER に上がったら、R2 のマニフェストを作り直して kit を上げ直す(2026-09-30)。
# box は kit の新しいマニフェストで r2_prep_data.sh を流し直す(変わっていないプールは移すだけ、取り直すのは pool_l90_replay だけ)。
#   nohup zsh work/r2_finalize_manifest.sh >> work/logs/r2_finalize_manifest.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
say "待機: LIBERO-90 の追加再生のアップロード(L90_MORE_UPLOADED)"
until grep -q "L90_MORE_UPLOADED" work/logs/l90_replay_more_chain.log 2>/dev/null; do sleep 120; done
# ★ チェーンはアップロード 3 回失敗でも L90_MORE_UPLOADED を書くので、HF_DATA2_USER と手元の本数が一致するかを先に見る
HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - <<'PY' || { say "★ HF_DATA2_USER の pool_l90_replay が手元と合わない → マニフェストは作らない"; exit 1; }
import glob, os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
hf = {f.path.split("/")[-1] for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo="pool_l90_replay", repo_type="dataset")
      if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob("work/pool_l90_replay/*.npz")}
print(f"pool_l90_replay: HF_DATA2_USER {len(hf)} / 手元 {len(loc)} / 手元だけ {len(loc - hf)} / HF_DATA2_USER だけ {len(hf - loc)}")
raise SystemExit(0 if hf == loc else 1)
PY
./venv/bin/python work/make_r2_manifest.py || { say "★ マニフェストの作成に失敗"; exit 1; }
mid=$(./venv/bin/python -c "import json; print(json.load(open('work/evalcfg/r2_manifest.json'))['id'])")
git add work/evalcfg/r2_manifest.json && git commit -q -m "R2 マニフェスト $mid(LIBERO-90 の追加再生を反映)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && say "コミット $(git log --oneline -1)"
HF_TOKEN=$(cat ~/.hf_token_main) bash oft_gpu/pack_payload.sh kit 2>&1 | grep -E "done|rror"
HF_TOKEN=$(cat ~/.hf_token_main) ./venv/bin/python - "$mid" <<'PY' || { say "★ kit の照合に失敗"; exit 1; }
import hashlib, os, sys, tarfile, subprocess, json, tempfile
from huggingface_hub import HfApi
info = HfApi().get_paths_info("katsukiono/parc2026-box", ["code/kit.tar.zst"], repo_type="dataset")[0]
p = os.path.expanduser("~/dev/parc_payload/code/kit.tar.zst")
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
with tempfile.TemporaryDirectory() as td:
    subprocess.run(f"zstd -dc {p} | tar -xf - -C {td} work/evalcfg/r2_manifest.json", shell=True, check=True)
    kid = json.load(open(f"{td}/work/evalcfg/r2_manifest.json"))["id"]
print(f"kit HF {info.lfs.sha256[:12]} / 手元 {h[:12]} / kit 内のマニフェスト {kid}")
raise SystemExit(0 if info.lfs.sha256 == h and kid == sys.argv[1] else 1)
PY
say "R2_MANIFEST_FINAL $mid(kit 上げ直し済み)"
