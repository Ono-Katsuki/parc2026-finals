#!/bin/zsh
# 09/30 生成(fix_chain + fix_chain2)の後: 上げ直し → 照合 → 全数の読み込み点検 → マニフェスト → コミット → kit → 照合
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
grep -q "FIX2_DONE" work/logs/fix_chain2.log || { say "★ fix_chain2 が FIX2_DONE で終わっていない"; exit 1; }
up() {  # HF_DATA2_USER へ上げて名前の集合を照合
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$1" <<'PY'
import os, sys, glob
from huggingface_hub import HfApi
d = sys.argv[1]; name = os.path.basename(d); api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", allow_patterns=["*.npz"], commit_message=f"add {name}(09/30 取りこぼしの作り直しの残り)")
hf = {f.path.split("/")[-1]: f.size for f in api.list_repo_tree("HF_DATA2_USER/parc2026-data2", path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p): os.path.getsize(p) for p in glob.glob(f"{d}/*.npz")}
diff = [k for k in set(hf) | set(loc) if hf.get(k) != loc.get(k)]
print(f"{name}: HF_DATA2_USER {len(hf)} / 手元 {len(loc)} / 名前かサイズが違う {len(diff)}", flush=True)
raise SystemExit(0 if not diff else 1)
PY
}
for d in work/pool_l90_replay work/pool_hrep_lp work/pool_l90_ris work/pool_hrep_ris work/pool_hrep_ol work/pool_shift_lp; do
  up $d || { sleep 30; up $d; } || { say "★ ${d:t} の照合が合わない"; exit 1; }
done
say "全数の読み込み点検"
./venv/bin/python - <<'PY' || exit 1
import glob, json, zipfile, numpy as np, os, sys
bad = 0; n = 0
for p in ["pool_hrep_lp", "pool_l90_replay", "pool_l90_replay_ol", "pool_l90_ris", "pool_hrep_ris", "pool_shift_l90", "pool_shift_lp", "pool_hrep_ol", "pool_mac_t12", "pool_mac_t12_pi", "pool_mac_t12_rb", "pool_mac_t12_pi_rb"]:
    for f in glob.glob(f"work/{p}/*.npz"):
        n += 1
        try:
            names = set(zipfile.ZipFile(f).namelist()); m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
            for i, _ in enumerate(m["episodes"]):
                for k in ("front", "wrist", "state", "action"):
                    if f"{k}_{i}.npy" not in names: raise ValueError(f"{k}_{i} 無し")
        except Exception as e:
            bad += 1; print("★ 読めない", f, e)
print(f"読み込み点検 {n} ファイル / 読めない {bad}")
sys.exit(1 if bad else 0)
PY
say "マニフェスト"
./venv/bin/python work/make_r2_manifest.py || { say "★ マニフェストの作成に失敗"; exit 1; }
mid=$(./venv/bin/python -c "import json; print(json.load(open('work/evalcfg/r2_manifest.json'))['id'])")
git add work/evalcfg/r2_manifest.json && git commit -q -m "R2 マニフェスト $mid(取りこぼしの作り直し・LIBERO-90 の補充・抜けていた rp 3 プール)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- work/evalcfg/r2_manifest.json && say "コミット $(git log --oneline -1)"
HF_TOKEN=$(cat ~/.hf_token_main) bash oft_gpu/pack_payload.sh kit 2>&1 | grep -E "done|rror|l90x"
K=~/dev/parc_payload/code/kit.tar.zst
kid=$(zstd -dc $K | tar -xOf - work/evalcfg/r2_manifest.json | ./venv/bin/python -c "import json,sys; print(json.load(sys.stdin)['id'])")
zstd -dc $K | tar -xOf - oft_gpu/box_chain.sh > /tmp/kit_box_chain.sh; zstd -dc $K | tar -xOf - oft/oft_server.py > /tmp/kit_oft_server.py
for m in "train_progress()" "NOZIP=0" "r2eb_from.txt" "_assets_ok" "cmp -s"; do grep -qF "$m" /tmp/kit_box_chain.sh || { say "★ kit の box_chain.sh に $m が無い"; exit 1; }; done
grep -qF "unnorm_fallback" /tmp/kit_oft_server.py || { say "★ kit の oft_server.py に鍵の読み替えが無い"; exit 1; }
HF_TOKEN=$(cat ~/.hf_token_main) ./venv/bin/python - "$K" <<'PY' > /tmp/kit_sha.txt || { say "★ kit の sha の照合に失敗"; exit 1; }
import hashlib, sys
from huggingface_hub import HfApi
info = HfApi().get_paths_info("katsukiono/parc2026-box", ["code/kit.tar.zst"], repo_type="dataset")[0]
h = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
print(info.lfs.sha256[:12], h[:12]); sys.exit(0 if info.lfs.sha256 == h else 1)
PY
say "kit HF / 手元 $(cat /tmp/kit_sha.txt) / kit 内のマニフェスト $kid / 修正の印あり"
[ "$kid" = "$mid" ] || { say "★ kit 内のマニフェスト $kid が $mid と違う"; exit 1; }
say "FINALIZE_DONE マニフェスト $mid"
