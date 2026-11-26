# 10/07 HF に退避して Mac から消した R1 のプールを、対応表(work/hf_restore_map_20261006.json.gz)どおりに元の場所へ戻す。
#   使い方: venv/bin/python work/hf_restore_pools.py pool_mac_t12,pool_mac_t12_rb,...   (大きさで照合、済みは飛ばす)
import gzip, json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import hf_hub_download
W = Path.home() / "dev/PARC2026_pre/work"
want = set(sys.argv[1].split(","))
m = json.load(gzip.open(W / "hf_restore_map_20261006.json.gz", "rt"))
items = [(k, v) for k, v in m.items() if k.split("/")[0] in want]
tok = {"HF_DATA2_USER/parc2026-data2": (Path.home() / ".hf_token_data2").read_text().strip(), "HF_DATA_USER/parc2026-data": (Path.home() / ".hf_token_data").read_text().strip()}
tmp = W / "_hf_restore"
def one(it):
    rel, v = it
    dst = W / rel
    if dst.exists() and dst.stat().st_size == v["size"]:
        return "済み"
    for _ in range(3):
        try:
            p = hf_hub_download(v["repo"], v["path"], repo_type="dataset", token=tok[v["repo"]], local_dir=str(tmp / v["repo"].replace("/", "__")))
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.move(p, dst)
            return "戻した" if dst.stat().st_size == v["size"] else "★大きさ違い"
        except Exception as e:
            err = type(e).__name__
    return "★失敗 " + err
from collections import Counter
c = Counter()
with ThreadPoolExecutor(8) as ex:
    for i, r in enumerate(ex.map(one, items), 1):
        c[r.split(" ")[0]] += 1
        if i % 500 == 0: print(i, "/", len(items), dict(c), flush=True)
print("完了", len(items), dict(c), flush=True)
shutil.rmtree(tmp, ignore_errors=True)
