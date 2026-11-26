#!/usr/bin/env python3
"""★ 11/20 Pod へ送る tar の中身の一覧を作る(Mac 側)。c7_all は全部、リプレイは 7 つの置き場から種 0 で N 枚(vlm_ft5.py の --replay と同じ選び方)、確かめは c7_ho・gt_u40・gt_view_ho を全部。
   画の使える数(掴む物が画面の内・置き先がカメラの前)も数える。出力: work/t3lite/pod7/files.txt(work/t3lite からの相対パス)
   usage: pk7.py [リプレイの枚数=4000]"""
import glob, json, random, sys, os, numpy as np
S = "work/t3lite"; N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
RP = sorted(x for d in "gt_view,gt_view2,gt_view3,gt_view_nz,gt_pool,gt_train,gt_cover".split(",") for x in glob.glob(f"{S}/{d}/*.npz")); random.Random(0).shuffle(RP); RP = RP[:N]
A = sorted(glob.glob(f"{S}/c7_all/*.npz")); ok = 0; noobj = 0; off = 0; back = 0; toff = 0; tasks = set()
for f in A:
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); P = m["pix_rowcol"]; D = m.get("pix_depth", {})
    if "obj" not in P or not m["obj_name"]: noobj += 1; continue
    if D.get("obj", 1) <= 0 or not (0 <= P["obj"][0] < 128 and 0 <= P["obj"][1] < 128): off += 1; continue
    if "tgt" in P and D.get("tgt", 1) <= 0: back += 1; continue
    if "tgt" in P and not (0 <= P["tgt"][0] < 128 and 0 <= P["tgt"][1] < 128): toff += 1
    ok += 1; tasks.add(m["task"])
EV = sorted(x for d in ("c7_ho", "gt_u40", "gt_view_ho") for x in glob.glob(f"{S}/{d}/*.npz"))
X = [f"{S}/ft22v_q08/adapter_config.json", f"{S}/ft22v_q08/adapter_model.safetensors"] + sorted(glob.glob(f"{S}/pod7/*.py")) + sorted(glob.glob(f"{S}/pod7/*.sh")) + [f"{S}/pod7/cams.json"]
open(f"{S}/pod7/files.txt", "w").write("\n".join(os.path.relpath(p, S) for p in A + RP + EV + X) + "\n")
by = {}
for p in RP: by[p.split("/")[-2]] = by.get(p.split("/")[-2], 0) + 1
print(f"c7_all {len(A)} 枚・使える {ok}(課題 {len(tasks)})・掴む物の欄なし {noobj}・物が画面の外 {off}・置き先がカメラの後ろ {back}・置き先が画面の外(端へ丸める){toff} | リプレイ {len(RP)} {by} | 確かめ {len(EV)} | 合計 {sum(os.path.getsize(p) for p in A + RP + EV + X) / 1e6:.0f}MB")
