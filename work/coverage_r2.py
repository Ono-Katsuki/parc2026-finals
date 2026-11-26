#!/usr/bin/env python3
"""(2026-09-30、ユーザーの指示) R2 の学習データの被覆: 基タスク × カテゴリで 0 本のマスを探す(make_mix の白リスト・物差し除外・OL 移動型の古い収集の除外を反映)。
マニフェストのファイル名 + 手元の作成中プール。ファイル単位(1 ファイルに成功が 0 のこともあるので、少ないマスは要注意)。"""
import json, re, glob, os, sys, collections, importlib.util
sys.path.insert(0, "work")
from replay_fast import base_of_name
spec = importlib.util.spec_from_file_location("mm", "oft_gpu/make_mix.py"); mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)
tc = json.load(open("work/evalcfg/tc.json")); tcl = json.load(open("work/evalcfg/tc_l90.json"))
cat = {t["name"]: t["category"] for L in tc.values() for t in L}
cat.update({t["name"]: t["category"] for L in tcl.values() for t in L})
lp_bases = sorted({json.loads(str(__import__("numpy").load(f, allow_pickle=True)["meta"]))["task_id"] for f in glob.glob("work/pool_human_lp40/*.npz")})
l90_bases = sorted({json.loads(str(__import__("numpy").load(f, allow_pickle=True)["meta"]))["task_id"] for f in glob.glob("work/pool_human_l90/*.npz")})
ALLB = sorted(lp_bases + l90_bases, key=len, reverse=True)
unsolv_lp = {l.strip() for l in open("work/evalcfg/unsolvable_base.txt") if l.strip()}
unsolv_90 = {l.strip() for l in open("work/evalcfg/l90_unsolvable_base.txt") if l.strip()}
names_sorted = sorted(cat, key=len, reverse=True)
KICK = {"pool_kick_camera": "Camera Viewpoints", "pool_kick_noise": "Sensor Noise", "pool_kick_objects": "Objects Layout",
        "pool_kick_ris": "Robot Initial States", "pool_kick_background": "Background Textures",
        "pool_rp_oft_objects": None, "pool_rp_pi_objects": None}
def parse(pool, fname):
    s = fname[:-4]
    s = re.sub(r"__s\d\.\d$", "", s)
    s = re.sub(r"_[0-9a-f]{8}_(camera|noise|objects2?|ris2?|background2?)_\d+$", "", s)
    s = re.sub(r"_{1,2}[0-9a-f]{8}$", "", s)
    tid = s if s in cat else (s + "_" if s + "_" in cat else None)
    if tid is None:   # 長い名前は切れている: 前方一致
        c = [n for n in names_sorted if n.startswith(s)]
        tid = c[0] if c else s
    base = next((b for b in ALLB if tid.startswith(b)), None) or base_of_name(tid)
    c = KICK.get(pool) or cat.get(tid)
    return tid, base, c
_META = {}
def info(pool, fname):
    """★ 09/30 手元にあるファイルは名前でなく meta の task_id / category で数える(ハッシュ付きの名前・__shift を名前から読めず
    「カテゴリ不明」に落として被覆を少なく見せていた)。手元に無い(HF_DATA_USER の)ファイルは従来どおり名前から。"""
    f = f"work/{pool}/{fname}"
    if not os.path.exists(f):
        return parse(pool, fname)
    if f not in _META:
        try:
            mt = json.loads(str(__import__("numpy").load(f, allow_pickle=True)["meta"]))
            _META[f] = (mt["task_id"], mt.get("category"))
        except Exception:
            _META[f] = None
    if _META[f] is None:
        return fname, None, None
    tid, c0 = _META[f]
    base = next((b for b in ALLB if tid.startswith(b)), None) or base_of_name(tid)
    return tid, base, KICK.get(pool) or c0 or cat.get(tid)
srcs_r2main = "pool_pi05 pool_oft pool_t2boost pool_hrep_lp pool_l90_replay pool_l90_replay_ol pool_mac_t12 pool_mac_t12_pi pool_fast_t12 pool_fast_struct pool_self_oft pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_ris pool_kick_background pool_rp_oft_objects pool_rp_pi_objects pool_mac_t12_rb pool_mac_t12_pi_rb pool_l90_ris pool_hrep_ris pool_shift_l90 pool_shift_lp pool_hrep_ol pool_rp_oft_camera pool_rp_oft_noise pool_rp_pi_noise".split()   # 09/30 最初の組(rb・任意プール・抜けていた rp 3 プール込み)
m = json.load(open("work/evalcfg/r2_manifest.json"))
files = collections.defaultdict(list)
for repo, v in m["repos"].items():
    for pool, pv in v["pools"].items():
        files[pool] = list(pv["files"])
for pool in srcs_r2main:   # ★ 09/30 手元にあるプールは手元の全ファイル(マニフェスト後に作ったものも数える)
    if os.path.isdir(f"work/{pool}"):
        files[pool] = sorted(os.path.basename(f) for f in glob.glob(f"work/{pool}/*.npz"))
cells = collections.defaultdict(lambda: collections.Counter())   # (dom, base) -> Counter(cat: files)
unk = collections.Counter()
for pool in srcs_r2main:
    for fn in files.get(pool, []):
        tid, base, c = info(pool, fn)
        if c is None:
            unk[pool] += 1; continue
        if tid in mm.RULER_IDS: continue
        if pool in mm.PRE_OL_FIX_POOLS and c == "Objects Layout" and mm._OL_MOVED.search(tid): continue
        if pool not in mm.CAT_SOURCES.get(c, ()): continue
        dom = "lp" if base in lp_bases else ("l90" if base in l90_bases else "?")
        cells[(dom, base)][c] += 1
print("カテゴリ不明のファイル:", dict(unk))
CATS7 = ["Background Textures", "Light Conditions", "Camera Viewpoints", "Sensor Noise", "Robot Initial States", "Objects Layout", "Language Instructions"]
json.dump({f"{d}|{b}": dict(c) for (d, b), c in cells.items()}, open("/tmp/coverage.json", "w"))
for dom, bases, unsolv in (("lp", lp_bases, unsolv_lp), ("l90", l90_bases, unsolv_90)):
    print(f"\n=== {dom}: 基タスク {len(bases)}(解けない/静止で壊れる {len(unsolv & set(bases))} は別枠)")
    for c in CATS7:
        zero = [b for b in bases if b not in unsolv and cells[(dom, b)][c] == 0]
        thin = [b for b in bases if b not in unsolv and 0 < cells[(dom, b)][c] < 3]
        print(f"  {c[:20]:20s} 0 本 {len(zero):3d}  1〜2 ファイル {len(thin):3d}")

print("\n=== 物体配置のデータが無いとした 12 基タスクの内訳(プール別ファイル数)")
stem2tid = {os.path.basename(f)[:-4]: json.loads(str(__import__("numpy").load(f, allow_pickle=True)["meta"]))["task_id"] for f in glob.glob("work/pool_human_lp40/*.npz")}
miss = [stem2tid[l.strip()] for l in open("work/evalcfg/lp_ol_missing_bases.txt") if l.strip()]
for b in miss:
    per = collections.Counter()
    for pool in srcs_r2main:
        for fn in files.get(pool, []):
            tid, base, c = info(pool, fn)
            if base == b and c == "Objects Layout" and pool in mm.CAT_SOURCES.get(c, ()) and tid not in mm.RULER_IDS:
                per[pool] += 1
    print(f"  {b[:60]:60s} {dict(per)}")

print("\n=== 0 本のマス(解ける基タスク、採点カテゴリのみ。Language は採点外)")
tcv = collections.defaultdict(lambda: collections.Counter())
for n, c in cat.items():
    b = next((x for x in ALLB if n.startswith(x)), None)
    if b: tcv[b][c] += 1
for dom, bases, unsolv in (("lp", lp_bases, unsolv_lp), ("l90", l90_bases, unsolv_90)):
    for c in CATS7[:6]:
        zero = [b for b in bases if b not in unsolv and cells[(dom, b)][c] == 0]
        for b in zero:
            print(f"  {dom:3s} {c[:14]:14s} {b[:72]:72s} tc の変種 {tcv[b][c]}")
# LIBERO-plus の OL 移動型の有無
mv = collections.Counter()
for pool in srcs_r2main:
    for fn in files.get(pool, []):
        tid, base, c = info(pool, fn)
        if c == "Objects Layout" and base in lp_bases and pool in mm.CAT_SOURCES[c] and not (pool in mm.PRE_OL_FIX_POOLS and mm._OL_MOVED.search(tid)):
            if mm._OL_MOVED.search(tid) or "_moved" in tid: mv[base] += 1
print(f"\nLIBERO-plus の物体配置 移動型があるのは {len(mv)} / {len([b for b in lp_bases if b not in unsolv_lp])} 基タスク")
