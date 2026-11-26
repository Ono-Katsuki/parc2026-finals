# 先生の手本のもとになった R1 の失敗を「大づかみ(直せる)」と「数 mm(直せない)」に分ける(Mac で実行、評価の結果は使わない。box 版 /tmp/teacher_src_class.py と同じ判定)
# 特徴: 掴んだ step・掴んだ深さ(開始からの z)・持ち上げた高さ・掴んでいた step・最も下がった z。同じ基タスクの R1 の成功の中央値と MAD で外れ方を測る
import glob, json, os, re, sys, zipfile, collections, numpy as np
P = "work"
B = lambda t: re.sub(r"(_view_.*|_add_\d+.*|_moved_.*|_level\d+_sample\d+.*|_initstate_.*|_noise_.*|_light_.*|_table_\d+.*|_tb_\d+.*|_lan_.*|_language_.*)$", "", t)
def meta(f):
    with zipfile.ZipFile(f) as z: return json.loads(str(np.load(z.open("meta.npy"), allow_pickle=True)))
def feats(st):
    z = st[:, 2]; w = st[:, 7] - st[:, 8]; n = len(z)
    f = {"zmin": float(z.min() - z[0]), "steps": n}
    if n >= 30:
        dw = w[10:] - w[:-10]; tg = int(np.argmin(dw[5:])) + 15
        if w[tg] < 0.9 * w[:tg].max():
            rel = np.where(w[tg:] > w[tg] + 0.015)[0]; tr = tg + (int(rel[0]) if len(rel) else n - tg - 1)
            f.update(grasp=1, tg=tg, zg=float(z[tg] - z[0]), lift=float(z[tg:tr + 1].max() - z[tg]), hold=tr - tg)
            return f
    f["grasp"] = 0; return f
tmeta = [meta(f) for f in sorted(glob.glob("work/pool_teacher_sft/*.npz"))]
srcs = collections.Counter(tuple(m["src"]) for m in tmeta)
bases = {B(m["task_id"]) for m in tmeta}
succ = collections.defaultdict(list); fail = {}
for pool in ("pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_deep"):
    for f in sorted(glob.glob(f"{P}/{pool}/*.npz")):
        m = meta(f); b = B(m["task_id"])
        if b not in bases: continue
        need = [i for i, e in enumerate(m["episodes"]) if e["success"] or (pool, os.path.basename(f), i) in srcs]
        if not need: continue
        z = np.load(f, allow_pickle=True)
        for i in need:
            ft = feats(np.asarray(z[f"state_{i}"], np.float32))
            if m["episodes"][i]["success"]: succ[b].append(ft)
            else: fail[(pool, os.path.basename(f), i)] = (b, m["episodes"][i], ft)
FLOOR = {"tg": 5.0, "zg": 0.01, "lift": 0.02, "hold": 5.0, "zmin": 0.01}
stats = {}
for b, L in succ.items():
    g = [x for x in L if x.get("grasp")]; st = {"n": len(L), "grasp_frac": len(g) / max(1, len(L))}
    for k in FLOOR:
        v = np.array([x[k] for x in (g if k in ("tg", "zg", "lift", "hold") else L)], float)
        if len(v) >= 5:
            med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) * 1.4826
            st[k] = (med, max(mad, FLOOR[k]))
    stats[b] = st
cls = {}
for key, (b, ep, ft) in fail.items():
    st = stats.get(b)
    if not st or st["n"] < 10: cls[key] = ("unknown", None, b); continue
    if st["grasp_frac"] > 0.8 and not ft.get("grasp"):
        cls[key] = ("coarse", 99.0, b); continue
    ks = [k for k in FLOOR if k in st and k in ft]
    dev = max((abs(ft[k] - st[k][0]) / st[k][1] for k in ks), default=0.0)
    cls[key] = ("coarse" if dev >= 3 else ("fine" if dev < 2 else "unclear"), round(dev, 2), b)
tab = collections.defaultdict(lambda: collections.Counter())
for m in tmeta:
    c = cls.get(tuple(m["src"]), ("missing", None, B(m["task_id"])))
    tab[c[2]][c[0]] += 1
tot = collections.Counter(c[0] for c in cls.values())
dem = collections.Counter(cls.get(tuple(m["src"]), ("missing",))[0] for m in tmeta)
print(f"R1 の失敗(もと){len(cls)} 本: {dict(tot)} / 先生の手本 {len(tmeta)} 本: {dict(dem)}")
print("基タスク別の先生の手本(大づかみ / 中間 / 数 mm / 不明):")
for b, c in sorted(tab.items(), key=lambda x: -sum(x[1].values()))[:30]:
    print(f"  {c['coarse']:4d} / {c['unclear']:3d} / {c['fine']:4d} / {c['unknown'] + c['missing']:3d}  {b[:70]}")
json.dump({"|".join(map(str, k)): v for k, v in cls.items()}, open("work/teacher/teacher_src_class_mac.json", "w"))
json.dump({b: {k: v for k, v in s.items()} for b, s in stats.items()}, open("work/teacher/teacher_src_stats_mac.json", "w"))
print("保存 work/teacher/teacher_src_class_mac.json")
