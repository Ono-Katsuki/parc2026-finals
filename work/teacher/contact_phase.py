"""10/04 R1 の Mac 走行記録(pool_mac_t12 / _rb / _deep + objpos)で、ロボットが原因の接触(非対象物が 1mm 超)を
段階(近づく / 掴む / 持ち上げ・運ぶ / 置く)× 系統 × カテゴリで数える。賢い先生の優先順位を決めるため。"""
import glob, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
POOLS = ["work/pool_mac_t12", "work/pool_mac_t12_rb", "work/pool_mac_t12_deep"]
def family(tid):
    if tid.split("_")[0] in ("KITCHEN", "LIVING", "STUDY"): return "libero_10"
    if "basket" in tid: return "object(籠)"
    if tid.startswith("pick_up_the_black_bowl"): return "spatial(ボウル→皿)"
    return "goal"
rows = []
for pool in POOLS:
    for f in sorted(glob.glob(f"{pool}_objpos/*.objpos.npz")):
        src = Path(pool) / Path(f).name.replace(".objpos.npz", ".npz")
        if not src.exists(): continue
        za = np.load(f, allow_pickle=True); ma = json.loads(str(za["meta"].item()))
        zs = np.load(src, allow_pickle=True); ms = json.loads(str(zs["meta"].item()))
        names, kinds = ma["objnames"], ma.get("objkinds", [])
        tgt = ma.get("target_obj"); ti = names.index(tgt) if tgt in names and kinds and kinds[names.index(tgt)] == "o" else None
        for i, e in enumerate(ma["episodes"]):
            se = ms["episodes"][i]
            if not e.get("ok") or se["success"]: continue
            row = {"fam": family(ms["task_id"]), "cat": ms["category"], "tid": ms["task_id"], "collided": se["collided"]}
            if not se["collided"]:
                row["phase"] = "時間切れ"; rows.append(row); continue
            tc = e.get("t_contact", -1)
            if tc is None or tc < 0: row["phase"] = "不明"; rows.append(row); continue
            P = za[f"objpos_{i}"].astype(np.float64); st = zs[f"state_{i}"]; a = zs[f"action_{i}"]
            ee = st[min(tc, len(st) - 1), :3]
            co = e.get("contact_obj"); ci = names.index(co) if co in names else None
            d_ee = float(np.linalg.norm(P[tc, ci] - ee)) if ci is not None else 9.0
            if d_ee > 0.15:
                row["phase"] = "ロボットから遠い(落下など)"; rows.append(row); continue
            g = a[:, 6]; ch = np.nonzero(g != g[0])[0]; t_close = int(ch[0]) if len(ch) else 10 ** 9
            # ★ 離した = 閉じた後に 5 step 以上開き続け、かつそれまでに対象を 1cm 以上持ち上げていた(閉じた直後の一瞬の開きは数えない)
            t_rel = 10 ** 9
            for t in range(t_close + 1, len(g) - 4):
                if (g[t:t + 5] == g[0]).all() and (ti is None or (P[t_close:t + 1, ti, 2] - P[0, ti, 2]).max() > 0.01):
                    t_rel = t; break
            lift = float(P[tc, ti, 2] - P[0, ti, 2]) if ti is not None else 0.0
            if tc < t_close - 3: ph = "近づく"
            elif tc >= t_rel - 2: ph = "置く・離す"
            elif lift < 0.01 and tc <= t_close + 12: ph = "掴む(降りる・閉じる)"
            elif lift >= 0.01: ph = "持ち上げ・運ぶ"
            else: ph = "掴み直し"
            d_obj = float(np.linalg.norm(P[tc, ci] - P[tc, ti])) if (ci is not None and ti is not None) else 9.0
            row.update(phase=ph, who=("手" if d_ee <= d_obj else "運んでいる物"), disp=se.get("max_disp", 0))
            rows.append(row)
print(f"失敗(ok のみ) {len(rows)} 本")
c = Counter(r["phase"] for r in rows)
for k, v in c.most_common(): print(f"  {k:24s} {v:5d}({100*v/len(rows):.0f}%)")
print("\n接触の段 × 系統(ロボットが原因の接触のみ)")
fams = ["spatial(ボウル→皿)", "object(籠)", "goal", "libero_10"]
phs = ["近づく", "掴む(降りる・閉じる)", "掴み直し", "持ち上げ・運ぶ", "置く・離す"]
print(" " * 26 + "".join(f"{f[:12]:>14s}" for f in fams))
for ph in phs:
    print(f"  {ph:24s}" + "".join(f"{sum(1 for r in rows if r['phase']==ph and r['fam']==f):14d}" for f in fams))
print("  " + f"{'時間切れ':24s}" + "".join(f"{sum(1 for r in rows if r['phase']=='時間切れ' and r['fam']==f):14d}" for f in fams))
rb = [r for r in rows if r["phase"] in phs]
print("\n当てたのは:", dict(Counter(r["who"] for r in rb)), " 小さい接触(≤5mm):", sum(1 for r in rb if (r.get("disp") or 0) <= 0.005), "/", len(rb))
print("カテゴリ別(ロボットが原因の接触):", dict(Counter(r["cat"][:10] for r in rb)))
