#!/usr/bin/env python
"""★ 10/04 物の位置の注釈(annotate_replay の <stem>.objpos.npz)の品質点検。ユーザーの指示
数えるもの: 再生の一致率(成功のうち再生対象の分母で)・不一致の手先誤差の大きさ・注釈の長さと行動列の長さの差(学習側は短い方に切る)・
ラベルの筋(閉じた瞬間に対象が手先の近く / 最後に対象が行き先の近く / 値が有限で作業空間内)。カテゴリ別・基タスク別。
  ./venv/bin/python work/teacher/objpos_quality.py work/pool_mac_t12_pi_objpos:work/pool_mac_t12_pi [...] --out /tmp/objpos_quality.json
"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def first_close(act, k=5):
    """最初に開いた後の、k step 続く閉じ(π は開始直後に閉じの値を出すことがあるので先頭の閉じは数えない)"""
    g = act[:, 6] > 0
    op = np.nonzero(~g)[0]
    for t in range(int(op[0]) if len(op) else len(g), len(g) - k + 1):
        if g[t:t + k].all():
            return t
    return -1


def main():
    pairs = [a.split(":") for a in sys.argv[1:] if ":" in a]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "/tmp/objpos_quality.json"
    R = {}
    for sc_dir, src_dir in pairs:
        st = Counter(); bycat = defaultdict(Counter); bybase = defaultdict(Counter)
        ng_err, len_gap, d_grasp, d_end, moved, bad_val = [], [], [], [], [], 0
        no_tgt = Counter(); worst_grasp = []
        for sc in sorted(Path(sc_dir).glob("*.objpos.npz")):
            try:
                z = np.load(sc, allow_pickle=True); m = json.loads(str(z["meta"]))
                src = Path(src_dir) / m["src_file"]; d = np.load(src, allow_pickle=True)
                sm = json.loads(str(d["meta"].item() if d["meta"].shape == () else d["meta"]))
            except Exception as ex:
                st["読めない"] += 1; continue
            cat = sm.get("category", "?"); base = re.sub(r"_\d+$", "", m["task_id"])[:60]
            names = m["objnames"]; ti = names.index(m["target_obj"]) if m.get("target_obj") in names else -1
            di = names.index(m["dest_obj"]) if m.get("dest_obj") in names else -1
            for i, e in enumerate(m["episodes"]):
                se = sm["episodes"][i] if i < len(sm["episodes"]) else {}
                if not e.get("skip") and not se.get("success"):   # 学習に入るのは成功だけ(失敗の注釈は使われない)
                    st["失敗(注釈はあるが学習で使わない)"] += 1; continue
                if e.get("skip"):
                    k = "失敗(飛ばした)" if "失敗" in e["skip"] else "ris/kick(飛ばした)"
                    st[k] += 1; continue
                if e.get("ee_err") is None:
                    st["再生なし"] += 1; continue
                ok = bool(e.get("ok")); k = "一致" if ok else "不一致"
                st[k] += 1; bycat[cat][k] += 1; bybase[base][k] += 1
                if not ok:
                    ng_err.append(e["ee_err"] * 1000); continue
                op = np.asarray(z[f"objpos_{i}"], np.float32); act = np.asarray(d[f"action_{i}"], np.float32)
                stt = np.asarray(d[f"state_{i}"], np.float32)
                len_gap.append(len(act) - len(op))
                if not np.isfinite(op).all() or np.abs(op[..., :2]).max() > 2 or op[..., 2].min() < 0.2 or op[..., 2].max() > 2.5:
                    bad_val += 1
                if ti < 0:
                    no_tgt[base] += 1; continue
                tc = first_close(act)
                if tc >= 0 and tc < len(op):
                    dg = float(np.linalg.norm(op[tc, ti] - stt[tc, :3])) * 100; d_grasp.append(dg)
                    if dg > 12: worst_grasp.append((round(dg, 1), sc.name[:70], i, names[ti]))
                mv = float(np.linalg.norm(op[:, ti] - op[0, ti], axis=1).max()) * 100; moved.append(mv)
                if di >= 0:
                    d_end.append(float(np.linalg.norm(op[-1, ti, :2] - op[-1, di, :2])) * 100)
        q = lambda v: [round(float(x), 2) for x in np.percentile(v, [10, 50, 90, 99])] if len(v) else None
        rep = {"status": dict(st), "一致率(再生した成功のうち)": round(st["一致"] / max(st["一致"] + st["不一致"], 1), 3),
               "不一致の手先誤差mm p10/50/90/99": q(ng_err),
               "不一致の誤差の帯": dict(Counter("<2mm" if x < 2 else "<5mm" if x < 5 else "<1cm" if x < 10 else "<5cm" if x < 50 else ">=5cm" for x in ng_err)),
               "注釈が行動列より短い本": sum(1 for g in len_gap if g > 0), "短い分の step p50/max": [int(np.median([g for g in len_gap if g > 0])) if any(g > 0 for g in len_gap) else 0, int(max(len_gap)) if len_gap else 0],
               "値が範囲外の本": bad_val, "閉じた瞬間の手先-対象 cm p10/50/90/99": q(d_grasp), "閉じた瞬間に12cm超": len(worst_grasp),
               "対象の最大移動 cm p10/50/90": q(moved)[:3] if moved else None, "最後の対象-行き先 xy cm p10/50/90/99": q(d_end),
               "対象が無いタスク(本数)": dict(no_tgt.most_common(8)),
               "カテゴリ別 一致/不一致": {c: [v["一致"], v["不一致"]] for c, v in bycat.items()},
               "一致率が低い基タスク": sorted([(round(v["一致"] / max(v["一致"] + v["不一致"], 1), 2), v["一致"] + v["不一致"], b) for b, v in bybase.items() if v["一致"] + v["不一致"] >= 8])[:10],
               "閉じた瞬間に遠い例": sorted(worst_grasp, reverse=True)[:6]}
        R[sc_dir] = rep
        print(f"=== {sc_dir}", flush=True)
        for k, v in rep.items():
            print(f"  {k}: {v}", flush=True)
    Path(out).write_text(json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
