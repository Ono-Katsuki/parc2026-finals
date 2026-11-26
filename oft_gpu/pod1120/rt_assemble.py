#!/usr/bin/env python3
"""★ 11/20 作り直した手本(Mac で均した行動列 → Pod の EGL で開ループ再生した out)を、元の選び出し(dgte_t1sm4 など)の同じ名前へ差し替えた新しい選び出しを作る。
   採る = Pod の再生で 成功・衝突なし・300 step 未満・元より長くない・画像あり(枚数 = 状態の数)・最初の 1 枚の明るさが元の 0.7〜1.4 倍・最初の手先が元から 1cm 以内。
   それ以外は元の本のまま(閾値は緩めない: 外れたら元へ戻すだけ)。
   出力の dir は実ファイル(ハードリンク。別のファイルシステムなら複製)で、名前は元と同じ <作り手>__<元の名前>.npz(boost_select.py が名前から作り手を読む)。
   usage: rt_assemble.py <元の選び出し dir> <Pod の再生の out dir> <束の orig.json> <出力 dir> [--report <json>]   印 RT_ASSEMBLE_DONE"""
import argparse, collections, json, os, shutil, sys
from pathlib import Path

import numpy as np


def jpegs(buf):
    """collect_dpo.py の jpg(): 4 バイトの長さ + JPEG の並び。"""
    b = bytes(np.asarray(buf, np.uint8)); off = 0; out = []
    while off + 4 <= len(b):
        n = int.from_bytes(b[off:off + 4], "little"); out.append(b[off + 4:off + 4 + n]); off += 4 + n
    return out


def bright(j):
    import cv2
    im = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_GRAYSCALE)
    return float(im.mean()) if im is not None else float("nan")


def look(f):
    z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
    r = dict(tid=m["task_id"], ok=bool(e["success"]) and not bool(e["collided"]), steps=int(e.get("steps") or len(z["action_0"])), img="front_0" in z.files and "wrist_0" in z.files)
    r["nact"] = len(z["action_0"]); r["nst"] = len(z["state_0"]); r["p0"] = np.asarray(z["state_0"][0][:3], float)
    if r["img"]:
        fr = jpegs(z["front_0"]); wr = jpegs(z["wrist_0"]); r["nf"] = len(fr); r["nw"] = len(wr)
        r["b0"] = bright(fr[0]) if fr else float("nan"); r["bw0"] = bright(wr[0]) if wr else float("nan")
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("orig"); ap.add_argument("out"); ap.add_argument("back"); ap.add_argument("dst"); ap.add_argument("--report", default="")
    a = ap.parse_args(); O = Path(a.orig); D = Path(a.dst)
    back = json.load(open(a.back))   # {task_id: 元の名前}
    if D.exists() and any(D.iterdir()): sys.exit(f"★ {D} が空でない")
    D.mkdir(parents=True, exist_ok=True)

    def put(use, nm):
        try: os.link(use, D / nm)
        except OSError: shutil.copy2(use, D / nm)
    new = {}
    for f in sorted(Path(a.out).glob("*.npz")):
        tid = json.loads(str(np.load(f, allow_pickle=True)["meta"]))["task_id"]
        if tid in back: new[back[tid]] = f
    why = collections.Counter(); rep = []; n_new = 0; names = sorted(p.name for p in O.glob("*.npz"))
    for nm in names:
        src = O / nm; use = src; tag = "元のまま(束に無い)"
        if nm in back.values():
            tag = "Pod の再生が無い"
            if nm in new:
                try:
                    o = look(src); r = look(new[nm]); tag = ""
                except Exception as ex:   # 読めない本は元のまま
                    why[f"点検で例外 {type(ex).__name__}"] += 1; put(src, nm); continue
                if not r["ok"]: tag = "Pod の再生が失敗・衝突"
                elif r["steps"] >= 300: tag = "300 step 以上"
                elif r["steps"] > o["steps"]: tag = "元より長い"
                elif not r["img"] or r["nf"] != r["nst"] or r["nw"] != r["nst"] or r["nf"] < 20: tag = "画像が無い・枚数が合わない"
                elif not (0.7 <= r["b0"] / max(o["b0"], 1e-6) <= 1.4) or not (0.7 <= r["bw0"] / max(o["bw0"], 1e-6) <= 1.4): tag = "最初の 1 枚の明るさが元と違う"
                elif float(np.linalg.norm(r["p0"] - o["p0"])) > 0.01: tag = "最初の手先が元から 1cm 超"
                rep.append(dict(name=nm, tag=tag or "採る", steps_o=o["steps"], steps_n=r["steps"], b=r.get("b0", float("nan")) / max(o["b0"], 1e-6),
                                dp0=float(np.linalg.norm(r["p0"] - o["p0"]))))
                if not tag: use = new[nm]
        if use is not src: n_new += 1
        else: why[tag] += 1
        put(use, nm)
    tk = [x for x in rep if x["tag"] == "採る"]
    print(f"選び出し {len(names)} 本: 差し替え {n_new}・元のまま {len(names) - n_new}  内訳 {dict(why)}")
    if tk:
        so = np.array([x["steps_o"] for x in tk], float); sn = np.array([x["steps_n"] for x in tk], float)
        print(f"  差し替えた本の step 中央 元 {np.median(so):.0f} → 新 {np.median(sn):.0f}(比の中央 {np.median(sn / so):.3f})・明るさの比 {np.min([x['b'] for x in tk]):.2f}〜{np.max([x['b'] for x in tk]):.2f}"
              f"・最初の手先の差 最大 {1000 * max(x['dp0'] for x in tk):.1f}mm")
    if a.report: Path(a.report).write_text(json.dumps(dict(n=len(names), replaced=n_new, why=dict(why), rows=rep), ensure_ascii=False))
    if len(list(D.glob("*.npz"))) != len(names): sys.exit("★ 本数が合わない")
    print("RT_ASSEMBLE_DONE")


if __name__ == "__main__":
    main()
