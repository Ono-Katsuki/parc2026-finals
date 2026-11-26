#!/usr/bin/env python3
"""★ 11/20 作り直した手本の配合が、元の配合(キットの ref = r3t1ms4 の MIX.md・BOOST.json・GROUPS.json・各群の SELECT.json)と
   同じ顔ぶれ・同じ倍率かを照合する(差は差し替えた本の中身だけ、を学習の前に確かめる)。
   ・選び出しの名前(dgte_t1rt など)は元の名前(dgte_t1sm4 など)に戻して比べる。置き場の絶対パスは消す。
   ・全部の JSON が一致・MIX.md は「## jerk」の節より前の数字の行が一致(jerk の中央値は手本の中身で変わるので比べない)。空白の数は無視。
   ・RT_MIXCHECK_SUBSET=1: 元の記録にある JSON だけ比べる(T2 の r3t2m4 は BOOST.json と MIX.md しか残っていない。GROUPS・SELECT は比べられないと表示する)。
   usage: rt_mixcheck.py <新しい配合の dir> <元の配合の記録の dir> [新しい名前=元の名前 ...](既定 dgte_t1rt=dgte_t1sm4 dgte_t2rt=dgte_t2sm2)   一致なら 0"""
import glob, json, os, re, sys


def main():
    a, b = sys.argv[1:3]
    ren = dict(x.split("=", 1) for x in sys.argv[3:]) or {"dgte_t1rt": "dgte_t1sm4", "dgte_t2rt": "dgte_t2sm2"}

    def norm(s):
        for k, v in ren.items(): s = s.replace(k, v)
        return re.sub(r"\s+", " ", re.sub(r"/[^\s\"']*/(r3gen|mix|t12demo)[^\s\"']*", "<p>", s)).strip()

    def js(d):
        return {os.path.relpath(f, d): norm(json.dumps(json.load(open(f)), sort_keys=True, ensure_ascii=False)) for f in glob.glob(d + "/**/*.json", recursive=True)}

    def head(d):
        out = []
        for l in open(f"{d}/MIX.md"):
            if l.startswith("## jerk"): break
            if re.search(r"\d", l): out.append(norm(l))
        return out
    ja, jb = js(a), js(b); ok = True
    if os.environ.get("RT_MIXCHECK_SUBSET") == "1":
        skip = sorted(set(ja) - set(jb)); assert jb, "元の記録に JSON が無い"
        print(f"  元の記録に無い JSON は比べない({len(skip)} 個: {skip[:4]})"); ja = {k: v for k, v in ja.items() if k in jb}
    if set(ja) != set(jb):
        print("  JSON の顔ぶれが違う:", sorted(set(ja) ^ set(jb))); ok = False
    for k in sorted(set(ja) & set(jb)):
        if ja[k] != jb[k]:
            print("  違う:", k, "(長さ", len(ja[k]), len(jb[k]), ")"); ok = False
    mx, my = head(a), head(b)
    if mx != my:
        print("  違う: MIX.md の本数の行", len(mx), len(my)); ok = False
        for x, y in zip(mx, my):
            if x != y:
                print("   新:", x[:150]); print("   元:", y[:150]); break
    print(f"  照合: JSON {len(ja)} 個・MIX.md {len(mx)} 行 → {'一致' if ok else '★ 不一致'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
