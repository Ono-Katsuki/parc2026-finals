import re, sys, numpy as np
V = lambda s: np.array([float(x) for x in s.split()])
ep = []; every = int(sys.argv[2]) if len(sys.argv) > 2 else 36
for l in open(sys.argv[1]):
    m = re.match(r"\s+t\s*(\d+) .*?物-手 \[([^\]]*)\] 本当 \[([^\]]*)\] 置-手 \[([^\]]*)\] 指 (\S+)/\S+ 持 (\d) 真置-物 \[([^\]]*)\]", l)
    if m: ep.append((int(m[1]), V(m[2]), V(m[3]), V(m[4]), float(m[5]), int(m[6]), V(m[7]))); continue
    if "成功 True" in l or "成功 False" in l:
        print(l[:62].strip(), "成功" if "成功 True" in l else "失敗")
        last = None
        for t, s, tr, pl, g, h, tp in ep:
            key = (h, g > .02)
            if key != last or t % every == 0:
                print("  t%3d 持%d 指%.0fmm 見た物-手 %s 本当 %s 見え誤差 %.1f | 真の置-物 %s" % (t, h, g * 1000, np.round(s).astype(int), np.round(tr).astype(int), np.linalg.norm(s - tr), np.round(tp).astype(int)))
            last = key
        ep = []
