#!/usr/bin/env python3
"""★ 11/07 refd の npz の CRC を確かめ、壊れたものを refd/_bad へ移す。"""
import glob, os, shutil, zipfile
from multiprocessing import Pool
D = "work/t3lite/refd"
def chk(f):
    try: return f if zipfile.ZipFile(f).testzip() else None
    except Exception: return f
if __name__ == "__main__":
    fs = [f for d in "s1 s2 s3 b1 m1".split() for f in glob.glob(f"{D}/{d}/*.npz")]
    with Pool(3) as p: bad = [x for x in p.map(chk, fs, 16) if x]
    os.makedirs(f"{D}/_bad", exist_ok=True)
    for f in bad: shutil.move(f, f"{D}/_bad/" + f.split("/")[-2] + "_" + f.split("/")[-1])
    print("SCAN_DONE", len(fs), "壊れ", len(bad), [b[-70:] for b in bad])
