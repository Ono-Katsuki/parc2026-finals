"""★ 11/06 see の問いと答え(学習と試験で同じ)。画像は 180° 回して S 角。"""
import re
from PIL import Image
S = 320
def imgs(d, i):
    return [Image.open(f"{d}/img/{i}_{c}.jpg").convert("RGB").transpose(Image.ROTATE_180).resize((S, S)) for c in "fw"]
def question(ins, eef, yaw, finger):
    return (f"Task: {ins}\nThe images are the front view and the wrist view. Hand at x {eef[0]:.3f} y {eef[1]:.3f} z {eef[2]:.3f} m, yaw {yaw:.0f} deg, fingers {finger * 100:.1f} cm.\n"
            "What does the gripper do next, and how must the hand move in cm?")
def answer(e):
    c = lambda v: " ".join(f"{x * 100:.1f}" for x in v)
    return f"{e['kind']} at {c(e['at'])} yaw {e['dyaw']:.0f} via {c(e['via'])} grip {e['grip']}"
PAT = re.compile(r"(close|open|done) at (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) yaw (-?[\d.]+) via (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) grip (close|open)")
def parse(s):
    m = PAT.search(s)
    if not m: return None
    v = m.groups(); f = [float(x) for x in v[1:8]]
    return dict(kind=v[0], at=[x / 100 for x in f[:3]], dyaw=f[3], via=[x / 100 for x in f[4:7]], grip=v[8])
# ★ 11/06 桁ごとの答えは最頻の桁に潰れた(3,000 例で誤差/距離 1.0、学習済みの例でも同じ)。SEE_FMT=bins: 軸ごとに 5cm 刻みの 1 語。
import os
if os.environ.get("SEE_FMT") == "bins":
    B = 0.05
    def answer(e):
        b = [max(-8, min(8, round(x / B))) for x in e["at"]]
        return f"{e['kind']} x{b[0]:+d} y{b[1]:+d} z{b[2]:+d} grip {e['grip']}"
    PAT2 = re.compile(r"(close|open|done) x([+-]\d+) y([+-]\d+) z([+-]\d+) grip (close|open)")
    def parse(s):
        m = PAT2.search(s)
        if not m: return None
        v = m.groups(); at = [int(x) * B for x in v[1:4]]
        return dict(kind=v[0], at=at, dyaw=0.0, via=at, grip=v[4])
