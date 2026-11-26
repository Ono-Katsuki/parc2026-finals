"""★ 11/18 Mac の描画の当て布(測定・データ生成専用。提出物には入れない)。
   Mac の GL は「影なし(castshadow=0)かつ下向きでない(dir の z >= 0)光源」があると画面全体を 0 で描く(LIBERO-plus の照明の変種の約 1/4)。
   その光源だけ castshadow を 1 にすると、頭の灯だけの明るさに戻る(records/2026-10-30/r3x.md 11/18 夕 7)。EGL(採点・box・Pod)では起きないので darwin だけで働く。
   使い方: import macfix; macfix.install()   (何度呼んでもよい。MACFIX=0 で切る)"""
import os, sys
def fix(sim):
    try:
        md = sim.model; n = 0
        for i in range(int(md.nlight)):
            if not md.light_castshadow[i] and md.light_dir[i][2] >= -1e-3: md.light_castshadow[i] = 1; n += 1
        return n
    except Exception: return 0
def install():
    if sys.platform != "darwin" or os.environ.get("MACFIX") == "0": return False
    from robosuite.environments.base import MujocoEnv as E
    if getattr(E, "_macfix", False): return True
    i0, r0 = E._initialize_sim, E.reset
    def _init(s, *a, **k): o = i0(s, *a, **k); fix(s.sim); return o
    def _reset(s, *a, **k): o = r0(s, *a, **k); (fix(s.sim) and s.sim.forward()); return o
    E._initialize_sim = _init; E.reset = _reset; E._macfix = True; return True
