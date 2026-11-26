# 先生(本当の位置)を 1 課題走らせ、act がどの行で返したかを毎 step 記録する
import sys, os, glob
sys.argv = [sys.argv[0]] + sys.argv[1:]; task = sys.argv[1]; sys.argv = [sys.argv[0]]
sys.path.insert(0, "work/t3lite"); import mini_dagger as M, numpy as np
os.environ.setdefault("MUJOCO_GL", "glfw")
from compe.t3.register import _install_table_contact_guard; _install_table_contact_guard()
from pathlib import Path
bp = sorted(Path("work/t3lite/gtr_bddl").glob(task + "*.bddl"))[0]; sc = M.Scene(bp); sc.reset(0); T = M.Teacher(); L = []
code = M.Teacher.act.__code__
def tr(f, ev, arg):
    if f.f_code is code:
        if ev == "return": L.append(f.f_lineno)
        return tr
    return None
out = []
while sc.t < 160 and not sc.done:
    sys.settrace(tr); a = T.act(sc.eef(), sc.op(), sc.tgt, float(sc.o["robot0_gripper_qpos"][0]), sc.o0); sys.settrace(None)
    out.append(("C" if a[6] > 0 else "o", L[-1], round(float(sc.o["robot0_gripper_qpos"][0]), 4))); sc.step(a)
print(bp.stem[:70], "成功", sc.ok())
print("".join(c for c, _, _ in out))
for i in range(1, len(out)):
    if out[i][0] != out[i-1][0]: print(i, out[i-1], "->", out[i])
