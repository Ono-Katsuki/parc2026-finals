import glob, numpy as np
from libero.libero.envs import OffScreenRenderEnv
mx = 0; mx32 = 0; n = 0
for f in sorted(glob.glob("work/t3_u55/*.bddl"))[:40:13]:
    env = OffScreenRenderEnv(bddl_file_name=f, camera_heights=128, camera_widths=128); env.seed(0); o = env.reset(); rs = np.random.default_rng(0)
    for t in range(150):
        a = np.r_[rs.uniform(-1, 1, 6) * [1, 1, 1, .5, .5, .5], 1.0 if (t // 30) % 2 else -1.0]; o, _, d, _ = env.step(a)
        q = np.asarray(o["robot0_eef_quat"]); mx = max(mx, abs(float(np.linalg.norm(q.astype(np.float64))) - 1)); mx32 = max(mx32, abs(float(np.linalg.norm(q.astype(np.float32).astype(np.float64))) - 1)); n += 1
    env.close()
print("step", n, "quat の長さのずれ 最大", mx, "float32 に落とした場合", mx32, "dtype", q.dtype)
