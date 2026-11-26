"""★ 11/19 gt_view.py が居間の大半で 0 枚になる理由を見る: reset 後の sc.obj・o0・投影を印字。usage: gv_dbg.py <bddl の stem> ..."""
import sys, numpy as np
from pathlib import Path
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
from robosuite.utils.camera_utils import get_camera_transform_matrix as gcm, project_points_from_world_to_camera as proj
for st in _av[1:]:
    sc = M.Scene(Path("work/t3_train") / (st + ".bddl"))
    for ep in range(3):
        try: sc.reset(ep)
        except BaseException as e: print(st[:50], ep, "reset 失敗", type(e).__name__, str(e)[:100]); continue
        z = None if sc.o0 is None else np.round(np.asarray(sc.o0), 3).tolist(); pix = None
        if sc.obj and sc.o0 is not None:
            o = sc.env.env._get_observations(force_update=True); im = np.asarray(o["agentview_image"]); h, w = im.shape[:2]
            pix = proj(np.asarray(sc.o0, np.float64)[None], gcm(sc.env.sim, "agentview", h, w), h, w)[0].tolist(); pix = (pix, (h, w), round(float(im.mean()), 1))
        print(st[:50], ep, "obj", sc.obj, "o0", z, "pix", pix, flush=True)
    sc.env.close()
