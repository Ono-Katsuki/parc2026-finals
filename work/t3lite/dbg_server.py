# ★ 11/11 測定専用: 提出サーバ(work/t3sub_q/policy_server.py)をそのまま読み込み、毎 step の「感じ取った位置」をファイルへ書く。提出物には触らない
import sys, os, json, argparse, numpy as np
sys.path.insert(0, os.getcwd())
import policy_server as PS, uvicorn
LOG = open(sys.argv[sys.argv.index("--dbg") + 1], "a")
class Dbg(PS.MyPolicy):
    def reset(self, instruction=""):
        super().reset(instruction); self._t = 0
    def _sense(self, o, prior):
        r0, r1, lf = super()._sense(o, prior); e = np.asarray(o["robot0_eef_pos"], float)
        LOG.write(json.dumps({"ins": self.ins, "t": self._t, "e": e.round(4).tolist(), "oh": (e + r0).round(4).tolist(), "ph": (e + r1).round(4).tolist(), "lf": round(lf, 3), "prior": np.round(prior, 4).tolist(), "w": round(float(o["robot0_gripper_qpos"][0]), 4), "bow": np.round(self.bow, 3).tolist()}) + "\n"); LOG.flush(); self._t += 1
        return r0, r1, lf
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int); ap.add_argument("--dbg"); a = ap.parse_args()
PS.set_policy(Dbg()); uvicorn.run(PS.app, host="127.0.0.1", port=a.port, log_level="warning")
