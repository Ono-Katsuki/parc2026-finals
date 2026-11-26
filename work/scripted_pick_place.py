#!/usr/bin/env python3
"""特権情報（シミュレータの物体姿勢）を使う手続き的な pick-and-place。

**教師データの生成専用。**提出モデルには一切組み込まない。
規約 p.27「シミュレータ，teleoperation，scripted policy，データ拡張，生成モデル等を
用いたデータ生成を認めます」に基づく。禁止されているのは提出モデルへの
手続き的プランナーの組み込みであって、データ生成ではない。

## なぜ要るか
Track3（逆方向タスク）は全モデルが 0.000 で、ロールアウトから成功例を拾う
rejection sampling が空回りする。**モデルの成功率が 0 でも作れる**唯一の道。

## 制御
行動は EE の差分（OSC_POSE, 7次元 [dx,dy,dz,droll,dpitch,dyaw,grip]）。
目標との差に比例ゲインを掛けて出す。回転は触らない（把持は上からの垂直把持）。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

# 位置ゲインと 1 ステップの上限（OSC_POSE は概ね [-1,1] で ±数 cm）
# ★★ ゲイン。KP=12 だと **誤差 8.3cm 超で即 ±1 に飽和**し、行動分布が
#   「ほぼゼロか全開か」の二値になる（実測: 中央値|a|=0.011 / 飽和率 6.4%、
#   既存の人手収集プールは 中央値 0.052 / 飽和率 0%）。
#   この分布は模倣が成立せず、**学習データそのものを再現できない**
#   （学習に使った観測での平均絶対誤差 0.278 > 行動の平均絶対値 0.160。
#   飽和区間の予測がほぼゼロになる＝平均への回帰）。
#   飽和区間は腕を物体まで運ぶ移送区間なので、そこが潰れると何も起きない。
KP = float(__import__("os").environ.get("PARC_KP", "12.0"))
# 一定速度制御のパラメータ。SPEED は 1 ステップの行動の大きさ、
# SLOW はここから減速を始める距離。既存プールの |a| 中央値 0.052 に寄せる。
SPEED = float(__import__("os").environ.get("PARC_SPEED", "0.35"))
# ★★ 手首回転の 1 ステップ上限。ベースの action 統計は yaw の σ=0.078 で、
#   人手プールの |z| は最大 5.0（＝|a| 約 0.39）。
#   従来の `clip(2.0*誤差, ±1)` は **1 指令で 12.8σ** に達し、
#   全ステップの 11.95% が 5σ 超だった（人手プールは 0.00%）。
#   損失は正規化空間で取るので 12.9σ の誤差は二乗で約166、並進の約1を圧倒し、
#   **勾配が回転次元に独占されて並進が学習されない**。
ROT_CAP = float(__import__("os").environ.get("PARC_ROT_CAP", "0.30"))
ROT_KP = float(__import__("os").environ.get("PARC_ROT_KP", "0.6"))
ROT_FIRST = __import__("os").environ.get("PARC_ROT_FIRST", "1") != "0"
# ★ 把持相でグリッパを閉じ切るまでの step 数。実測で失敗の 48% が
#   「掴んだが持ち上がらない(20%)」＋「運搬中に落とした(28%)」＝**握りの問題**。
HOLD = int(__import__("os").environ.get("PARC_HOLD", "8"))
LIFT_H_ON = __import__("os").environ.get("PARC_LIFT_H", "0") == "1"
SLOW = float(__import__("os").environ.get("PARC_SLOW", "0.06"))
CLIP = float(__import__("os").environ.get("PARC_CLIP", "1.0"))
GRIP_OPEN, GRIP_CLOSE = -1.0, 1.0

# ★★ 把持オフセット（実測）。成功した順方向デモ 21 本の「運搬中」の
#   EE→物体 相対ベクトルの中央値。IQR は 1cm 未満で非常に安定していた。
#     obj - ee = [-0.0151, +0.0490, -0.0399]
#   つまり掴めている状態では **物体は EE 原点の 4.0cm 下**にある。
#   狙う EE 位置 = 物体 - この値。
#   ★ 推測で 0.5cm 上を狙っていたときは EE が物体に押し付けられて進めず、
#     3.7cm 上で停滞したまま相の上限に達し、空のグリッパで運搬相へ入っていた。
GRASP_REL = np.array([-0.0151, 0.0490, -0.0399])

# ★★ 物体ごとの実測オフセット（work/grasp_offsets.json）。
#   全体中央値 4.0cm では **背の高い物体が掴めない**（実測）:
#     butter 0.3cm / cream_cheese 0.1cm  ← 薄い箱。ほぼ EE 原点
#     porcelain_mug 8.8cm / wine_bottle 9.1cm / black_book 10.7cm
#   物体の高さをそのまま反映しており、5〜7cm ずれていた型は 0% だった。
_TABLE_PATH = Path(__file__).resolve().parent / "grasp_offsets.json"
try:
    _PER_OBJ = {k: np.asarray(v) for k, v in json.loads(_TABLE_PATH.read_text()).items()}
except Exception:
    _PER_OBJ = {}


def grasp_offset_for(obj_name: str) -> np.ndarray:
    """物体名で引く。無ければ全体中央値にフォールバック。"""
    if obj_name in _PER_OBJ:
        return _PER_OBJ[obj_name]
    base = re.sub(r"_\d+$", "", obj_name)
    for k, v in _PER_OBJ.items():
        if re.sub(r"_\d+$", "", k) == base:
            return v
    return GRASP_REL


class Phase:
    ALIGN = "手首合わせ"
    APPROACH_ABOVE = "上空へ"
    DESCEND = "降下"
    GRASP = "把持"
    LIFT = "持ち上げ"
    MOVE_ABOVE_TARGET = "目標上空へ"
    PLACE = "設置"
    RELEASE = "解放"
    DONE = "完了"


class ScriptedPickPlace:
    """物体を掴んで目標位置へ置く。

    obj_pos / target_pos はワールド座標（sim から取る）。
    """

    def __init__(self, above: float = 0.08, grasp_rel: np.ndarray | None = None,
                 place_dz: float = 0.02, tol: float = 0.012,
                 hold: int | None = None, max_phase_steps: int = 120,
                 budget: dict | None = None, xy_align: bool = False,
                 grasp_pose: dict | None = None, place_mode: str = "dz",
                 approach: str = "top", lift_h: float | None = None,
                 drag: float = 0.0):
        """xy_align=True: 水平は物体の真上に合わせ、高さだけ実測オフセットを使う。

        実測オフセットの水平成分（最大 5.3cm）は、順方向デモでグリッパが傾いて
        掴んでいたことの反映と考えられる。真下に降ろすだけの本方策でそれを使うと
        **物体の脇に降りる**。皿の上（平らで広い）なら問題ないが、コンロの上では
        五徳や縁に当たって降りられない（実測: 降下 91 step 中 81 step が停止）。
        """
        # ★★ grasp_pose を渡すと、把持姿勢を **明示的に** 指定する（推奨）。
        #   {"r": 半径 m, "theta": 方位 rad, "dz": 物体中心の何 m 上, "yaw": 手首角 rad}
        #   狙う EE 位置 = obj + [r cosθ, r sinθ, dz]、手首は初期姿勢から yaw だけ回す。
        #   ★ 実測: 順方向デモの「運搬中の相対姿勢」を再現しても掴めない
        #     （akita_black_bowl: 相対姿勢は一致するのに指間が 0.001 まで閉じ切る＝空掴み）。
        #     運搬中の統計は把持の瞬間の姿勢を含んでいない。シミュレータで直接探す。
        self.grasp_pose = grasp_pose
        # ★★ place_mode="contact": 「目標の何 cm 上で離すか」を当てにいかず、
        #   **物体が接地して止まったのを見てから**開く。
        #   衝突棄却は 16/16 が終盤（設置11・解放3・移送2、接近降下把持は 0）で、
        #   原因は机に戻すときに隣の物体へ当てる形。高すぎれば落として跳ね、
        #   低すぎればグリッパが押し込む。どちらも高さの当てずっぽうから来る。
        self.place_mode = place_mode
        # ★★ approach="side": **正面から水平に入って掴む**。
        #   二段棚の下段のように上に棚板がある区画は、真上から降ろす経路が
        #   物理的に塞がれている（実測: 36通り中35通りで降下残が6〜15cm、
        #   指の間に何も入らない）。格子を広げても解けない型で、
        #   接近の向きを変えるしかない。対象は bottom/back 系の置き場だけにする
        #   （全タスクに足すと 1 戦略ぶんの 300 step が 862 件全部にかかる）。
        self.approach = approach
        self.lift_h = lift_h
        self.drag = float(drag)
        self.above = above          # 物体の何 m 上を経由するか
        self.grasp_rel = np.asarray(GRASP_REL if grasp_rel is None else grasp_rel, dtype=float).copy()
        if xy_align:
            self.grasp_rel[0] = 0.0
            self.grasp_rel[1] = 0.0
        self.place_dz = place_dz    # 設置時に目標のどれだけ上で離すか
        self.tol = tol              # 到達とみなす距離
        self.hold = HOLD if hold is None else hold   # グリッパ開閉に与える step 数
        self.max_phase_steps = max_phase_steps
        # ★ 合計 300 step の予算を相ごとに配る（実測: 飽和時 約9mm/step）
        # ★ 実測レート: 接近(自由空間) 約11mm/step、**降下は約1.6mm/step と 7 倍遅い**。
        #   15cm 降下には 94 step 必要で予算 70 では届かず、3.3cm 高い位置で
        #   グリッパを閉じていた（rel の dz が狙いに 3.3cm 届かない）。
        #   → 経由高度を 8cm に下げ、降下に厚く予算を割く（合計 300）。
        # ★★ 予算は **必要な回転量に応じて** 配る。
        #   回転が要らない型に「手首合わせ」160step を与えるのは無駄で、
        #   その分だけ設置相が痩せて「運んだが置けない」が増える
        #   （実測: 予算を回転に振ったら把持の失敗 45%→24% だが設置の失敗 16%→42%）。
        #   実効回転角 0 なら合わせは数step で終わるので、余りを設置に回す。
        _rot = 0.0
        if grasp_pose is not None:
            import math as _m
            _y = float(grasp_pose.get("yaw", 0.0))
            _rot = abs((_y + _m.pi / 2) % _m.pi - _m.pi / 2)
        _align = 160 if _rot > 0.3 else 20
        _place = 90 if _rot > 0.3 else 150
        self.budget = budget or {
            # ★ 回転は上限 0.35（人手の範囲）に抑えると 90° に約143step 要る。
            #   接近相 80step では足りず、傾いたまま降りて掴めない（実測 4〜12%）。
            #   ゲインを上げても上限が効くので速くならない。時間を与えるしかない。
            Phase.ALIGN: _align, Phase.APPROACH_ABOVE: 50, Phase.DESCEND: 70, Phase.GRASP: max(10, HOLD + 4),
            Phase.LIFT: (65 if drag > 0 else 30), Phase.MOVE_ABOVE_TARGET: 60, Phase.PLACE: _place,
            Phase.RELEASE: 10,
        }
        self.reset()

    def reset(self):
        # ★★ 回転を先に済ませてから並進する（人のやり方に合わせる）。
        #   接近しながら回すと、回転が終わらないうちに次の相へ送られ、
        #   斜めのまま降りて掴めない。分離すれば小さい指令でも回りきる。
        #   採点式の rotation(回転経路長) も、一度で済ませる方が小さくなる。
        self.phase = Phase.ALIGN if (self.grasp_pose and ROT_FIRST) else Phase.APPROACH_ABOVE
        self._t = 0
        self._grip = GRIP_OPEN
        self._grasp_pos = None   # ★ 把持した瞬間の EE 位置（持ち上げの基準）
        self._carry = None       # ★ 持ち上げ後に実測する保持オフセット obj-ee
        self._yaw0 = None        # 初期の手首角（基準）
        self._transit_z = None   # ★ 移送中に下回らない高さ
        self._obj_z = None       # 直前の物体高さ（接地の検出用）
        self._still = 0          # 物体が止まっている連続ステップ数
        self._R_des = None       # 正面接近で狙う手首姿勢

    def _grasp_ee_target(self, obj: np.ndarray) -> np.ndarray:
        # ★ 正面接近では狙いが違う。表の dz は「物体中心の何 cm 上」で、
        #   真下から掴む前提の値。手首を倒した状態でそれを使うと
        #   **物体の上の空間**を掴む（実測: 22試行すべて移動 2mm）。
        #   横から掴むなら物体中心の手前を狙う。
        if self.approach == "side":
            return np.asarray(obj, np.float64) + np.array([-0.02, 0.0, 0.0])
        gp = self.grasp_pose
        if gp is None:
            return obj - self.grasp_rel
        r, th = float(gp.get("r", 0.0)), float(gp.get("theta", 0.0))
        return obj + np.array([r * np.cos(th), r * np.sin(th), float(gp.get("dz", 0.04))])

    def _dyaw(self, ee_quat) -> float:
        """手首を初期姿勢から yaw だけ回す（P 制御）。quat 未指定なら何もしない。"""
        gp = self.grasp_pose
        if gp is None or ee_quat is None:
            return 0.0
        q = np.asarray(ee_quat, np.float64)          # robosuite は xyzw
        x, y, z, w = q
        cur = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        if self._yaw0 is None:
            self._yaw0 = cur
        err = (self._yaw0 + float(gp.get("yaw", 0.0))) - cur
        # ★★ グリッパは対称なので yaw と yaw+π は同じ把持になる。
        #   初期の手首角に近い方を選べば **必要な回転量が半分以下**になる。
        #   従来は yaw=θ をそのまま使い、π で済むところを 3π/2 回していた。
        #   必要回転が減れば、人手の範囲（最大指令 0.373）の小さい指令でも
        #   接近相の予算内に回りきる。全開指令(12.8σ)を出さずに済む。
        err = (err + np.pi) % (2 * np.pi) - np.pi
        alt = (err + 2 * np.pi) % (2 * np.pi) - np.pi if err >= 0 else err
        cand = [err, err - np.pi if err > 0 else err + np.pi]
        err = min(cand, key=abs)
        return float(np.clip(ROT_KP * err, -ROT_CAP, ROT_CAP))

    @staticmethod
    def _quat_to_mat(q):
        x, y, z, w = np.asarray(q, np.float64)
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
            [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])

    def _drot_to(self, ee_quat, R_des) -> np.ndarray:
        """現在の手首姿勢から目標姿勢への回転を軸角で返す（P 制御）。

        ★ yaw しか動かさないと **グリッパは常に真下を向いたまま**で、
          水平に寄っても指は縦に閉じる。棚の中の物を横から掴むには
          手首を倒す必要がある（実測: 平行移動だけの正面接近は 0/22）。
        """
        if ee_quat is None:
            return np.zeros(3)
        R = self._quat_to_mat(ee_quat)
        Rerr = R_des @ R.T
        ang = np.arccos(np.clip((np.trace(Rerr) - 1) / 2, -1.0, 1.0))
        if ang < 1e-6:
            return np.zeros(3)
        ax = np.array([Rerr[2, 1] - Rerr[1, 2],
                       Rerr[0, 2] - Rerr[2, 0],
                       Rerr[1, 0] - Rerr[0, 1]]) / (2 * np.sin(ang))
        return np.clip(ROT_KP * ang * ax, -ROT_CAP, ROT_CAP)

    def _go(self, ee: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """★★ 比例制御(clip付き)をやめ、**一定の速さで向かい、近づいたら減速**する。

        比例制御は `a = clip(KP*誤差, ±1)` なので、誤差 1/KP を超えると即 ±1 に飽和し、
        それ以下では急速に 0 へ落ちる。結果として行動分布が二値的になり、
        **ベースの行動分布から外れて模倣が成立しない**（実測: 正規化後 |z| の
        中央値 0.17 / 最大 12.9。ベースの人手データは 中央値 0.46 / 最大 5.0）。
        ゲインを下げるだけだと分布は直るが 300 step で解けなくなる（KP=6→31%、KP=4→18%）。

        向きは保ったまま**大きさを SPEED に固定**し、目標の SLOW 半径内でだけ
        線形に落とす。移動の速さを保ちながら分布の裾と谷を同時に潰せる。
        """
        d = np.asarray(goal, np.float64) - np.asarray(ee, np.float64)
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return np.zeros(3)
        mag = SPEED * min(1.0, n / SLOW)
        return np.clip(d / n * mag, -CLIP, CLIP)

    def act(self, ee_pos: np.ndarray, obj_pos: np.ndarray,
            target_pos: np.ndarray, ee_quat=None) -> np.ndarray:
        """1 ステップ分の行動を返す。"""
        ee = np.asarray(ee_pos, np.float64)
        obj = np.asarray(obj_pos, np.float64)
        tgt = np.asarray(target_pos, np.float64)
        self._t += 1
        # 相ごとに詰まったら次へ送る（無限に粘らない）
        stuck = self._t > self.budget.get(self.phase, self.max_phase_steps)
        if self.drag > 0:
            if getattr(self, "_ee_hist", None) is not None and \
                    np.linalg.norm(ee - self._ee_hist) < 0.0008:
                self._stall = getattr(self, "_stall", 0) + 1
            else:
                self._stall = 0
            self._ee_hist = ee.copy()
            if self._stall >= 10 and self.phase in (
                    Phase.APPROACH_ABOVE, Phase.DESCEND, Phase.LIFT,
                    Phase.MOVE_ABOVE_TARGET):
                stuck = True

        def nxt(p):
            self.phase, self._t = p, 0

        if self.phase == Phase.ALIGN:
            dy = self._dyaw(ee_quat)
            if abs(dy) < 0.02 or stuck:
                nxt(Phase.APPROACH_ABOVE)
            return np.r_[0, 0, 0, 0, 0, dy, self._grip]

        if self.phase == Phase.APPROACH_ABOVE:
            if self.approach == "side":
                # 物体と同じ高さで、ロボット側（-x）に離れた位置へ回り込み、
                # **手首を倒して**グリッパを水平（+x 向き）にする
                gt = self._grasp_ee_target(obj)
                g = np.array([gt[0] - 0.18, gt[1], gt[2]])
                if self._R_des is None and ee_quat is not None:
                    # ★ 初期姿勢から world-y 軸まわりに -90° 倒す。
                    #   固定行列を目標にすると初期姿勢との差がちょうど 180° になり、
                    #   軸角の軸が定まらない（sin(π)=0 で 0 割り）。
                    Ry = np.array([[0.0, 0.0, -1.0],
                                   [0.0, 1.0, 0.0],
                                   [1.0, 0.0, 0.0]])
                    self._R_des = Ry @ self._quat_to_mat(ee_quat)
                dr = (self._drot_to(ee_quat, self._R_des)
                      if self._R_des is not None else np.zeros(3))
                if (np.linalg.norm(g - ee) < 0.03 and np.linalg.norm(dr) < 0.15) or stuck:
                    nxt(Phase.DESCEND)
                return np.r_[self._go(ee, g), dr, self._grip]
            g = self._grasp_ee_target(obj) + np.array([0, 0, self.above])
            dy = self._dyaw(ee_quat)
            # 手首を回し終えるまでは降下に進まない（回しながら降りると縁に当たる）
            if (np.linalg.norm(g - ee) < self.tol and abs(dy) < 0.02) or stuck:
                nxt(Phase.DESCEND)
            return np.r_[self._go(ee, g), 0, 0, dy, self._grip]

        if self.phase == Phase.DESCEND:
            if self.approach == "side":
                g = self._grasp_ee_target(obj)
                dr = (self._drot_to(ee_quat, self._R_des)
                      if self._R_des is not None else np.zeros(3))
                if np.linalg.norm(g - ee) < self.tol or stuck:
                    nxt(Phase.GRASP)
                return np.r_[self._go(ee, g), dr, self._grip]
            g = self._grasp_ee_target(obj)
            dy = self._dyaw(ee_quat)
            if np.linalg.norm(g - ee) < self.tol or stuck:
                nxt(Phase.GRASP)
            return np.r_[self._go(ee, g), 0, 0, dy, self._grip]

        if self.phase == Phase.GRASP:
            self._grip = GRIP_CLOSE
            if self._grasp_pos is None:
                self._grasp_pos = ee.copy()   # ★ ここを持ち上げの基準にする
            if self._t >= self.hold:
                nxt(Phase.LIFT)
            return np.r_[0, 0, 0, 0, 0, 0, self._grip]

        if self.phase == Phase.LIFT:
            # ★★ 容器の中から取り出す型は、**縁を抜けきる前に横移動すると引っかかる**。
            #   実測: 容器型 18型中17型がタスク成功 0/2、衝突棄却が 3%→11% に増えた。
            #   持ち上げ量を above(8cm) 固定にせず lift_h で指定できるようにする。
            # ★ 掴んでいる間、物体は EE と一緒に動くので「物体の N cm 上」は
            #   永久に到達しない（目標が逃げ続ける）。把持時の高さを基準に固定する。
            base = self._grasp_pos if self._grasp_pos is not None else ee
            # ★★ lift_h は **受け取るだけで使われていなかった**（死んだ引数）。
            #   容器型の「20cm 持ち上げ」は一度も効いていない状態で測っていた。
            _h = self.lift_h if (LIFT_H_ON and self.lift_h is not None) else self.above
            g = np.array([base[0], base[1], base[2] + _h])
            # ★ ぶら下げ運び（drag>0）: 棚天板の本は可動域の壁で深く掴めず、
            #   縁を浅くつまんで持ち上げると回転して抜ける（指間 0.031→0.001）。
            #   持ち上げずに**水平へ引いて**棚の縁から滑り落とし、指から
            #   ぶら下げてから運ぶ。運搬オフセットは LIFT 末尾の実測が拾う。
            if self.drag > 0:
                base_s = self._grasp_pos if self._grasp_pos is not None else ee
                if self._t < 35:
                    g = np.array([base_s[0] - self.drag, base_s[1], base_s[2]])
                    return np.r_[self._go(ee, g), 0, 0, 0, self._grip]
                g = np.array([base_s[0] - self.drag, base_s[1], base_s[2]])
            if self.approach == "side":
                # 棚から**まず水平に引き出してから**持ち上げる。
                # いきなり上げると棚板に当たる。
                base_s = self._grasp_pos if self._grasp_pos is not None else ee
                if self._t < 25:
                    g = np.array([base_s[0] - 0.22, base_s[1], base_s[2]])
                    return np.r_[self._go(ee, g), 0, 0, 0, self._grip]
            if (ee[2] > base[2] + _h * 0.8 or stuck
                    or (self.drag > 0 and self._t >= 38)):
                # ★★ 持ち上げ完了時に **実際に保持しているオフセット** を測る。
                #   運搬中の物体は obj = ee + carry で動くので、物体を目標へ置くには
                #   EE を tgt - carry へ運ぶ必要がある。ここを grasp_rel で代用すると
                #   両者の差だけ物体が手前で止まる（実測: 残距離の下限が 7.2cm =
                #   GRASP_REL のノルム 6.5cm とほぼ一致し、5cm 角の目標領域に入らない）。
                c = obj - ee
                self._carry = c if np.linalg.norm(c) < 0.15 else None
                self._transit_z = float(ee[2])
                nxt(Phase.MOVE_ABOVE_TARGET)
            return np.r_[self._go(ee, g), 0, 0, 0, self._grip]

        carry = self.grasp_rel if self._carry is None else self._carry

        if self.phase == Phase.MOVE_ABOVE_TARGET:
            g = tgt - carry + np.array([0, 0, self.above])
            # ★★ 移送中に持ち上げ高さを下回らない。戸棚の**上から**机へ下ろす型は
            #   目標が始点よりずっと低く、素直に直線で向かうと戸棚の前面を
            #   横切りながら降りて縁に当たる（実測: cabinet 型 1/51、移動 13cm で停止）。
            #   高いまま水平に移動し、目標の真上に来てから設置相で降ろす。
            if self._transit_z is not None:
                g[2] = max(g[2], self._transit_z)
            if np.linalg.norm((g - ee)[:2]) < self.tol or stuck:
                nxt(Phase.PLACE)
            return np.r_[self._go(ee, g), 0, 0, 0, self._grip]

        if self.phase == Phase.PLACE:
            if self.place_mode == "contact":
                # 目標の真上を保ったまま、接地するまで降ろし続ける
                g = np.array([tgt[0] - carry[0], tgt[1] - carry[1], ee[2] - 0.05])
                dz_obj = 9.9 if self._obj_z is None else abs(obj[2] - self._obj_z)
                self._obj_z = float(obj[2])
                self._still = self._still + 1 if dz_obj < 0.0005 else 0
                # 物体が 5 步止まっている＝接地。目標高さより上でも、
                # 何かの上に載っているなら押し込まない。
                if (self._still >= 5 and self._t > 8) or stuck:
                    nxt(Phase.RELEASE)
                return np.r_[self._go(ee, g), 0, 0, 0, self._grip]
            g = tgt - carry + np.array([0, 0, self.place_dz])
            if np.linalg.norm(g - ee) < self.tol or stuck:
                nxt(Phase.RELEASE)
            return np.r_[self._go(ee, g), 0, 0, 0, self._grip]

        if self.phase == Phase.RELEASE:
            self._grip = GRIP_OPEN
            if self._t >= self.hold:
                nxt(Phase.DONE)
            return np.r_[0, 0, 0, 0, 0, 0, self._grip]

        # DONE: 少し引き上げて静止
        return np.r_[0, 0, 0.2, 0, 0, 0, GRIP_OPEN]

    @property
    def finished(self) -> bool:
        return self.phase == Phase.DONE
