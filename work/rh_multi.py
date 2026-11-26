#!/usr/bin/env python3
"""順方向の成功デモを時間反転して再生し、**成立した分だけ**T3訓練データとして採取する。

F31-R(2026-08-28)で正しい反転(腕=負反転・グリッパ=反転列そのまま)の戻り率44%を確認。
2相構成: ①順方向を再生して物体を置き場へ → ②反転列を再生して戻す(この区間を記録)。
ゲート: 第1相done ∧ 戻り<5cm ∧ 非対象物の変位≤1mm(公式衝突定義) 。

    python work/reverse_harvest.py --pool work/pool_pi05 --shard 0/4 \
        --workdir /tmp/revh0 --out work/pool_t3_rev/s0
"""
from __future__ import annotations
import argparse, io, json, os, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))


def jpg(img):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(b, "JPEG", quality=85)
    return b.getvalue()



# ★ F41: 接近区間の生成。
#   実測(2026-08-30)で分かったこと:
#   - 評価は EE=[-0.208,-0.002,1.174](std 0.004) のホームから始まるが、反転デモは
#     0.754m 離れた「既に掴んだ状態」から始まる＝接近・把持がデータに存在しない
#   - ホーム姿勢と把持姿勢の角度差は中央値4.3°・最大13.7°(92%が10°未満)
#     → **位置制御だけで足りる**。手首回転を出さないので過去の12.9σの罠も踏まない
#   - OSC の定常速度は a=0.4→5.2mm/step、0.7→8.9、1.0→12.4。
#     教師デモの実速度は中央値5.9・75%点8.7・95%点12.6 mm/step
#     → 指令を [0.3, 0.95] に収めれば**教師と同じ速度分布**に収まる
def snap(obs):
    """★ obs は env.step が**同じ dict を使い回す**ため、参照を貯めると全フレームが
    最後の状態になる(実測: 記録した開始EEが 0.463m ずれた)。その場で写し取る。"""
    return (jpg(obs["agentview_image"]), jpg(obs["robot0_eye_in_hand_image"]),
            np.concatenate([np.asarray(obs["robot0_eef_pos"], np.float32),
                            np.asarray(obs["robot0_eef_quat"], np.float32),
                            np.asarray(obs["robot0_gripper_qpos"], np.float32)]))


def approach_template(fwd: np.ndarray):
    """順方向デモの接近区間から (回転+グリッパ) の列と、把持で閉じる区間を取り出す。

    ★ F41の敗因(2026-08-31実測): サーボが回転チャネルに 0.0 ちょうどを出し続け、
      **厳密に0のstepが31.5%**(教師プールと従来データは 0.0%)。点質量は平均も分散も
      壊さないので z化では見えないが、回転ヘッドが0に張り付いて把持直前で停止する。
      → ノイズを足すのではなく、**本物の列**(ベース分布・時間相関つき)を流用する。
    ★ 点質量は回転だけではなかった(2026-08-31 二次検査): 修正第1版でも
        **グリッパが厳密に -1.0 のstepが24.6%**(教師は最頻値でも0.5%)、
        **閉じる8stepの並進が厳密に0で5.5%**残っていた。同じ型の欠陥が別チャネルにいる。
      → 位置以外の全チャネル(回転3+グリッパ)を**実データから借りる**。閉じる区間も
        順方向の実際の閉じ動作をそのまま使う(並進の微調整も本物になる)。
    ★ 三次検査(2026-08-31 独立監査)でさらに判明: 並進は方向を単位ベクトル化して
      amp=clip(dist/0.06,0.30,0.95) を掛けていたため、**ノルムが 0.95 ちょうどのstepが
      接近区間の73〜76%(全体の19.6%)**。チャネル別の最頻値には出ない(x,y,z個別には
      点質量が無い)ので、**ノルムを見ないと検出できない**3つ目の点質量だった。
      → 大きさも実データから借り、サーボは**方向だけ**決める。
    """
    g = int(np.argmax(fwd[:, 6] > 0.5)) if (fwd[:, 6] > 0.5).any() else 0
    if g < 8:
        g = max(8, len(fwd) // 3)
    seg = np.asarray(fwd[:g, 3:7], np.float32)          # 接近区間の 回転3 + グリッパ
    mag = np.linalg.norm(np.asarray(fwd[:g, :3], np.float32), axis=1)   # 並進の大きさ
    # ★ 人手デモは先頭に「動き出す前の静止」を持つ(最長15step)。servo_actions は
    #   呼ばれるたび i_rot=0 から始まるので、接近で2回呼べば**その静止が2回移植される**。
    #   人手側では動作前なので無害だが、移植先では**接近中に15step凍る**教示になる。
    #   実測(独立監査): 接近区間の |t|==0 が 11.23%(人手の同区間は 3.56%)、
    #   ep6 では idx 0-14 と 40-54 に同じ15stepブロックが2つ入っていた。
    #   → 借用するのは「動いている区間」だけにする。
    _mv = int(np.argmax(mag > 0.02)) if (mag > 0.02).any() else 0
    if 0 < _mv < len(mag) - 2:
        seg, mag = seg[_mv:], mag[_mv:]
    close = np.asarray(fwd[g:g + 8], np.float32)        # 実際の閉じ動作(7次元)
    if len(close) < 8 and len(fwd) > 0:                 # 端で足りなければ最後を複製せず巻き戻す
        close = np.asarray(fwd[max(0, len(fwd) - 8):], np.float32)
    # ★ 順方向デモの「離して引く」区間。反転側の静定にそのまま使う(実データの減速が入る)。
    r = int(np.where(fwd[:, 6] > 0.5)[0][-1]) + 1 if (fwd[:, 6] > 0.5).any() else len(fwd)
    open_seg = np.asarray(fwd[r:], np.float32)
    return seg, mag, close, open_seg


# ★ 丸めは**ノルムでなくチャネル別**に。ノルムを定数で切ると、そのままノルムの点質量になる
#   (実測: 0.99 で切ったら |t|==0.99 が運搬区間の 13.2%。参照は 0.000%。0.95 の点質量を
#   0.99 に移し替えただけだった)。人手デモの実測包絡は **チャネル絶対値の最大 0.938 /
#   ノルムは 1.33 まで**で、チャネルは 1.0 に一度も届かない(180本中0本)。
#   ＝ rail棄却(チャネル≥1.0)の設計は正しく、丸める軸が間違っていた。
#   チャネル別に丸めればノルムは方向によって変わるので、点質量にならない。
_CH_CAP = 0.9375                    # 人手デモの実測包絡(=15/16。入力機器の量子化上限)


def _ch_cap(v):
    """★ **チャネルごとに独立にクリップ**する。最大chを基準にベクトルを一様スケールすると、
    支配chが厳密に ±0.9375 に張り付いて点質量になる(実測: y で 2.77%、参照 0.26% の10.6倍)。
    参照(人手デモ)は入力機器が軸ごとに 15/16 で飽和する作りなので、軸独立のクリップが忠実。
    """
    return np.clip(v, -_CH_CAP, _CH_CAP)


def servo_actions(env, obs, target, dim, max_steps, sink, tol=0.012, grip=-1.0,
                  rot=None, mag=None, mscale=1.0, rot_off=0):
    """target(3次元位置)へ P 制御で近づける。sink=(front,wrist,states,acts) に即時追記。

    rot を渡すとその回転列を**往復**で当てる(端で折り返すので継ぎ目が滑らかで、
    平均するとドリフトが打ち消される)。渡さないと回転0になり点質量を作る。
    """
    front, wrist, states, acts = sink
    # ★ 呼び出しごとに 0 に戻すと、接近で2回呼ぶだけで**同じ回転列が2回**入る
    #   (実測: 105本中76本=72%に5step以上の完全一致ブロックが2箇所、最長25step)。
    #   先頭の静止を落としても構造は残る(値が変わるだけ)。呼び出し間で継続させる。
    i_rot = int(rot_off)
    _n_step = 0
    for _ in range(max_steps):
        cur = np.asarray(obs["robot0_eef_pos"], np.float32)
        err = np.asarray(target, np.float32) - cur
        dist = float(np.linalg.norm(err))
        if dist < tol:
            return True, obs, i_rot
        a = np.zeros(dim, np.float32)
        if rot is not None and len(rot) >= 2:
            L = len(rot); j = i_rot % (2 * L - 2)
            k = j if j < L else 2 * L - 2 - j
            a[3:7] = rot[k]                # 回転3 + グリッパ(実データ)
            amp = float(mag[k] * mscale)   # 大きさも実データ(方向だけサーボが決める)
            i_rot += 1
        else:
            amp = float(np.clip(dist / 0.06, 0.30, 0.95))
            a[6] = grip
        # ★ 目標の手前で減速する。しないと「上空へ寄る」→「降下」の切替で並進が
        #   **1stepで反転**し、|Δ|>0.5 が 1.84%(人手 0.005% の370倍)・618/633本に出る。
        #   滑らかさは予選スコアの乗算項なので、教師自身が粗いと上限を張る。
        # ★ 減速(目標手前)と**立ち上がり(呼び出し直後)**の両方が要る。減速だけ入れても
        #   跳びは「1回目の最後」と「2回目の最初」の間に出る: 2回目は目標まで10cm
        #   離れた状態から全速で始まるため。実測で |Δ|>0.5 が 1.84% → 2.01% と悪化した。
        _ramp = min(1.0, dist / 0.05 + 0.15) * min(1.0, (_n_step + 1) / 6.0)
        amp = min(amp, dist / 0.010) * _ramp
        a[:3] = err / max(dist, 1e-6) * amp
        a[:3] = _ch_cap(a[:3])
        f_, w_, s_ = snap(obs)
        front.append(f_); wrist.append(w_); states.append(s_); acts.append(a)
        obs, _, _, _ = env.step(a)
        _n_step += 1
    return False, obs, i_rot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(R / "work/pool_pi05"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="", help="i/n")
    ap.add_argument("--workdir", default="", help="シャード専用 compe 置き場(並列時必須)")
    ap.add_argument("--out", default=str(R / "work/pool_t3_rev"))
    ap.add_argument("--back-th", type=float, default=0.05)
    # ★ 公式T3のゴール領域の半幅は 7.0/7.5/10.0/11.5/11.5cm(実測)。我々は元タスクの
    #   **初期配置領域**(半幅 1.0〜2.5cm)をそのままゴールに流用しており、面積で
    #   8〜132倍厳しかった。主催者は素のLIBERO 2.5cm を 10.0cm へ意図的に広げている。
    #   → 採取ゲートも公式相当まで広げる。狭いままだと「公式なら成功」を捨て続ける。
    ap.add_argument("--goal-half", type=float, default=0.07,
                    help="ゴール領域の半幅の下限[m]。公式の最小(7cm)に合わせる")
    ap.add_argument("--wp-stride", type=int, default=2,
                    help="反転EE軌跡の通過点の間引き幅")
    ap.add_argument("--wp-tol", type=float, default=0.025,
                    help="通過点に到達したとみなす距離[m]。小さいと足踏みして長くなる")
    ap.add_argument("--servo-transport", type=int, default=0,
                    help="1なら運搬区間も反転EE軌跡へのサーボで作る(逆再生をやめる)")
    ap.add_argument("--hold-until-zone", type=int, default=1,
                    help="1なら物体がゴールゾーンに入るまで掴み続けてから離す(閉ループ)")
    ap.add_argument("--sources", default="",
                    help="採取対象の npz 名(1行1件)。種類で層化したリストを渡す")
    ap.add_argument("--fb", type=float, default=0.0,
                    help="★反転再生への位置フィードバック係数。開ループ再生は状態のズレに"
                         "弱く、物体が2〜5cm外れてゴールゾーン(2〜5cm)に入らない。"
                         "第1相で記録したEE軌道へ引き戻す補正を実行行動に足し、"
                         "**実際に達成した行動をそのまま記録**する(偽ラベルにならない)")
    ap.add_argument("--settle", type=int, default=10,
                    help="第1相の後の静定step。★開ループ反転は第1相終端の状態を前提に"
                         "するので、静定で状態がズレるほど再生精度が落ちる")
    ap.add_argument("--approach", action="store_true",
                    help="F41: 第2相の前に『ホーム→把持』の接近区間を足す。"
                         "反転デモは課題の後半しか含まず、評価はホーム姿勢から始まるため")
    ap.add_argument("--max-steps", type=int, default=290,
                    help="デモの総長の上限(評価horizonは300。超える démo は学習の毒)")
    ap.add_argument("--rel-slow-floor", type=float, default=0.35,
                    help="解放手前の減速の下限振幅。0.35 は tomato sauce(重い瓶)で運搬が止まり 34→0本(v14)")
    ap.add_argument("--max-eps", type=int, default=0, help="dev: タスクあたりの試行上限")
    ap.add_argument("--transport-ramp", type=float, default=10, help="運搬開始の立ち上がりstep数(0で無効)")
    ap.add_argument("--lift-first", type=float, default=0.06, help="把持直後の持ち上げ高さ[m](0で無効)")
    ap.add_argument("--rot-mode", choices=["borrow","neg","zero","scale"], default="borrow")
    ap.add_argument("--rot-scale", type=float, default=0.15)
    ap.add_argument("--rate-limit", type=float, default=0.35, help="運搬サーボの並進指令の1step変化上限(0で無効)")
    ap.add_argument("--approach-speed", type=float, default=0.55, help="接近区間の借用振幅の平均をこの値に正規化")
    ap.add_argument("--ok2-tol", type=float, default=0.025, help="降下サーボが tol に届かなくてもこの距離内なら掴みに進む")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="DART: 実行にだけ載せるガウスノイズσ(運動6次元)。ラベルは清浄な反転行動のまま")
    a = ap.parse_args()
    rng_n = np.random.default_rng(7)
    os.environ.setdefault("MUJOCO_GL", "glfw")

    if a.workdir:
        import shutil
        wd = Path(a.workdir); wd.mkdir(parents=True, exist_ok=True)
        if not (wd / "compe").exists():
            shutil.copytree(R / "compe", wd / "compe")
        sys.path.insert(0, str(wd))

    files = sorted(Path(a.pool).glob("*.npz"))
    if a.sources:
        # ★ 件数でなく「種類」で選ぶための入口。ソート順に先頭から採ると1種類に偏る
        #   罠を3回踏んでいる(皿からマグ97%/把持オフセット全部moka_pot/水増し246件)。
        want_ = {l.strip() for l in Path(a.sources).read_text().splitlines() if l.strip()}
        files = [f for f in files if f.name in want_ or f.stem in want_]
        print(f"ソース指定: {len(files)} 本 ← {a.sources}", flush=True)
    if a.limit:
        idx = [round(i * (len(files) - 1) / (a.limit - 1)) for i in range(a.limit)]
        files = [files[i] for i in sorted(set(idx))]
    if a.shard:
        i_, n_ = (int(x) for x in a.shard.split("/"))
        files = files[i_::n_]

    # 逆転タスクの言語指示: 順タスク+対象物+置き場 → t3_bal/t3_gen の rev bddl から引く
    rev_lang = {}
    for d in (R / "work/t3_bal", R / "work/t3_gen", R / "work/t3_holdout"):
        for bp in d.glob("rev_*.bddl"):
            mm = re.match(r"rev_([a-z0-9_]+?)__([a-z0-9_]+?)__(.+)$", bp.stem)
            if not mm:
                continue
            lg = re.search(r"\(:language\s+(.*?)\)\s*\n", bp.read_text(), re.S)
            rev_lang[(mm.group(1), mm.group(2), mm.group(3))] = (
                bp.stem, " ".join(lg.group(1).split()) if lg else "")

    tc = json.load(open(Path.home() / "dev/LIBERO-plus/libero/libero/benchmark/task_classification.json"))
    suite_of = {t["name"]: sk for sk, ts in tc.items() for t in ts}
    _STRIP = re.compile(r"_light_[^.]*|_table_\d+|_tb_\d+|_add_\d+|_language_\d+"
                        r"|_level\d+_sample\d+|_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$"
                        r"|_noise_\d+$")
    want = []
    metas = {}
    for f in files:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        metas[f] = m
        tid = m["task_id"]
        # ★ 人手デモ(libero_90)は task_classification.json に載っていないので
        #   suite_of では引けない。プール側が suite を持っていればそれを信じる。
        su = (m.get("suite") or suite_of.get(tid)
              or suite_of.get(_STRIP.sub("", tid)) or "libero_10")
        want.append((tid, m["instruction"], m.get("category", ""), su))
    import csv as _csv
    csvp = (Path(a.workdir) if a.workdir else R) / "compe/t1/T1_TASKS.csv"
    with open(csvp, "w", newline="") as fh:
        w = _csv.DictWriter(fh, ["task_num", "task_id", "instruction", "libero_plus_id",
                                 "suite", "category", "difficulty_level"])
        w.writeheader()
        for i, (tid, ins, cat, su) in enumerate(want):
            w.writerow({"task_num": i, "task_id": tid, "instruction": ins,
                        "libero_plus_id": i, "suite": su, "category": cat,
                        "difficulty_level": ""})
    print(f"T1_TASKS.csv に {len(want)} タスク", flush=True)

    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest, PerturbationConfig
    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # 順 bddl の goal (On obj region) を読む
    def _bddl_text(bddl_file):
        """★ LIBERO-plus の `_view_*_initstate_*` 型は**実ファイルが無い**(素タスクの
        bddlを共有する)。pipeline側の parse_obj_of_interest は正規化しているのに
        こちらは素で開いていたため FileNotFoundError で落ち、**pool_pi05の57.2%
        (1,456本・全部 Robot Initial States)が丸ごと採取されていなかった**(独立監査)。"""
        p_ = Path(bddl_file)
        if p_.exists():
            return p_.read_text()
        alt = p_.with_name(re.sub(r"_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$", "", p_.stem) + ".bddl")
        if alt.exists():
            return alt.read_text()
        for c in p_.parent.parent.rglob(alt.name):
            return c.read_text()
        raise FileNotFoundError(str(p_))

    def fwd_goal_all(bddl_file):
        text = _bddl_text(bddl_file)
        gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S)
        return re.findall(r"\((On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []

    def fwd_goal(bddl_file):
        text = _bddl_text(bddl_file)
        gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S)
        gm = re.findall(r"\((On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
        return (gm[0][1], gm[0][2], gm[0][0]) if gm else (None, None, None)

    # ★★ 逆転タスクのゴールは BDDL の (On 物体 元領域) で、判定は
    #   |dx| < half_x かつ |dy| < half_y(ゾーンの内側)。ゾーンは 2x2cm 級もあるのに
    #   旧ゲートは「3D距離5cm以内」で、最狭ゾーンの半幅の5倍も緩かった。
    #   独立監査の実測: 4本中ゴールを満たす期待値 0.22本。**評価と同じ述語に揃える**。
    _RE_REG = re.compile(
        r"\(([a-z0-9_]+)\s*\n\s*\(:target\s+(\w+)\)\s*\n\s*\(:ranges\s*\(\s*\n?\s*\(([-\d.eE ]+)\)", re.S)

    def goal_zone(bddl_file, obj):
        """(領域名, half_x, half_y) を返す。取れなければ None。"""
        text = _bddl_text(bddl_file)
        mi = re.search(r"\(:init(.*?)\n\s*\)\s*\n", text, re.S)
        if not mi:
            return None
        hm = [b for a, b in re.findall(r"\((?:On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)",
                                       mi.group(1)) if a == obj]
        if not hm:
            return None
        home = hm[0]
        # ★ 評価セット生成器(gen_t3_balanced)は home が**机の面**であることを必須に
        #   しているのに、採取側にその制約が無く「机に戻せ」と言いながら実際は
        #   コンロ天板/戸棚の上/別の物体の上に戻す本が 14.4% 混ざっていた(独立監査)。
        # ★ 静的な支持面ならホームとして妥当。"table"だけに絞ると libero_object の
        #   floor_*_region(平らな静的支持面・rangesも定義済み)を丸ごと落とす
        #   (実測: 30タスク中12がこれで棄却され、basket系が母集団から消えた)。
        hl = home.lower()
        if not (("table" in hl and "region" in hl) or "main_table" in hl
                or hl.endswith("_table_center") or hl.startswith("floor_")):
            return None
        for nm, tgt, rng in _RE_REG.findall(text):
            if home in (nm, f"{tgt}_{nm}"):
                v = [float(x) for x in rng.split()]
                if len(v) == 4:
                    # ★ 中心は保ったまま、半幅を公式の下限(既定7cm)まで広げる。
                    return (home, max(abs(v[2] - v[0]) / 2, a.goal_half),
                            max(abs(v[3] - v[1]) / 2, a.goal_half))
        return None

    n_try = n_ok = 0
    n_servo = n_long = n_gate = n_nozone = n_nodone = n_rail = 0
    t0 = time.time()
    for fi, f in enumerate(files, 1):
        m = metas[f]
        info = infos.get(m["task_id"])
        if info is None:
            continue
        # ★ 出力名はソースファイル由来で一意にする。rev_tid だけだと同じ逆転タスクに
        #   解決される複数ソースが上書きし合う(実測: 採取34epに対しnpz11個)。
        #   既に出力があるソースはスキップ=再走が途中から効く。
        out_name = f"{f.stem[:120]}__rev.npz"
        if (out / out_name).exists():
            continue
        try:
            interest = set(parse_obj_of_interest(info.bddl_file))
            obj_name, region, pred = fwd_goal(info.bddl_file)
            _goal_all = fwd_goal_all(info.bddl_file)
            gz = goal_zone(info.bddl_file, obj_name) if obj_name else None
            env = em.create_env(info)
            init = em.get_perturbed_init_states(info, PerturbationConfig(), len(m["episodes"]))
        except Exception as e:
            print(f"[{fi}] 環境失敗 {type(e).__name__}: {str(e)[:110]} tid={m['task_id'][:60]}", flush=True); continue

        d = np.load(f, allow_pickle=True)
        # 言語指示の引き当て
        key3 = _STRIP.sub("", m["task_id"])
        rl = None
        if obj_name and region:
            for kk, v in rev_lang.items():
                if kk[0] == obj_name and kk[1] == region and key3.lower().endswith(kk[2].split("__")[-1][:20].lower()):
                    rl = v; break
            if rl is None:
                cands = [v for kk, v in rev_lang.items() if kk[0] == obj_name and kk[1] == region]
                rl = cands[0] if cands else None
        # ★★ task_id は**ソースから決定的に**作る。旧実装は rev_lang の引き当て
        #   (候補stemの先頭20文字を対象の末尾と比較)が構造上ほぼ成立せず、全部が
        #   辞書順先頭にフォールバックして **60種に潰れ、holdout除外が0件**になっていた。
        #   この綴りは holdout の stem 命名 rev_{obj}__{holder}__{src} と一致するので、
        #   --exclude が stem 単位で正しく効く。
        rev_tid = f"rev_{obj_name}__{region}__{m['task_id']}"
        if len(_goal_all) > 1:
            _parts = []
            for _pr, _ob, _rg in _goal_all:
                _ow = _ob.replace("_", " ").rstrip("0123456789 ")
                _rw = re.sub(r"_\d+", "", _rg).replace("_contain_region", "").replace("_region", "").replace("_", " ").strip()
                _parts.append(f"the {_ow} {'out of' if _pr == 'In' else 'off'} the {_rw}")
            rl = (None, "take " + " and ".join(_parts) + " and put them back on the table")
            rev_tid = f"rev_multi__{m['task_id']}"
        if rl and rl[1]:
            rev_ins = rl[1]
        else:
            objw = (obj_name or "object").replace("_", " ").rstrip("0123456789 ")
            regw = re.sub(r"_\d+", "", region or "").replace("_contain_region", "").replace(
                "_region", "").replace("_", " ").strip() or "place"
            prep = "out of" if pred == "In" else "off"
            rev_ins = f"take the {objw} {prep} the {regw} and put it back on the table"

        eps_out = {}
        n_ep = 0
        _n_try_file0 = n_try                      # --max-eps はファイル毎の上限
        for i, e in enumerate(m["episodes"]):
            if not e.get("success"):
                continue
            if a.max_eps and n_try - _n_try_file0 >= a.max_eps:
                break
            n_try += 1
            try:
                fwd = np.asarray(d[f"action_{i}"], dtype=np.float32)
                env.reset()
                # ★ 人手デモは**自分の初期状態からしか再現しない**(開ループ再生)。
                #   別の init から流すと第1相が成立せず、全部 n_nodone で落ちる。
                #   実測: 自分の init からなら 6/6 で done=True。
                _ist = d[f"initstate_{i}"] if f"initstate_{i}" in d.files else None
                env.sim.set_state_from_flattened(
                    np.asarray(_ist) if _ist is not None else init[i % len(init)])
                env.sim.forward()
                dim = env.robots[0].action_dim
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(dim))
                home_q = env.sim.data.qpos.copy()      # ★ 評価時の初期姿勢(接近の出発点)
                home_ee = np.asarray(obs["robot0_eef_pos"], np.float32).copy()
                p_start = {k: np.asarray(obs[f"{k}_pos"]).copy() for k in interest if f"{k}_pos" in obs}
                q_start = {k: np.asarray(obs[f"{k}_quat"]).copy() for k in interest if f"{k}_quat" in obs}
                # 第1相: 順再生。★掴んだ瞬間の (EE - 物体) を採る。
                #   旧実装は第1相**終端**のEE位置(=解放した瞬間)をサーボ目標にしていたが、
                #   解放後に物体は落ちて沈むので常に物体の上を空掴みしていた
                #   (独立監査の推定機序。ゲート落ち72%の主因)。
                gidx = int(np.argmax(fwd[:, 6] > 0.5)) if (fwd[:, 6] > 0.5).any() else -1
                g_off = None
                done = False
                ee_traj = []                     # ★ 反転時の目標軌道(逆順に使う)
                ee_post, obj_post = [], []          # multi: step 後の EE / 物体位置(把持オフセット・目標検出用)
                for t in range(len(fwd)):
                    ee_traj.append(np.asarray(obs["robot0_eef_pos"], np.float32).copy())
                    obs, _, done, _ = env.step(fwd[t])
                    ee_post.append(np.asarray(obs["robot0_eef_pos"], np.float32).copy())
                    obj_post.append({k: np.asarray(obs[f"{k}_pos"], np.float32).copy() for k in interest if f"{k}_pos" in obs})
                    if t == gidx and obj_name and f"{obj_name}_pos" in obs:
                        g_off = (np.asarray(obs["robot0_eef_pos"], np.float32)
                                 - np.asarray(obs[f"{obj_name}_pos"], np.float32))
                    if done:
                        break
                if not done:
                    n_nodone += 1; continue
                # ★ multi: 順方向デモの「閉じている区間」ごとに、その間に動いた物体を目標にする。
                #   物体ごとに最後の区間(最終配置)を採り、置いた順の逆(最後に置いた物から)に戻す。
                _cl = (fwd[:, 6] > 0.5).astype(int)
                _runs = []
                _s0 = None
                for _t in range(len(_cl)):
                    if _cl[_t] and _s0 is None: _s0 = _t
                    if (not _cl[_t]) and _s0 is not None: _runs.append((_s0, _t)); _s0 = None
                if _s0 is not None: _runs.append((_s0, len(_cl)))
                _last = {}
                for (_c, _o) in _runs:
                    _o = min(_o, len(obj_post))      # done で打ち切った区間は記録長で閉じる
                    if _o - 1 <= _c or _c >= len(obj_post): continue
                    _best, _bd = None, 0.03
                    for _k in obj_post[_c]:
                        if _k not in obj_post[_o - 1]: continue
                        _dd = float(np.linalg.norm(obj_post[_o - 1][_k] - obj_post[_c][_k]))
                        if _dd > _bd: _best, _bd = _k, _dd
                    if _best is not None:
                        _last[_best] = (_c, _o)
                _goal_objs = [g_[1] for g_ in _goal_all]
                _targets = []
                _prev_o = 0
                for _k, (_c, _o) in sorted(_last.items(), key=lambda kv: kv[1][0]):
                    if _goal_objs and _k not in _goal_objs: _prev_o = _o; continue
                    _targets.append({"obj": _k, "c": _c, "o": _o, "a0": _prev_o,
                                     "g_off": ee_post[_c] - obj_post[_c][_k],
                                     "gz": goal_zone(info.bddl_file, _k)})
                    _prev_o = _o
                _targets = _targets[::-1]            # 最後に置いた物から戻す
                if not _targets or (len(_goal_objs) > 1 and len(_targets) < len(_goal_objs)):
                    n_nodone += 1
                    if os.environ.get("PARC_GATE_DEBUG"):
                        print(f"    [multi] 目標検出失敗 runs={_runs} last={ {k:v for k,v in _last.items()} } goal={_goal_objs}", flush=True)
                    continue
                if os.environ.get("PARC_GATE_DEBUG") and n_try <= 2:
                    print(f"    [multi] targets={[ (t_['obj'], t_['c'], t_['o']) for t_ in _targets]}", flush=True)
                fwd_full, ee_full = fwd, ee_traj
                # 静定(0にすると第1相終端の状態そのものから反転を始められる)
                for _ in range(a.settle):
                    obs, _, _, _ = env.step(np.zeros(dim))
                # 非対象物の基準位置(第2相の衝突判定用)
                others0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                           if k.endswith("_pos") and not k.startswith("robot0")
                           and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}
                # ★ F41: 接近区間。第1相の終端(=置き場で把持中)の EE 位置を掴み姿勢として
                #   覚え、アームだけホームへ戻してから「上空へ→降下→閉じる」を記録する。
                #   物体位置は動かさない(qpos のロボット関節だけ書き戻す)。
                front, wrist, states, acts = [], [], [], []
                dmax = {}
                open_seg = np.zeros((0, 7), np.float32)   # --approach 無しでも安全に
                if a.approach:
                    # ★ 目標 = 静定後の**物体の実位置** + 掴みオフセット。
                    #   採れなかった本だけ従来通り終端EEにフォールバックする。
                    _ee_end = np.asarray(obs["robot0_eef_pos"], np.float32).copy()
                    rb = env.robots[0]
                    # ★ 関節を書き戻すだけでは制御器の goal が**第1相終端のまま**で、
                    #   静定stepでアームが引き戻される(実測: ホームから0.466m)。
                    #   env.reset() で制御器ごと初期化し、**物体だけ**第1相終端の配置に置く。
                    qpos_after = env.sim.data.qpos.copy()
                    env.reset()
                    qp = qpos_after.copy()
                    qp[rb._ref_joint_pos_indexes] = home_q[rb._ref_joint_pos_indexes]
                    qp[rb._ref_gripper_joint_pos_indexes] = home_q[rb._ref_gripper_joint_pos_indexes]
                    # ★ グリッパは **reset 直後の値**(=評価開始時)に合わせる。指令-1で
                    #   開き過ぎ(0.0681)、指令0で閉じ過ぎ(0.0204)、評価は0.0410だった。
                    qp[rb._ref_gripper_joint_pos_indexes] = \
                        env.sim.data.qpos[rb._ref_gripper_joint_pos_indexes]
                    env.sim.data.qpos[:] = qp
                    env.sim.data.qvel[:] = 0.0
                    # ★★ 置いた後の対象物の**向きを開始時(=公式の初期状態)に戻す**。
                    #   人手は本を棚の上に横倒しで置く(up=[-0.34,-0.9,0.26])が、公式の
                    #   .pruned_init では棚の上の本は**立っている**(up=[0,0,1], z=1.095)。
                    #   把持オフセット g_off は立った本で採ったものなので、横倒しのまま
                    #   降りると空を掴む(指幅0.0215、棚6タスクが0本の原因)。
                    _fail = False
                    for _sp in _targets:              # multi: 目標物を全部立て直す
                        obj_name = _sp["obj"]
                        _uprighted = False
                        if obj_name and obj_name in q_start and f"{obj_name}_quat" in obs:
                            from scipy.spatial.transform import Rotation as _Rot
                            _u0 = _Rot.from_quat(q_start[obj_name]).apply([0, 0, 1])
                            _u1 = _Rot.from_quat(np.asarray(obs[f"{obj_name}_quat"])).apply([0, 0, 1])
                            if float(np.dot(_u0, _u1)) < np.cos(np.deg2rad(20)):
                                _jn = [j for j in env.sim.model.joint_names if j.startswith(obj_name)]
                                if _jn:
                                    _ad = env.sim.model.get_joint_qpos_addr(_jn[0])
                                    _q = q_start[obj_name]                     # xyzw → wxyz
                                    env.sim.data.qpos[_ad[0] + 3:_ad[0] + 7] = [_q[3], _q[0], _q[1], _q[2]]
                                    env.sim.data.qpos[_ad[0] + 2] += 0.03      # 少し浮かせて落とす
                                    _uprighted = True
                        env.sim.forward()
                        if _uprighted:
                            for _ in range(30):                                # 着地して静止するまで
                                obs, _, _, _ = env.step(np.zeros(dim, np.float32))
                            _u2 = _Rot.from_quat(np.asarray(obs[f"{obj_name}_quat"])).apply([0, 0, 1])
                            if os.environ.get("PARC_GATE_DEBUG"):
                                print(f"    [dev] 立て直し: up={np.round(_u2,2)} z={float(obs[f'{obj_name}_pos'][2]):.3f}", flush=True)
                            if float(np.dot(_u0, _u2)) < np.cos(np.deg2rad(10)):
                                n_nodone += 1; _fail = True; break                        # 立たない本は採らない
                    if _fail:
                        continue
                    # ★ 旧実装は静定5stepでグリッパに -1 を出しており、デモのt=0が
                    #   幅0.0681 になっていた。評価開始時は 0.0410(std 0.0001)なので、
                    #   **方策は毎回OOD状態から始まっていた**。指令を出さずに静定させる。
                    for _ in range(5):
                        obs, _, _, _ = env.step(np.zeros(dim, np.float32))
                if not a.approach:
                    raise RuntimeError('multi は --approach 必須')
                _fail = False; _zone_oks = []; _hits = []
                for _tk, _sp in enumerate(_targets):   # ★ multi: 目標ごとに 接近→把持→運搬→解放→静定
                    obj_name, g_off, gz = _sp["obj"], _sp["g_off"], _sp["gz"]
                    fwd = fwd_full[_sp["a0"]:_sp["o"] + 8]     # この目標の 接近〜運搬〜解放 区間
                    gidx = _sp["c"] - _sp["a0"]
                    ee_traj = ee_full[_sp["c"]:min(_sp["o"], len(ee_full))]   # 運搬区間(反転して通過点にする)
                    # ★ 目標 = 静定後の**物体の実位置** + 掴みオフセット(立て直し後に採る)。
                    if g_off is not None and f"{obj_name}_pos" in obs:
                        g_pos = np.asarray(obs[f"{obj_name}_pos"], np.float32) + g_off
                    else:
                        g_pos = _ee_end
                    if _tk == 0 and float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - home_ee)) > 0.05:
                        _fail = True; break  # ホームに戻れていない本は捨てる(静かな汚染を防ぐ)
                    sink = (front, wrist, states, acts)
                    rt, rmag, close_seg, open_seg = approach_template(fwd)
                    # 1本ごとにスケールを決める(定数倍なので分布の形は保たれ点質量にならない)
                    mm = float(np.mean(rmag)) if len(rmag) else 0.0
                    msc = float(np.clip(a.approach_speed / max(mm, 1e-3), 0.5, 4.0))
                    # ★ i_rot を引き継ぐ(2回目が seg[0] から再生し直すと同じ回転列が2度入る)
                    ok1, obs, _ir = servo_actions(
                        env, obs, g_pos + np.array([0, 0, 0.10]), dim, 200, sink,
                        tol=0.020, rot=rt, mag=rmag, mscale=msc)
                    ok2, obs, _ir = servo_actions(
                        env, obs, g_pos, dim, 100, sink, tol=0.012,
                        rot=rt, mag=rmag, mscale=msc, rot_off=_ir)
                    if ok1 and not ok2 and float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - g_pos)) < a.ok2_tol:
                        ok2 = True      # 皿の縁との接触で最後の1〜2cmが降りない本は、そのまま掴みに進む
                    if not (ok1 and ok2):
                        if os.environ.get("PARC_GATE_DEBUG"):
                            _ee = np.asarray(obs["robot0_eef_pos"]); 
                            print(f"    [multi] サーボ失敗 tk={_tk} ok1={ok1} ok2={ok2} EE-goal={np.round((_ee-g_pos)*100,1)}cm "
                                  f"steps_so_far={len(acts)} obj={obj_name}", flush=True)
                        n_servo += 1; _fail = True; break        # 接近に失敗した本は捨てる
                    # ★ 閉じる区間は**順方向の実際の閉じ動作**をそのまま使う。
                    #   ここを自作すると並進0・グリッパ+1ちょうどの点質量が残る。
                    for gi in range(len(close_seg)):
                        gr = np.asarray(close_seg[gi], np.float32).copy()
                        f_, w_, s_ = snap(obs)
                        front.append(f_); wrist.append(w_); states.append(s_); acts.append(gr)
                        obs, _, _, _ = env.step(gr)
                    if os.environ.get("PARC_GATE_DEBUG") and obj_name and f"{obj_name}_pos" in obs:
                        _ee = np.asarray(obs["robot0_eef_pos"]); _ob = np.asarray(obs[f"{obj_name}_pos"])
                        _gq = np.asarray(obs["robot0_gripper_qpos"])
                        print(f"    [dev] 接近後: ok1={ok1} ok2={ok2} EE-obj={np.round((_ee-_ob)*100,1)}cm "
                              f"g_off={np.round(g_off*100,1) if g_off is not None else None}cm 指幅={_gq[0]-_gq[1]:.4f} "
                              f"obj z={_ob[2]:.3f} g_pos z={g_pos[2]:.3f}", flush=True)
                    tgt_key0 = obj_name if (obj_name and obj_name in p_start) else (
                        next(iter(p_start)) if len(p_start) == 1 else None)
                    # ゾーン中心を sim から引く(取れなければ p_start を中心に代用)
                    zc = None
                    if gz is not None:
                        try:
                            zc = np.asarray(env.sim.data.get_site_xpos(gz[0])).copy()
                        except Exception:
                            zc = None
                    # ★★ 採点ハーネスの述語は under() ではない。compe/t1/register.py が
                    #   check_ontop を差し替え「ゾーン内 **かつ 静的な物に接している**」を要求する
                    #   (独立監査で判明)。幾何だけ見ていたため、保存した終端が真だったのは3/11で、
                    #   8/11は**自由落下の途中**(最大0.77m/s)、1/11は握ったままだった。
                    #   環境の述語をそのまま呼び、駄目なら幾何にフォールバックする。
                    # ★ object_states_dict は OffScreenRenderEnv でなく **env.env** 側にある。
                    #   bare except で AttributeError を握りつぶしていたため、この関数は
                    #   一度も動かず黙って幾何判定に落ちていた(独立監査で発覚)。
                    _base_env = getattr(env, "env", env)
                    _osd = getattr(_base_env, "object_states_dict", None)
                    def goal_true(_ok=tgt_key0, _home=(gz[0] if gz else None), _d=_osd):
                        if _d is None or _home not in _d or _ok not in _d:
                            return None
                        return bool(_d[_home].check_ontop(_d[_ok]))
                    # ★ 公式の述語は「ゾーン内」に加えて **静的geomとの接触** を要求する
                    #   (compe/t*/register.py の _resting_on_static_scene)。ゾーンだけ広げると
                    #   空中や他の可動物の上を拾ってしまうので、広げた側では接触も必ず見る。
                    def resting_static(_e=_base_env, _ok=tgt_key0):
                        if _ok is None:
                            return False
                        try:
                            from compe.t1.register import _resting_on_static_scene
                            return bool(_resting_on_static_scene(_e, _ok))
                        except Exception:
                            return False
                    def in_zone(pos, _gz=gz, _zc=zc, _ps=p_start, _ok=tgt_key0):
                        # ゾーンが引けない本は捨てずに、**より厳しい**代替(2cm以内)で判定する。
                        c = _zc if _zc is not None else (_ps.get(_ok) if _ok else None)
                        if c is None:
                            return False
                        if _gz is None:
                            # 領域が物体の上(例: コンロの天板)だと(:ranges)が無く、LIBERO は
                            # 親との接触も要求する。代替判定では誤採取になる(監査で実証)ので採らない。
                            return False
                        if not (abs(pos[0] - c[0]) < _gz[1] and abs(pos[1] - c[1]) < _gz[2]):
                            return False
                        # ★ 公式の窓は **サイト上面基準**。TargetZone は size[2]=0.007
                        #   (objects/target_zones.py:46)、under() は
                        #   total_size[2]-0.005 < dz < total_size[2]+0.10
                        #   (objects/site_object.py:78-80) ＝ **0.002 < dz < 0.107**。
                        #   従来の -0.02 は下端が2.2cm緩く、机面より沈んでも通していた。
                        dz = float(pos[2] - c[2])
                        return 0.002 < dz < 0.107
                    def in_zone_xy(pos, _gz=gz, _zc=zc, _ps=p_start, _ok=tgt_key0):
                        """★ **離してよいか**の判定。xy だけを見る。
                        in_zone() は z窓(ゾーン中心から-2〜+10cm)も要求するが、運搬中の物体は
                        掴んで持ち上げられているので常にこの窓の外にいる。それを解放条件に使うと
                        「置くまで離せないが、離さないと置けない」の循環になり、ループが
                        max_steps まで回り切って**全部「長すぎ」で棄却**される(実測 47〜50/60)。
                        高さの条件は『置けたか』の最終判定に使うもので、『離してよいか』ではない。
                        採否は goal_true()/in_zone() のまま厳格に保つ。"""
                        c = _zc if _zc is not None else (_ps.get(_ok) if _ok else None)
                        if c is None or _gz is None:
                            return False
                        return (abs(pos[0] - c[0]) < _gz[1] and abs(pos[1] - c[1]) < _gz[2])
                    # 尾を切る基準になる「実際に動かした物体」
                    tgt_key = tgt_key0
                    # 第2相: 反転を記録しながら再生
                    rev = -fwd[::-1].copy()
                    # ★★★ グリッパは**時間反転してはいけない**(2026-09-01 実測で判明)。
                    #   順方向は 開 →(掴む) 閉 →(離す) 開。これを時間反転すると
                    #   **開 → 閉 → 開** になり、t=0(置き場の上・接近区間で掴んだ直後)で
                    #   いきなり「開け」を命令する＝掴んだ物をその場で落とす。
                    #   実測の却下48本はこれで説明がつく: 18本は |dy| 37〜47cm ＝ 置き場の中心
                    #   (物体の開始位置から42.6cm)に残ったまま、30本はその約半分の20cmで
                    #   運搬中に落下。どちらも衝突0・ゾーン中心の引き当ては正しかった。
                    #   正しくは「順方向で掴んだ位置に戻るまで閉、そこで開」。
                    #   ＝ 反転側で開くべき step は len-1-gidx。
                    if gidx >= 0:
                        _open_at = len(rev) - 1 - gidx
                        rev[:, 6] = np.where(np.arange(len(rev)) < _open_at, 1.0, -1.0)
                    else:
                        rev[:, 6] = fwd[::-1, 6]      # 掴み位置が取れない本は従来どおり
                    n_pre = len(acts)
                    hit = -1                              # 物体が戻った最初の step(尾を切る)
                    _released = False                     # 閉ループの解放フラグ
                    _rel_i = 0                            # 解放後に借りる open_seg の添字(運搬ループと静定ループで共有)
                    _amp_hist = []                        # 減速の診断用
                    _slip = None                          # dev: 物体が手から離れた step
                    _prev_tr = None                   # dev: 変化率制限用の直前の並進指令
                    # ★★★ 運搬区間の作り方(2026-09-01)。逆再生 `-fwd[::-1]` は
                    #   **変位の半分しか出せない**(実測: トレイ中心まで42.6cmに対し、
                    #   全条件で |dy| 中央値が 19.2〜19.7cm ＝ちょうど半分で止まる)。
                    #   行動が位置の差分なので、時間反転+符号反転しても動特性が違う姿勢から
                    #   始まるぶん縮む。--fb で補おうとしても、補正は大きさ0.12で飽和するため
                    #   **ゲインを2倍にしても数値が1つも動かない**(fb 0.3 と 0.6 が完全同一)。
                    #   → 目標位置(人手デモの実測EE)へ**サーボで到達するまで進む**方式に替える。
                    #   縮まないし、回転・大きさは実データから借りるので点質量も作らない。
                    # ★ 通過点は間引く。人手デモのEE軌跡は密なので情報は落ちない。
                    #   等倍だと評価の地平線(300step)を超える本が 47/60 出た(実測)。
                    #   300を超えるデモは評価で最後まで実行できない＝毒なので短くする。
                    _wps = ee_traj[::-1][::a.wp_stride] if a.servo_transport else None
                    _wp = 0
                    # ★ dev: 掴んだ直後は**まず持ち上げる**。反転経路の先頭は順方向の解放点で、立て直した
                    #   本の把持位置より低い(実測 −2.4cm)。そこへ向かうと本の底を棚に擦って抜ける。
                    #   把持点から 8cm 以内の先頭通過点(=棚への降下区間)を捨て、把持点+6cm を先頭に置く。
                    if a.servo_transport and a.approach and a.lift_first > 0 and _wps is not None and len(_wps):
                        _wps = np.asarray(_wps, np.float32)
                        _gp = np.asarray(obs["robot0_eef_pos"], np.float32).copy()
                        _k0 = 0
                        while _k0 < len(_wps) - 1 and float(np.linalg.norm(_wps[_k0] - _gp)) < 0.08:
                            _k0 += 1
                        _wps = np.concatenate([(_gp + np.array([0, 0, a.lift_first], np.float32))[None], _wps[_k0:]], axis=0)
                        # ★ 棚の周辺(把持点から xy 25cm 以内)の通過点は全部 把持点+lift 以上に嵩上げする。
                        #   人手の経路は「本の底が棚に触れる高さ」で棚に近づいており、持ち上げても
                        #   次の通過点で元の高さに戻されて擦る(slip の EE z 1.18〜1.21 = 把持高さ以下)。
                        _near = np.linalg.norm(_wps[:, :2] - _gp[:2], axis=1) < 0.25
                        _wps[_near, 2] = np.maximum(_wps[_near, 2], _gp[2] + a.lift_first)
                    # ★ close(把持)で fwd[gidx:gidx+8] を既に使っているので、運搬は**その続き**から
                    #   借りる。同じ位置から始めると close→運搬の継ぎ目に8stepの完全複製ができる
                    #   (実測 626/633 = 98.9%、回転も並進ノルムも一致)。併せて、ピンポンが借用元の
                    #   後半に届かない問題も緩和される(使用長/セグメント長 の中央値0.65、
                    #   196/200が後半を一度も再生せず、回転の幅が人手の0.63〜0.70倍に潰れていた)。
                    _t0 = max(gidx, 0) + len(close_seg)
                    if _t0 >= len(fwd) - 2:
                        _t0 = max(gidx, 0)
                    _tseg = np.asarray(fwd[_t0:, 3:7], np.float32)   # 運搬区間の回転+把持
                    _tmag = np.linalg.norm(np.asarray(fwd[_t0:, :3], np.float32), axis=1)
                    _n_loop = a.max_steps if a.servo_transport else len(rev)
                    for t in range(_n_loop):
                        front.append(jpg(obs["agentview_image"]))
                        wrist.append(jpg(obs["robot0_eye_in_hand_image"]))
                        states.append(np.concatenate([
                            np.asarray(obs["robot0_eef_pos"], np.float32),
                            np.asarray(obs["robot0_eef_quat"], np.float32),
                            np.asarray(obs["robot0_gripper_qpos"], np.float32)]))
                        if a.servo_transport:
                            cur_ = np.asarray(obs["robot0_eef_pos"], np.float32)
                            while (_wp < len(_wps) - 1
                                   and float(np.linalg.norm(_wps[_wp] - cur_)) < a.wp_tol):
                                _wp += 1               # 到達した通過点は飛ばす
                            if _released and len(open_seg):
                                # ★★ 解放後は**人手の「離して引く」区間をそのまま借りる**。
                                #   v11/v12 の合成引き上げ(err=[0,0,0.04]に運搬の振幅≈0.9を掛ける)は
                                #   ゼロ付近→+0.9 の1step跳躍を作り、|Δ|>0.5 の 118/144 が解放区間に
                                #   集中していた(人手の open_seg は z 0.05→0.29→0.38 と傾斜する)。
                                #   静定ループと添字 _rel_i を共有し、継ぎ目の複製も作らない。
                                a_exec = np.asarray(open_seg[min(_rel_i, len(open_seg) - 1)],
                                                    np.float32).copy()
                                a_exec[:3] = _ch_cap(a_exec[:3])
                                if a_exec[2] < 0:             # dev: 解放後は下がらない(棚置きの後退を机で借りると下向き)
                                    a_exec[2] = -a_exec[2]
                                _rel_i += 1
                                err_ = np.zeros(3, np.float32); d_ = 0.0
                            else:
                                if _released:
                                    # open_seg が無い素材だけ合成の引き上げ(立ち上がりは6stepで傾斜)
                                    err_ = np.array([0, 0, 0.04], np.float32)
                                else:
                                    err_ = np.asarray(_wps[min(_wp, len(_wps) - 1)], np.float32) - cur_
                                d_ = float(np.linalg.norm(err_))
                                a_exec = np.zeros(dim, np.float32)
                                if len(_tseg) >= 2:        # 回転3+把持と大きさは実データから借りる
                                    L_ = len(_tseg); j_ = t % (2 * L_ - 2)
                                    k_ = j_ if j_ < L_ else 2 * L_ - 2 - j_
                                    a_exec[3:7] = _tseg[k_]
                                    if a.rot_mode == "neg":      # dev: 順方向の回転を符号反転(=時間反転)
                                        a_exec[3:6] = -a_exec[3:6]
                                    elif a.rot_mode == "zero":
                                        a_exec[3:6] = 0.0
                                    elif a.rot_mode == "scale":  # 点質量を作らず回転を抑える
                                        a_exec[3:6] = a_exec[3:6] * a.rot_scale
                                    amp_ = float(_tmag[k_])
                                else:
                                    amp_ = float(np.clip(d_ / 0.06, 0.30, 0.95))
                                amp_ = min(amp_, d_ / 0.010)
                                # ★ 運搬の立ち上がり傾斜(dev)。上端を薄く掴んだ本は全速の急発進で抜ける
                                #   (slip が t=5/9/15/40、|a|≈1.0 で発生)。接近と同じ 10step で立ち上げる。
                                if not _released:
                                    amp_ *= min(1.0, (t + 1) / float(a.transport_ramp)) if a.transport_ramp > 0 else 1.0
                                if _released:
                                    amp_ = min(amp_, 0.5 * min(1.0, (_rel_i + 1) / 6.0)); _rel_i += 1
                                elif gz is not None and zc is not None and tgt_key is not None \
                                        and f"{tgt_key}_pos" in obs:
                                    # ★ 解放の**手前で減速する**。人手は解放前4stepで 0.97→0.48 と
                                    #   落としてから開く(open_seg[0] は 0.17)。サーボは通過点まで
                                    #   1cm以内でしか減速しないので、ゾーン境界を全速(0.65)で越えた
                                    #   直後に 0.22 へ落ち、v13 で残った飛び 47/73 が全部ここだった。
                                    #   対象物がゾーン境界(xy)と z 窓上端まで 3cm に入ったら 0.35 まで落とす。
                                    _po = np.asarray(obs[f"{tgt_key}_pos"], np.float32)
                                    _dxy = float(np.hypot(_po[0] - zc[0], _po[1] - zc[1]))
                                    _slow = max(_dxy - (float(gz[1]) - 0.03),
                                                float(_po[2] - (zc[2] + 0.107)), 0.0)
                                    amp_ = min(amp_, a.rel_slow_floor + _slow / 0.03)
                                    _amp_hist.append(amp_)
                                a_exec[:3] = _ch_cap(err_ / max(d_, 1e-6) * amp_)
                                # ★ dev: 並進指令の変化率制限。持ち上げ→横移動の90°切替で |Δ|>0.5 が
                                #   1運搬あたり1.5回出る(人手は0.005%)。人手の1step変化の包絡(<0.5)に収める。
                                if a.rate_limit > 0 and _prev_tr is not None:
                                    _dv = a_exec[:3] - _prev_tr
                                    _dn = float(np.linalg.norm(_dv))
                                    if _dn > a.rate_limit:
                                        a_exec[:3] = _prev_tr + _dv * (a.rate_limit / _dn)
                                _prev_tr = a_exec[:3].copy()
                            # ★ 通過点を使い切った経路にも**ゾーン条件を課す**。ここは以前
                            #   ゾーンもz窓も見ずに開いていた。通過点の終端は順方向デモ t=0 の
                            #   EE＝**ホーム姿勢**なので、発火すると物体をホームの高さで手放す。
                            if (_wp >= len(_wps) - 1 and d_ < 0.02
                                    and tgt_key is not None
                                    and f"{tgt_key}_pos" in obs
                                    and in_zone(np.asarray(obs[f"{tgt_key}_pos"]))):
                                _released = True
                        else:
                            a_exec = rev[t].copy()
                        if a.fb > 0 and len(ee_traj):
                            # ★ 独立監査(2026-08-31)の処方。素朴な実装は毒だった:
                            #   和をチャネル別にクリップ → x=-1.0ちょうどが10.2%(参照0.0000%)、
                            #   最大51step連続でレールに張り付き、5つ目の点質量になった。
                            #   ①補正項そのものを制限 ②飽和はベクトルスケールで向きを保つ
                            #   ③デッドバンドで微小誤差は補正しない ④目標の添字を1つずらす
                            j = len(ee_traj) - t        # 「このstepの行き先」を目標にする
                            if 0 <= j < len(ee_traj):
                                err = ee_traj[j] - np.asarray(obs["robot0_eef_pos"], np.float32)
                                e = float(np.linalg.norm(err))
                                if e > 0.0025:          # デッドバンド 2.5mm
                                    c = a.fb * err / 0.012
                                    cn = float(np.linalg.norm(c))
                                    if cn > 0.12:       # 補正項の上限(参照の並進最大0.997に対し十分小)
                                        c = c * (0.12 / cn)
                                    a_exec[:3] = a_exec[:3] + c
                            n_ = float(np.linalg.norm(a_exec[:3]))
                            if n_ > 1.20:               # 向きを保ったまま参照の包絡へ収める
                                a_exec[:3] = a_exec[:3] * (1.20 / n_)
                        if a.noise > 0:
                            a_exec[:6] = np.clip(a_exec[:6] + rng_n.normal(0, a.noise, 6), -1, 1)
                        # ★★ 離すのは「時刻」でなく「物体がゾーンに入ったか」で決める(閉ループ)。
                        #   -fwd[::-1] は正しい逆軌道ではない(行動が位置の差分なので、時間反転+
                        #   符号反転しても動力学は経路を逆にたどらない)。そのため開ループだと
                        #   **離す step は正しいのに、その時アームが居る場所が20cmずれる**。
                        #   実測: グリッパ修正後も却下43本中40本が static=True・|dy| 中央値19.3cm
                        #   ＝机には置けているが位置だけ違う。--fb で無理に追わせると飽和棄却が
                        #   9→29本に増えて逆効果だった(補正で追うのでなく、掴み続けて待つ)。
                        if a.hold_until_zone and tgt_key is not None:
                            _op = obs.get(f"{tgt_key}_pos")
                            if _op is not None:
                                # ★ 解放は **z窓つきの in_zone()** で判定する。xy だけにすると
                                #   腕がまだ降下中(把持高さより中央値9.9cm・最大12.8cm上)で手を離し、
                                #   **「置く」でなく「落とす」を教える**(独立監査が15/15本で実測)。
                                #   着地は記録されない静定の中で起きるのでゲートには映らない。
                                #   z窓を外した当初の理由「運搬中は常に窓の外」は誤りで、窓は
                                #   site から+10cmまであり降下すれば入る。「長すぎ」の真因は
                                #   運搬が半分しか届かなかったこと＝サーボ化で解消済み。
                                if not _released:
                                    if in_zone(np.asarray(_op)):
                                        _released = True
                                        a_exec[6] = -1.0
                                    else:
                                        a_exec[6] = 1.0      # ゾーンに入るまで掴み続ける
                                else:
                                    a_exec[6] = -1.0
                        # ★ 記録は**実行した行動**。これが実際にゴールを達成した行動である
                        acts.append(a_exec.copy())
                        obs, _, _, _ = env.step(a_exec)
                        if (_slip is None and not _released and g_off is not None and obj_name
                                and f"{obj_name}_pos" in obs):
                            _rel = np.asarray(obs["robot0_eef_pos"]) - np.asarray(obs[f"{obj_name}_pos"])
                            if float(np.linalg.norm(_rel - g_off)) > 0.05:
                                _slip = (t, np.round(np.asarray(obs["robot0_eef_pos"]), 3).tolist(),
                                         float(np.linalg.norm(a_exec[:3])), int(_wp), len(_wps))
                        for _k, _v in others0.items():
                            _c = obs.get(_k + "_pos")
                            if _c is not None:
                                dmax[_k] = max(dmax.get(_k, 0.0),
                                               float(np.sum(np.abs(np.asarray(_c) - _v))))
                        if hit < 0 and tgt_key is not None and f"{tgt_key}_pos" in obs:
                            # ★ サーボ運搬ではループが max_steps まで回るので rev[t] は溢れる
                            #   (実測: 48/60 が IndexError で消えていた)。**実行した行動**を見る。
                            if a_exec[6] < 0 and in_zone(np.asarray(obs[f"{tgt_key}_pos"])):
                                hit = t
                        # ★★ 判定した所で**止める**。従来は hit+6 で切りながら判定は最後まで
                        #   再生した後の状態で行っており、独立監査で「ゲート発火時にゴール述語が
                        #   真だったのは0/19、最終フレームで真は5/19、7/19は物体が空中」と判明。
                        #   ここで打ち切れば、静定後の検証が**保存するデモの終端そのもの**になる。
                        if hit >= 0 and t >= hit + 6:
                            break
                        # (hit は下の確定ループで最終決定する)
                    # ★ 静定を**デモに含める**。物体が着地して述語が真になり、以後保たれる
                    #   ところまでを1本とする。従来は静定を捨てていたため、デモの終端が
                    #   落下途中(残り1.9〜5.1cm)で終わり「離して打ち切る」を教えていた。
                    hold = 0
                    for _s in range(60):
                        gt = goal_true()
                        # ★ 元領域は公式より狭い(面積で1/8〜1/132)。env述語が真なら確実に成功だが、
                        #   偽でも「公式相当に広げたゾーン内 かつ 静的接触」なら公式では成功。
                        ok_now = bool(gt) or (
                            tgt_key is not None and f"{tgt_key}_pos" in obs
                            and in_zone(np.asarray(obs[f"{tgt_key}_pos"]))
                            and resting_static())
                        if ok_now:
                            hold += 1
                            if hold >= 3:      # 3step連続で真＝着地して静止した
                                hit = max(hit, 0)
                                break
                        else:
                            hold = 0
                        # ★★★ 静定区間を**記録する**。従来はゼロ指令を記録しない設計だったが、
                        #   その結果 **105本中102本が「指が半分も開かないまま」終わっていた**
                        #   (最終フレームの開き具合 中央値0.12、50%以上開いた本は3/105。独立監査)。
                        #   T3の成否を決める唯一の動作「止まる→開く→離れる」に教師信号がゼロで、
                        #   方策は配置の瞬間に必ず未学習状態へ出る。同じ打ち切りが「全速で終わる」
                        #   (末尾の飽和が参照の15.7倍)も作っていた。
                        #   ★ゼロ指令を記録すると全7ch厳密0の点質量になるので、**順方向デモ自身の
                        #   「離して引く」区間を借りる**。閉じる区間(close_seg)を借りているのと
                        #   同じ発想で、開く動作も実データの減速・後退がそのまま入る。
                        _ta = (open_seg[min(_rel_i, len(open_seg) - 1)] if len(open_seg)
                               else np.array([0, 0, 0, 0, 0, 0, -1.0], np.float32))
                        _rel_i += 1                        # 運搬ループで消費した分の続きから
                        _ta = np.asarray(_ta, np.float32).copy()
                        _ta[:3] = _ch_cap(_ta[:3])
                        if _ta[2] < 0:                     # dev: 解放後は下がらない
                            _ta[2] = -_ta[2]
                        _ta[6] = -1.0                      # 開く指令は保つ
                        f_, w_, st_ = snap(obs)
                        front.append(f_); wrist.append(w_); states.append(st_); acts.append(_ta)
                        obs, _, _, _ = env.step(_ta)
                        for _k, _v in others0.items():     # 静定中の衝突も見る
                            _c = obs.get(_k + "_pos")
                            if _c is not None:
                                dmax[_k] = max(dmax.get(_k, 0.0),
                                               float(np.sum(np.abs(np.asarray(_c) - _v))))
                    else:
                        hit = -1               # 60step待っても達成しない本は採らない
                    # ★★ ゲートは**動かした対象物だけ**で判定する。
                    #   旧実装は obj_of_interest 全部の min を取っており、置き場(皿/籠)は
                    #   動かないので back=0.0 が常に混ざり、**対象物が一切戻っていない本が
                    #   全部通っていた**(実測: 従来プールの52.6%、F41の55.6%が back==0.0)。
                    #   hit(尾切り)は対象物だけを見るよう直していたのに、採否だけ min のままだった。
                    if tgt_key is not None and f"{tgt_key}_pos" in obs:
                        back = float(np.linalg.norm(
                            np.asarray(obs[f"{tgt_key}_pos"]) - p_start[tgt_key]))
                    else:
                        back = 9.9          # 対象物を特定できない本は採らない
                    # ★ 採否は「ゾーン内を通過した(hit>=0)」で決める。距離5cmは記録のみ。
                    if gz is None:
                        n_nozone += 1
                    _gt = goal_true()
                    zone_ok = hit >= 0 and (bool(_gt) or (
                        tgt_key is not None and f"{tgt_key}_pos" in obs
                        and in_zone(np.asarray(obs[f"{tgt_key}_pos"]))
                        and resting_static()))
                    _zone_oks.append(bool(zone_ok)); _hits.append(int(hit))
                if _fail:
                    continue
                zone_ok = bool(_zone_oks) and all(_zone_oks)
                hit = min(_hits) if _hits and min(_hits) >= 0 else -1
                # ★ 教師プール163,869stepでの厳密±1.0の出現は0.0009%。1stepでもあれば
                #   人工的な飽和なので棄却する(点質量を作らせない構造的な歯止め)
                if acts and float(np.max(np.abs(np.asarray(acts, np.float32)[:, :3]))) >= 1.0:
                    zone_ok = False; n_rail += 1
                # ★ 公式(pipeline/rollout.py)は毎stepの最大変位で判定する。最終フレーム
                #   だけ見る旧実装は、押して戻った物体を見逃していた。保存する区間で見る。
                col = any(v > 0.001 for v in dmax.values())
                # (切り詰めは不要。上で hit+6 に到達した時点で再生を止めている)
                if len(acts) > a.max_steps:            # 評価horizon(300)を超える本は毒
                    n_long += 1
                    if os.environ.get("PARC_GATE_DEBUG") and tgt_key is not None and f"{tgt_key}_pos" in obs and zc is not None:
                        _po = np.asarray(obs[f"{tgt_key}_pos"], np.float32)
                        _gq = np.asarray(obs["robot0_gripper_qpos"]); _mv = float(np.linalg.norm(_po - p_start.get(tgt_key, _po)))
                        print(f"    [dev] slip={_slip}", flush=True)
                        print(f"    長すぎ obj移動={_mv*100:.1f}cm 指幅={_gq[0]-_gq[1]:.4f} steps={len(acts)} released={_released} wp={_wp}/{len(_wps)} "
                              f"dxy={float(np.hypot(_po[0]-zc[0], _po[1]-zc[1]))*100:.1f}cm dz={float(_po[2]-zc[2])*100:.1f}cm "
                              f"amp最小(直近30)={min(_amp_hist[-30:]) if _amp_hist else -1:.2f}", flush=True)
                    continue
                if not (zone_ok and not col):
                    n_gate += 1
                    # ★ 却下の**理由**を残す。監査で「ミス距離が保存されていないので
                    #   ゾーンを緩めたら何本増えるか測れない」と指摘された箇所。
                    #   系統的なオフセットなのか散らばりなのかは、これが無いと分からない。
                    if os.environ.get("PARC_GATE_DEBUG") == "1":
                        _p = np.asarray(obs.get(f"{tgt_key}_pos", [9, 9, 9])) if tgt_key else None
                        _c = zc if zc is not None else (p_start.get(tgt_key) if tgt_key else None)
                        _dx = abs(_p[0] - _c[0]) * 100 if (_p is not None and _c is not None) else -1
                        _dy = abs(_p[1] - _c[1]) * 100 if (_p is not None and _c is not None) else -1
                        print(f"    却下 hit={hit} goal_true={_gt} static={resting_static()} "
                              f"|dx|={_dx:.1f}cm |dy|={_dy:.1f}cm 半幅={gz[1]*100 if gz else -1:.1f} "
                              f"衝突={col} steps={len(acts)}", flush=True)
                if zone_ok and not col:
                    eps_out[n_ep] = (front, wrist, states, acts,
                                     {"ep": n_ep, "src_ep": i, "back": round(back, 4),
                                      "steps": len(acts),
                                      # ★ 監査が「未確認」に挙げた項目。追加コストほぼゼロ。
                                      #   どちらの受入枝で通ったか / 解放時に物体が机面から
                                      #   何m上にあったか / 解放step。これが無いと、あとから
                                      #   「落として当たった」と「置いた」を区別できない。
                                      "goal_true": (None if _gt is None else bool(_gt)),
                                      "rel_step": (int(hit) if hit >= 0 else -1),
                                      "rel_dz": (round(float(
                                          np.asarray(obs[f"{tgt_key}_pos"])[2] - zc[2]), 4)
                                          if (tgt_key and f"{tgt_key}_pos" in obs
                                              and zc is not None) else None)})
                    n_ep += 1; n_ok += 1
            except Exception as ex:
                print(f"    再生失敗 {type(ex).__name__}: {str(ex)[:50]}", flush=True)
        env.close()
        if eps_out:
            payload = {"meta": json.dumps({
                "task_id": rev_tid, "category": "Track3 Reversal",
                "instruction": rev_ins, "src_task": m["task_id"],
                "src_pool": a.pool, "harvest": f"reverse_v1_n{a.noise}" if a.noise > 0 else "reverse_v1",
                "episodes": [v[4] for v in eps_out.values()]})}
            for k, (fr, wr, st, ac, _) in eps_out.items():
                payload[f"front_{k}"] = np.asarray(fr, dtype=object)
                payload[f"wrist_{k}"] = np.asarray(wr, dtype=object)
                payload[f"state_{k}"] = np.asarray(st, np.float32)
                payload[f"action_{k}"] = np.asarray(ac, np.float32)
            np.savez_compressed(out / out_name, **payload)
        el = time.time() - t0
        print(f"[{fi}/{len(files)}] 採取 {n_ok}/{n_try} ({100*n_ok/max(n_try,1):.0f}%) "
              f"{el/fi:.1f}秒/ファイル", flush=True)
    print(f"却下内訳: 第1相failed {n_nodone} / サーボ {n_servo} / 長すぎ {n_long} / ゲート {n_gate} / ゾーン不明 {n_nozone} / 飽和棄却 {n_rail}")
    print(f"=== 反転採取 {n_ok}/{n_try} → {out} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
