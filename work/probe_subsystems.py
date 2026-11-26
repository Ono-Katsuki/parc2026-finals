#!/usr/bin/env python3
"""失敗の原因を「目 / 頭 / 手」に切り分ける（学習不要・MPS・費用ゼロ）。

    venv/bin/python work/probe_subsystems.py [状態数=24]

π₀.₅ は **PaliGemma（視覚+言語）→ gemma_expert（行動、flow matching）** という構成なので、
壊れうる場所が 3 つある。**全部 forward だけで測れる。**

| | 何を測るか | 壊れているときの症状 |
|---|---|---|
| **目** | clean 画像と劣化画像の視覚埋め込みのコサイン類似度（`probe_vision.py`） | 劣化で類似度が崩れる |
| **頭** | 指示文を別タスクのものに差し替えたとき、行動がどれだけ変わるか | **変わらない**＝言語を読んでいない |
| **手** | 同じ観測で flow の乱数だけ変えたとき、行動がどれだけばらつくか | ばらつく＝「どうすべきか決まっていない」 |

## 「頭」の測り方 — 観測を変えたときと比べる

指示文を変えて行動が動いても、それだけでは「言語を使っている」以上のことは言えない。
**観測を変えたときの変化量と比べる**ことで、相対的な感度が出る。

    d_lang / d_obs  が 0 に近い → 画像だけで動いていて、指示文はほぼ無視されている

LIBERO は「机の上に目立つ物が 1 つ」という場面が多く、**指示を読まなくても正解できてしまう**
可能性がある。Language Instructions は評価の 1 カテゴリ（我々は 70.0%）なので、ここは実利がある。

## 「手」の測り方 — 成功した状態と失敗した状態で比べる

flow matching は推論のたびに乱数を引くので、**同じ観測でも出力がばらつく**。
このばらつきを、成功エピソードの状態と失敗エピソードの状態で比較する。

- **失敗側でばらつきが大きい** → 「どうすべきか決まっていない」（判断の問題）
- **失敗側でもばらつきが小さい** → **自信を持って間違えている**（目か頭の問題。手は無実）

**これは相関の観測であって因果の証明ではない。**「失敗する状態は難しい状態でもある」ので、
ばらつきが大きいことが失敗の原因とは限らない。切り分けの出発点として使う。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="1", TORCHDYNAMO_DISABLE="1",
                  TORCH_COMPILE_DISABLE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_CACHE="/tmp/mpsw/model_weights/hf_cache",
                  HF_HOME="/tmp/mpsw/model_weights/hf_cache")

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "work/repack/vendor"))
sys.path.insert(0, str(R / "work"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dpo_data_loader import load_episodes  # noqa: E402

POLICY = "/tmp/mpsw/model_weights/policy"
N_STATE = int(sys.argv[1]) if len(sys.argv) > 1 else 24
N_SEED = 4          # 「手」の測定で、同じ観測を何回サンプルするか


def load_policy(dev: str):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    pol = PI05Policy.from_pretrained(POLICY).to(dev)
    pre, _ = make_pre_post_processors(
        pol.config, POLICY,
        preprocessor_overrides={"device_processor": {"device": dev}},
        postprocessor_overrides={"device_processor": {"device": dev}})
    pol.eval()
    return pol, pre


def make_batch(pre, dev, front, wrist, state, task: str):
    """推論と同じ前処理（180 度回転 → CHW → [0,1]）。ここを揃えないと分布がずれる。"""
    b = {"observation.images.image":
         torch.as_tensor(np.transpose(front[::-1, ::-1], (2, 0, 1))[None].astype(np.float32) / 255.0),
         "observation.images.image2":
         torch.as_tensor(np.transpose(wrist[::-1, ::-1], (2, 0, 1))[None].astype(np.float32) / 255.0),
         "observation.state":
         torch.as_tensor(np.concatenate([state[:3], state[3:6], state[7:9]])[None].astype(np.float32)),
         "task": [task]}
    b = pre(b)
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}


def act(pol, batch, seed: int) -> np.ndarray:
    """行動チャンクを 1 本サンプルする。**seed を固定しないと比較にならない。**"""
    torch.manual_seed(seed)
    if batch["observation.state"].device.type == "mps":
        torch.mps.manual_seed(seed)
    with torch.no_grad():
        a = pol.predict_action_chunk(batch)
    return a[0].float().cpu().numpy()          # (chunk, 7)


def main() -> int:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    eps = load_episodes(R / "work/dpo_data")
    ok = [e for e in eps if e.success]
    ng = [e for e in eps if not e.success]
    if not ok or not ng:
        raise SystemExit("★ 成功・失敗の両方が要る")
    print(f"エピソード {len(eps)}（成功 {len(ok)} / 失敗 {len(ng)}）/ device={dev}")

    print("方策を読み込み中（7.5GB、約 2 分）…")
    pol, pre = load_policy(dev)
    rng = np.random.default_rng(20260811)

    # ---------------------------------------------------------------- 頭
    # 同じ観測に対して「正しい指示」と「別の指示」を与え、行動の差を測る。
    # 比較対象として「別の観測 × 正しい指示」の差も測る（感度の基準）。
    #
    # ★ 差し替え先は **同一シーンで対象物だけが違う指示** を優先する。
    # ランダムな別タスクの指示（「引き出しを開けて」等）に替えれば行動が変わるのは当然で、
    # テストとして簡単すぎる。LIBERO-object は同じ画像に 10 物体が写っており、
    # 「alphabet soup を取れ」と「ketchup を取れ」を区別できるかが言語接地の本質。
    import re as _re
    TGT = _re.compile(r"pick_up_the_(.+?)_and_place_it_in_the_basket")
    obj_eps = [e for e in ok if TGT.search(e.task)]
    by_tgt: dict[str, list] = {}
    for e in obj_eps:
        by_tgt.setdefault(TGT.search(e.task).group(1), []).append(e)
    hard = len(by_tgt) >= 2
    print(f"\n■ 頭（言語の接地）— 状態 {N_STATE} 点"
          + (f" / 同一シーン {len(by_tgt)} 物体で差し替え（難）" if hard
             else " / 別タスクの指示で差し替え（易）"))
    d_lang, d_obs = [], []
    pool_h = obj_eps if hard else ok
    pick = rng.choice(len(pool_h), min(N_STATE, len(pool_h)), replace=False)
    for i in pick:
        e = pool_h[int(i)]
        d = e.load_step(int(rng.integers(0, max(1, e.steps))))
        if hard:
            # 同一シーン・別対象物の指示（画像はそのまま）
            me = TGT.search(e.task).group(1)
            others = [t for t in by_tgt if t != me]
            other = by_tgt[others[int(rng.integers(len(others)))]][0]
        else:
            other = eps[int(rng.integers(0, len(eps)))]
            for _ in range(10):
                if other.instruction != e.instruction:
                    break
                other = eps[int(rng.integers(0, len(eps)))]
        # 別の観測（同じタスクの別ステップ）
        d2 = e.load_step(int(rng.integers(0, max(1, e.steps))))

        a0 = act(pol, make_batch(pre, dev, d["front"], d["wrist"], d["state"], e.instruction), 0)
        aL = act(pol, make_batch(pre, dev, d["front"], d["wrist"], d["state"], other.instruction), 0)
        aO = act(pol, make_batch(pre, dev, d2["front"], d2["wrist"], d2["state"], e.instruction), 0)
        d_lang.append(np.abs(a0 - aL).mean())
        d_obs.append(np.abs(a0 - aO).mean())
    dl, do = float(np.median(d_lang)), float(np.median(d_obs))
    print(f"  指示文を別タスクのものに替えたときの行動変化 : {dl:.4f}")
    print(f"  観測を同タスクの別ステップに替えたときの変化 : {do:.4f}")
    print(f"  比 d_lang / d_obs = {dl/do:.3f}")
    print("    0 に近い → 画像だけで動いており指示文を読んでいない"
          "（Language Instructions を鍛える余地あり）")
    print("    0.5 以上 → 言語は効いている（ただし正しく接地しているかは別問題）")

    # ---------------------------------------------------------------- 手
    # 同じ観測で flow の乱数だけ変え、出力のばらつきを見る。成功状態と失敗状態で比べる。
    print(f"\n■ 手（行動の決まり具合）— 各 {N_STATE//2} 点 × {N_SEED} サンプル")
    res = {}
    for label, pool in (("成功した状態", ok), ("失敗した状態", ng)):
        sp = []
        for i in rng.choice(len(pool), min(N_STATE // 2, len(pool)), replace=False):
            e = pool[int(i)]
            d = e.load_step(int(rng.integers(0, max(1, e.steps))))
            b = make_batch(pre, dev, d["front"], d["wrist"], d["state"], e.instruction)
            A = np.stack([act(pol, b, s) for s in range(N_SEED)])   # (N_SEED, chunk, 7)
            sp.append(A.std(axis=0).mean())        # 乱数間の標準偏差
        res[label] = float(np.median(sp))
        print(f"  {label}: 行動のばらつき（乱数間 std）中央値 {res[label]:.4f}")
    r = res["失敗した状態"] / max(res["成功した状態"], 1e-9)
    print(f"  比 失敗/成功 = {r:.3f}")
    print("    1 より大きい → 失敗する場面では「どうすべきか決まっていない」（判断の問題）")
    print("    1 前後       → 自信を持って間違えている（目か頭の問題。手は無実）")

    print("\n※ どれも相関の観測であって因果の証明ではない。"
          "「失敗する状態は難しい状態でもある」ので、切り分けの出発点として使う。")
    print("※ 目の測定は work/probe_vision.py（劣化画像との埋め込み類似度）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
