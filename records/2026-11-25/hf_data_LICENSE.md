# ライセンスと出所

このデータセットは出所の異なるデータの集まりで、全体に 1 つのライセンスは付けていません。第三者の権利はそれぞれの条件に従います。以下は公式の表記を 2026-11-25 に確認した内容の整理で、法的助言ではありません。

| 出所 | 該当するもの | 条件 |
|---|---|---|
| LIBERO のコード | シミュレータ・タスク定義 | MIT License |
| **LIBERO のデータセット(人手デモ)** | 人手デモの再生・逆再生・区間の借用を含むもの(名前に `human` の無いプールにもあります。区分は DATASETS.md) | **CC BY 4.0**(表示: LIBERO, Liu et al., 2023。行動列を再生・時間変換・変種へ転移するなどの改変をしています) |
| LIBERO-plus | 摂動つきのタスク・素材で描画した画像 | Hugging Face `Sylvest/LIBERO-plus` の表記は MIT(GitHub のリポジトリには LICENSE ファイルがありません) |
| OpenVLA-OFT 系の方策のロールアウト | OpenVLA-OFT 系の方策が動かしたもの(`mac/` のロールアウトを含む。区分は DATASETS.md) | 元の重み `Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata` の表記は MIT、土台は Llama 2。Llama 2 Community License 1.b.v は、Llama Materials の出力を Llama 2 とその派生以外の大規模言語モデルの改良に使うことを禁じています |
| π₀.₅ 系の方策のロールアウト | π₀.₅ 系の方策が動かしたもの(`mac/` のロールアウトを含む。区分は DATASETS.md) | 元の重み `lerobot/pi05_libero_finetuned_v044` は Gemma Terms of Use。同規約では Output 自体は Model Derivative に当たりません(1.1(e))が、Output を使って Gemma と同様に動くモデルを学習すると Model Derivative になり得ます。利用は Gemma Prohibited Use Policy の対象です |
| LIBERO-plus の LeRobot 形式データ | `t3lite/data/t3lite_refd/pool_pick.npz` の特徴の材料の一部(元の画像・行動は含みません) | Hugging Face `Sylvest/libero_plus_lerobot` の表記は MIT |
| DINOv2 の特徴 | `t3lite/data/t3lite_refd/` の `dino*.npz`・`near*.npz`・`pool_pick.npz` | `facebook/dinov2-small` の表記は Apache-2.0 |
| Qwen を使う小型方策のロールアウト | `mac/t2eval/res_t3kzps_t1` | `Qwen/Qwen3.5-0.8B` の表記は Apache-2.0 |
| 作者の寄与(スクリプト教師の行動、選別、整形、メタデータ) | 上記以外の部分 | CC BY 4.0(表示: Katsuki Ono, PARC2026) |

- 1 つのファイルに複数の出所が混ざることがあります(例: 方策のロールアウトをスクリプト教師が引き継いだもの)。その場合は、該当するすべての条件に従ってください。
- どの方策によるものかが `meta` に記録されていないファイルがあります(例: `mac/calib_data`・`mac/eval_ckpt_1000`・`mac/eval_far_ckpt_*`・`mac/eval_col800_hot`)。判別できないものは、OpenVLA-OFT 系・π₀.₅ 系・LIBERO データセット(CC BY 4.0 の表示)のすべての条件があるものとして扱ってください。フォルダごとの区分は [DATASETS.md](DATASETS.md) にあります。
- 権利上の問題に気付いた場合は、このリポジトリの Community から連絡してください。

## 参考
- LIBERO: https://github.com/Lifelong-Robot-Learning/LIBERO
- LIBERO-plus: https://github.com/sylvestf/LIBERO-plus
- Gemma Terms of Use: https://ai.google.dev/gemma/terms
- Llama 2 Community License: https://github.com/meta-llama/llama/blob/main/LICENSE
