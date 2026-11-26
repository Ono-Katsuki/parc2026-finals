---
license: other
license_name: mixed-see-readme
license_link: LICENSE.md
task_categories: [robotics]
tags: [libero, libero-plus, robot-learning, manipulation]
---
# LIBERO / LIBERO-plus ロールアウトとデモ

LIBERO / LIBERO-plus のシミュレータで集めた操作の記録(npz)です。学習用のデモと、方策の評価時のロールアウト(成功・失敗の両方)を含みます。**出所ごとにライセンスが異なります。利用の前に [LICENSE.md](LICENSE.md) を読んでください。**

| フォルダ | 中身 |
|---|---|
| `pool_mac_t12`・`pool_mac_t12_rb` | 学習用に集めた方策のロールアウト |
| `pool_teacher_sft` | 特権情報を使うスクリプト教師が、上のロールアウトの途中から続けたデモ(1 ファイル 1 エピソード) |
| `sft_eval`・`runs_rp` | 方策の評価のロールアウト |
| `pools/` | 学習用プール(`pools/_unused/` は不採用のもので、`defective`・`servo` は不具合や品質の理由で外したデータです) |
| `results/` | 方策の評価のロールアウトと 逆向き課題のデモ |
| `t3lite/` | 小型モデルの学習に使った観測と特徴 |
| `mac/` | 学習用プール・デモと、方策の評価のロールアウト |

フォルダ別の説明(作り方・件数・成否・注意・ライセンス)は [DATASETS.md](DATASETS.md) にあります。

## 形
- `front_<i>` / `wrist_<i>`: 画像の圧縮列(uint8)。`state_<i>`・`joint_<i>`・`action_<i>`: 状態・関節・行動。i はエピソード番号(項目はファイルにより異なります)。
- `meta`: JSON の文字列(タスク名・指示文・カテゴリ・成否・衝突など)。`numpy.load(path, allow_pickle=False)` で読めます。
- 一部のファイルには、画像が真っ黒なエピソードがあります(分かっている範囲は DATASETS.md の注意欄)。
- 成功・衝突の判定は収集時のスクリプトによるもので、公式のスコアではありません。重みは含みません。
