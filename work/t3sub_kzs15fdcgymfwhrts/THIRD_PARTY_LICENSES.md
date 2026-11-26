# 第三者のモデル(Track 3 提出パッケージ)

| 部品 | 置き場 | 出どころ・ライセンス | 書き換え |
|---|---|---|---|
| Qwen3.5-0.8B(Qwen team) | `model_weights/qwen`・`model_weights/qwen_place`・`model_weights/qwen_fx`・`model_weights/qwen_fx2`・`model_weights/qwen_req`(別々に追加学習した 5 本) | `Qwen/Qwen3.5-0.8B`(Hugging Face、revision `2fc06364715b967f1860aea9cf38778875588b17`)。Apache License 2.0 | **書き換えている**: 私たちの LoRA で追加学習し、重みに焼き込んだ(fp16 で保存) |
| DINOv2-small(Meta AI) | `model_weights/dinov2` | `facebook/dinov2-small`(Hugging Face、revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`)。Apache License 2.0 | 書き換えていない(凍結した画像の特徴抽出器として使う) |

Apache License 2.0 の全文は `LICENSE-Apache-2.0.txt`。

そのほかの重み(部屋の分類器・位置の補正器・種類の分類器・行動の頭など、`model_weights` の `.pt`)は、私たちが一から学習した。
学習データは、公開の LIBERO / LIBERO-plus(MIT License)の資産を使って、私たちがシミュレータの中で作った。
