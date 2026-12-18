# rankop

点ではなく、辺で書く。rank-1 作用素（Link）の算術を、行列を実体化せずに対の内積だけで行う小さなライブラリーです。

Author: Tsukamoto Chikaharu（塚元親晴）

## 概要

対 (a, b) に対して作用素は外積 T = b a^T です。T の作用・冪・合成・随伴は、対の Gram の3数（‖a‖², a·b, ‖b‖²）だけで決まります。

- T x = b (a·x)：読みは内積、書きは b の倍数
- T^n = (a·b)^(n−1) T：冪はスカラーに潰れる
- a·b = 0 でも T ≠ 0 なら T² = 0 の冪零。「1回は効く」生きたエッジ
- 随伴は対の入れ替え T* = a b^T
- 合成は1つの Link に潰れる：鎖は単一エッジになる

次元の違う空間同士の比較は、共通の相手（アンカー）への関係の列同士の内積で行います。順位はアンカーの選び方でひっくり返り得ます。その依存を、無理に共通空間へ押し込んで消すのではなく、式の中に残すのがこの書き方の要点です。

```python
from rankop import Link, rank_by_anchor

t = Link([1, 0], [0, 1])
t.apply([3, 4])        # (0.0, 3.0)
t.is_nilpotent()       # True: T != 0 but T^2 == 0

target = [1, 1]
candidates = {"A": [1, 0], "B": [0, 1]}
rank_by_anchor(target[:1], {k: v[:1] for k, v in candidates.items()})
# [('A', 1), ('B', 0)]  anchor 1 only: A wins
rank_by_anchor(target[1:], {k: v[1:] for k, v in candidates.items()})
# [('B', 1), ('A', 0)]  anchor 2 only: B wins
```

## 導入

依存なし（Python 標準ライブラリーのみ）。`rankop.py` を置いて import するだけです。

テスト：

```sh
python3 test/test_rankop.py
```

軽いテストデータは `test/data.json` にあります。

## rankop.blnk

`rankop.blnk`（379バイト）は、内積核を LNK バイナリにしたものです。必要な部品（klib）と骨を単一ファイルに含み、汎用ドライバとのプロセス通信で動きます。形式はデバイスに依存しません。ドライバと blnk のソースはこのリポジトリには含まれません。

入出力の約束（パイロット範囲）：1桁の数を空白区切りで2行入力すると、内積を10進で出力します（最大8要素）。例：`1 2 3` と `4 5 6` で `032`。

実行は汎用ドライバ `lnk-io-run` とのプロセス通信で行います（ドライバ自体はまだ配布していません）。出力はポート番号つきのバイト列で返ります。

```sh
printf '1 2 3\n4 5 6\n' | lnk-io-run rankop.blnk
# 2 48
# 2 51
# 2 50
# 2 10
```

Python から呼ぶ場合：

```python
import subprocess

out = subprocess.run(
    ["lnk-io-run", "rankop.blnk"],
    input=b"1 2 3\n4 5 6\n",
    capture_output=True,
)
result = bytes(int(line.split()[1]) for line in out.stdout.splitlines())
print(result.decode())  # 032
```

sha256: `9f3a4ea13ec8a41d3e39a65a2f16c26da90536ab6bd5c3eca747c4b223aef8a3`

## 結果

- 作用・冪・合成・随伴が対の内積だけで閉じることを、テストで確認済みです。
- アンカーの選び方で順位が逆転する例（上記）を、テストデータとして固定しています。
- blnk 核は汎用ドライバで実走確認済みです（内積 1·4+2·5+3·6=32）。
- 非正方行列のQR分解は、行列が対の和で書けている場合、実体化せずGramだけで閉じます（`experiments/qr_gram.py`）。200,000×32・対40個で相対誤差2.6e-16。境界は条件数の二乗で、cond(A)=1e6で直交性8.1e-4、1e8ではCholeskyが失敗します。

## 主張

正直な位置づけを先に書きます。ここでいう rankop 現象は、いわゆるカーネルトリックの亜種であり、分野によっては既に知られている側です。カーネルトリックでは特徴写像を実体化せず内積だけで計算が閉じます。こちらは作用素を実体化せず、対の内積だけで計算が閉じます。同型の骨格が分野ごとに別の名前で知られている、というのが位置づけです。

したがって新規性の主張は現象その物にはありません。主張は、それを説明し、分野を越えて運ぶための記法と配管（点ではなく辺を主役に書く形）の側にあります。

証明済みの事実（上記の恒等式）と、研究上の主張（記法と配管の有用性）は分けて読んでください。後者は数値実験と実物で少しずつ確かめている段階です。

## rankop_log.py（対数空間版）

`rankop_log.py` は同じ rank-1 作用素 T = alpha * u v^T を対数空間で
追う版です（numpy 依存）。冪 T^n の作用とノルムを、溢れ・潰れを
避けて log のまま持ち、死判定（alpha = 0、または n >= 2 で
v^T u = 0）を明示します。`rankop.py` の Link 版（標準ライブラリー
のみ、対そのものを持つ）と API は別で、置き換えではなく並置です。

```python
import numpy as np
from rankop_log import Op, apply_to_vector

u = np.array([1.0, 0.0])
v = np.array([0.0, 1.0])
op = Op.from_uv(2.0, u, v)
apply_to_vector(op, u, v, np.array([3.0, 4.0]))  # [8. 0.]
op.power(2).is_dead()                              # True（冪零）
```

テスト：

```sh
python3 test/test_rankop_log.py
```

## bowtie2.lnk（応用）

`bowtie2.lnk`（367バイト）は、LNK バイナリの応用として置く単一
ファイルです。完全一致 seed アライメント核で、1行目が read
（最大8塩基）、2行目以降が参照セグメント。read を含むセグメントが
ポート2へ出ます。`rankop.blnk` と同じく、必要な部品と骨を単一
ファイルに含み、汎用ドライバとのプロセス通信で動きます。ドライバと
ソースはこのリポジトリには含まれません。

sha256: `f193d841790da9f31a7c8ba19f61264e40737fd6817f6ff864f241d975b3ba08`

実行例（汎用ドライバ `lnk-io-run`、出力はポート番号つきバイト列）：

```sh
printf 'ACGT\nTTTACGT\nGGGG\nACGA\nTTTT\n' | lnk-io-run bowtie2.lnk
# 2 84
# 2 84
# 2 84
# 2 65
# 2 67
# 2 71
# 2 84
# 2 10
```

ポート2のバイト列は `TTTACGT\n`。read `ACGT` を含む参照セグメント
だけが出力され、部分一致の `ACGA` は出ません。
