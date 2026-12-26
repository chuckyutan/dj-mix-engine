# dj-mix-engine

手持ちの音源から、1本のDJミックスを作るツールです。構成は JSON に書き、全体を一度に書き出します。

[English](README.md)

どの曲をどの順に流し、どう次の曲へ渡すかを書くと、曲を解析し、拍を1つのグリッドに
揃え、ミックス全体を1つの FLAC に書き出します。書き出した後は、音の穴、キックの重なり、
テンポの揺れ、低音の急な入りなどを測って報告します。数値を直して、また書き出せます。

コマンドだけでも使えますが、Claude Code や Codex のようなコーディングエージェントに
任せる使い方も想定しています。聴いた感想を伝えると、エージェントが構成を直します。

- **使うのは実際の音源だけ。** 切る、フィルタをかける、伸縮する、重ねる。音の生成はしません。
- **作り直せる。** ミックスは「元の曲 + JSON」で決まります。
- **測るのは道具、決めるのは人。** 点検は不具合を測るだけで、良し悪しは判定しません。

## 試す

必要なもの: Python 3.10 以上、ffmpeg、rubberband。

```bash
# macOS(Apple Silicon、macOS 15 以上)
brew install ffmpeg rubberband

# Debian / Ubuntu(x86-64)
sudo apt install ffmpeg rubberband-cli
```

```bash
git clone https://github.com/chuckyutan/dj-mix-engine.git
cd dj-mix-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
dj-mix doctor
dj-mix demo
```

`dj-mix demo` は1分ほどで終わります。短いテクノを3曲合成するので、音源は要りません。
できた2本を `projects/demo/renders/final/` で聴き、`projects/demo/recipes/configs/` の
JSON を書き換えてもう一度実行すると、変化を確かめられます。

Windows には対応していません。

## 自分の曲で作る

```bash
dj-mix new night-drive
cp ~/Music/*.flac projects/night-drive/tracks/used/
dj-mix analyze    --project night-drive --missing
dj-mix grid-refit --project night-drive
```

続いて `projects/night-drive/recipes/configs/_arc_spec.json` に構成を書き、書き出します。
書き方の例と残りのコマンドは [README.md](README.md#mix-your-own-tracks) に、繋ぎの設計は
[docs/beatmatch.md](docs/beatmatch.md)(英語)にあります。

## 3つの作り方

| | 向いている曲 | テンポ | コマンド |
|---|---|---|---|
| **Beatmatch** | テクノ、ハウスなどキックが一定の曲 | 全曲を1つのグリッドに合わせる | `dj-mix beatmatch` |
| **Ambient** | ビートの無い曲 | 各曲の元のまま | `dj-mix gen-recipes` → `dj-mix ambient` |
| **Liveset** | 曲の境目を感じさせない長い1本 | レコードのように速さを変える | `dj-mix liveset` |

ステム分離を使う場合は `pip install -e ".[stems]"` で PyTorch と Demucs を追加します。

## 注意

- 自分のプロジェクトと `data/` は git に入りません。`DJ_MIX_HOME` で別の場所にも置けます。
- 権利のある音源だけを使い、公開してください。

## ライセンス

[AGPL-3.0](LICENSE)
