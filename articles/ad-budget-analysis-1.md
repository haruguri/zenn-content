---
title: "店舗×週データでWeb広告の追加予算を配分する（1）EDAと素朴な回帰分析"
emoji: "📊"
type: "tech"
topics: ["Python", "データ分析", "回帰分析", "統計学", "因果推論"]
published: false
---

実務のマーケティング分析でよくある「来期の追加予算をどの店舗にいくら配るか」という意思決定を題材に、先日公開した人工データセット（`ad-budget-v1`）をPythonで実際に分析していく連載です。

このデータセットはあらかじめ裏側のモデルを固定して生成してあるため、自分が組んだモデルから導いた配分案をサイトの提出フォームに入れると、裏側のモデルのもとで実際にどれだけ売上・利益が動いたか、自分の見込みとどれだけずれたかを数値で確認できます。

全3回のうち、第1回のこの記事では**裏側の構造の種明かし（ネタバレ）は一切しません**。まずは手元のCSVと依頼文・聞き取りメモの前提だけを使ってデータの概観（EDA）を確認し、「素朴な単回帰」と「説明変数をすべて入れた重回帰」の2通りで配分案を作って提出するところまでを動かします。

まだデータを触っていない方は、第2回以降を読む前にぜひ手元のPythonやRで自分の結論を出して提出してみてください。

- **データ一式（GitHub Releases）**：`ad-budget-case-v1_problem_ja.zip`
  https://github.com/haruguri/ad-budget-decision-case/releases/tag/v1.0.0
- **ケース詳細・提出ページ（IntereStat）**
  https://www.interestat.jp/datasets/ad-budget-v1?utm_campaign=reg_dataset_v1&utm_source=zenn&utm_medium=article&utm_content=analysis_part1

## ケースの設定と手元のファイル

題材は、ドラッグストアチェーンにおける来期のWeb広告予算（週あたり最大300万円の追加枠）の配分です。問題用のzipを展開すると、以下の3ファイルが入っています。

- `store_ad_sales.csv`：店舗×週の実績データ（2025年1月〜2026年12月の104週分）
- `01_request_and_notes.md`：販促企画担当からの依頼文と、関係部署からの聞き取りメモ（8項目）
- `02_codebook.md`：各列の定義と単位

求められている提案は次の3点です。

1. そもそもWeb広告を増額すべきかどうか
2. 増額する場合、平時の出稿水準に対して、どの店舗（または店舗群）に週あたりいくら追加予算を上乗せするか（合計300万円以内）
3. その追加配分によって、広告費を差し引いた後の粗利（純増益）が週あたりいくら増えると見込むか

## データの読み込みと基礎集計（EDA）

まずは `store_ad_sales.csv` を読み込み、行数・欠損・列の構成を確認します。金額（`ad_spend` と `weekly_sales`）の単位はいずれも「万円」です。

```python
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

df = pd.read_csv("store_ad_sales.csv", parse_dates=["week_start_date"])
print(f"行数: {len(df)}, 列数: {df.shape[1]}")
print(f"店舗数: {df['store_id'].nunique()}, 週数: {df['week_start_date'].nunique()}")
print("\n欠損値の数:")
print(df.isna().sum())
df.head()
```

```text
行数: 2046, 列数: 9
店舗数: 22, 週数: 104

欠損値の数:
store_id           0
week_start_date    0
region             0
store_type         0
floor_sqm          0
ad_spend           0
promo_flyer        0
customer_count     0
weekly_sales       0
dtype: int64
```

欠損値は1つもありませんが、ここで1つ引っかかる点があります。22店舗 × 104週であれば `22 × 104 = 2,288行` あるはずなのに、実際のレコード数は **2,046行** です。

店舗ごとの稼働週数と、最初・最後の週を集計してみます。

```python
store_span = (
    df.groupby(["store_id", "region", "store_type", "floor_sqm"])
    .agg(
        weeks=("week_start_date", "count"),
        first_week=("week_start_date", "min"),
        last_week=("week_start_date", "max"),
        mean_ad=("ad_spend", "mean"),
        mean_sales=("weekly_sales", "mean"),
    )
    .reset_index()
)
store_span[["mean_ad", "mean_sales"]] = store_span[["mean_ad", "mean_sales"]].round(1)
print(store_span[store_span["weeks"] < 104].to_string(index=False))
```

```text
store_id region store_type  floor_sqm  weeks first_week  last_week  mean_ad  mean_sales
     S07  north       mall        420     26 2025-01-06 2025-06-30     26.5      1576.8
     S14   west   roadside        860     26 2026-07-06 2026-12-28     56.2      2048.9
     S15   west   roadside        520     18 2026-08-31 2026-12-28     40.6      1367.8
```

104週すべて揃っていない店舗が3つあります。

- `S07`：2025年6月末でレコードが終わっており、現在は閉店しています（そのため、来期の追加予算の配分対象は `S07` を除いた**営業中21店舗**になります）。
- `S14`・`S15`：2026年夏からレコードが始まっている新規出店店舗です。

### 時系列の推移を眺める

次に、チェーン全体の週次売上合計と営業店舗数の推移、および新規出店・閉店店舗を含む店舗別の売上推移をプロットしてみます。

![週次の全店売上・営業店舗数と一部店舗の売上推移](/images/ad-budget-analysis-1/fig1.png)

左のグラフで営業店舗数（破線）と重ねて見ると、全店売上のベースラインが2025年7月に一段下がり、2026年7月・9月に階段状に上がっているのは、`S07` の閉店と `S14`・`S15` の新規出店によるものだと分かります。それとは別に、毎年年末にかけて大きな売上の山があることや、右のグラフで新規出店した `S14`・`S15` のオープン直後の数週間に売上の大きな跳ね上がりがあることも見て取れます。

### 広告費と売上の散布図

続いて、今回の主役であるWeb広告費（`ad_spend`）と週間売上（`weekly_sales`）の散布図を描きます。

![広告費と週間売上の散布図（全体）](/images/ad-budget-analysis-1/fig2.png)

全体で見ると、広告費が大きい週ほど売上も高く、きれいな右肩上がりの関係に見えます。

念のため、立地区分（`store_type`：`roadside` / `mall`）で色分けした散布図も並べて置いておきます。

![広告費と週間売上の散布図（store_type別）](/images/ad-budget-analysis-1/fig3.png)

## 利益判断の前提（損益分岐ライン）

モデリングに入る前に、「広告費を1万円増やしたとき、売上がいくら増えれば黒字になるのか」を確認しておきます。

CSVの列には売上（`weekly_sales`）と広告費（`ad_spend`）しかなく原価の列はありませんが、同梱の `01_request_and_notes.md`（聞き取りメモ）に経理からの前提として**平均粗利率は30%**と記載されています。

売上が $\Delta Y$ 万円増えたときに増える粗利は $0.30 \times \Delta Y$ 万円です。追加した広告費 $\Delta X$ 万円を差し引いた純増益がプラスになる条件は次のとおりです。

$$0.30 \Delta Y - \Delta X > 0 \iff \frac{\Delta Y}{\Delta X} > \frac{1}{0.30} \approx 3.33$$

広告費を1万円追加したとき、売上が **3.33万円** より多く増えるなら増額した方が利益が増え、3.33万円に届かないなら広告費倒れ（赤字）になります。

## 素朴なモデル①：単回帰分析

まずは一番シンプルな出発点として、2,046行すべてを使って `weekly_sales` を `ad_spend` だけで説明する単回帰モデルを当てはめてみます。

```python
m_simple = smf.ols("weekly_sales ~ ad_spend", data=df).fit()
print(m_simple.summary().tables[1])
print(f"R-squared: {m_simple.rsquared:.3f}")
```

```text
==============================================================================
                 coef    std err          t      P>|t|      [0.025      0.975]
------------------------------------------------------------------------------
Intercept   1454.1279     10.127    143.593      0.000    1434.268    1473.988
ad_spend      11.4357      0.190     60.293      0.000      11.064      11.808
==============================================================================
R-squared: 0.640
```

`ad_spend` の回帰係数は **11.4357**（$p < 0.001$）と推定されました。

この係数をそのまま「広告費を1万円増やしたときの売上増加額」と解釈すると、損益分岐の3.33万円を大きく上回っています。1万円の追加出稿につき粗利が `11.4357 × 0.30 ≈ 3.431万円` 増え、広告費1万円を引いても **+2.431万円の純増益** が出る計算です。

直線モデルではどこまで増やしても傾きが一定なので、「上限の300万円まで使い切るのが最適」という結論になります。営業中の21店舗に対して、これまでの平均広告費の比率で300万円を按分する配分案を作ってみます。

```python
active_df = df[df["store_id"] != "S07"]
ad_share = active_df.groupby("store_id")["ad_spend"].mean()
alloc_simple = (300.0 * ad_share / ad_share.sum()).round(1)
# 丸め誤差を最大店舗で調整して合計300.0万円に揃える
alloc_simple.loc[alloc_simple.idxmax()] = round(
    alloc_simple.loc[alloc_simple.idxmax()] + (300.0 - alloc_simple.sum()), 1
)

expected_profit_simple = 300.0 * (m_simple.params["ad_spend"] * 0.30 - 1.0)
print(f"配分合計: {alloc_simple.sum():.1f} 万円/週")
print(f"見込みの純増益: +{expected_profit_simple:.1f} 万円/週")
```

```text
配分合計: 300.0 万円/週
見込みの純増益: +729.2 万円/週
```

300万円を配り切ったときの**見込みの純増益は +729.2万円/週**という非常に景気のいい数字になりました。

## 素朴なモデル②：手元の説明変数をすべて入れた重回帰

もっとも、単回帰では売場面積や立地、チラシの有無などを一切考慮していません。「他の変数を統制していないから過大に見えているのではないか」と考え、CSVに入っている説明変数をすべて投入した重回帰モデルを回してみます（時期の違いも月ダミーで入れます）。

```python
df["month"] = df["week_start_date"].dt.month
m_full = smf.ols(
    "weekly_sales ~ ad_spend + customer_count + floor_sqm + promo_flyer"
    " + C(store_type) + C(region) + C(month)",
    data=df,
).fit()

print(f"R-squared: {m_full.rsquared:.4f}")
cols_show = [
    "Intercept",
    "C(store_type)[T.roadside]",
    "C(month)[T.12]",
    "ad_spend",
    "customer_count",
    "floor_sqm",
    "promo_flyer",
]
summary_df = pd.DataFrame({
    "coef": m_full.params[cols_show],
    "std err": m_full.bse[cols_show],
    "t": m_full.tvalues[cols_show],
    "P>|t|": m_full.pvalues[cols_show],
})
print(summary_df.round(4).to_string())
```

```text
R-squared: 0.9749
                               coef  std err        t   P>|t|
Intercept                  141.1261  15.4064   9.1602  0.0000
C(store_type)[T.roadside]  -19.2775   5.2949  -3.6408  0.0003
C(month)[T.12]              52.2351   6.4418   8.1087  0.0000
ad_spend                     0.5146   0.0865   5.9474  0.0000
customer_count               0.1588   0.0020  79.4060  0.0000
floor_sqm                    0.1210   0.0119  10.1832  0.0000
promo_flyer                 -5.2690   2.7498  -1.9161  0.0555
```

決定係数 $R^2$ は **0.9749** まで一気に跳ね上がり、売上の変動を非常に高い精度で説明できているように見えます。

ところが、`ad_spend` の係数を見ると **0.5146**（95%信頼区間：0.345〜0.684）まで落ち込んでいます。広告費を1万円足しても売上が約0.51万円、粗利にして `0.5146 × 0.30 ≈ 0.15万円` しか増えず、1万円の広告費を到底回収できません。

この重回帰モデルを信じるなら、損益分岐の3.33万円を大幅に下回っているため、**「どの店舗にも追加配分しない（全員0万円・増額見送り、見込みの純増益 0万円）」**が合理的な判断になります。

## 提出フォームに入れて実行結果を確認する

同じデータから「300万円フル配分で週+729.2万円の利益」と「採算割れのため増額見送り（0万円）」という正反対の結論が出てしまいました。

この2つの配分案を、[ケース詳細ページ](https://www.interestat.jp/datasets/ad-budget-v1?utm_campaign=reg_dataset_v1&utm_source=zenn&utm_medium=article&utm_content=analysis_part1)の「結論を提出する」フォーム（一括貼り付けタブ）に入れて、裏側のモデルでの実行結果を確認してみます。

```python
# 一括貼り付け用のテキスト出力（単回帰案）
for sid, val in alloc_simple.items():
    print(f"{sid}, {val:.1f}")
```

2つの案をそれぞれ提出した結果がこちらです。

| モデル | 配分した予算 | 見込みの純増益 | 実際の純増益 | 差（実際 − 見込み） | 追加配分で赤字になった店舗 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ① 単回帰（予算比按分） | 300.0 万円 | +729.2 万円 | **−100.3 万円** | −829.5 万円 | 12 店舗 |
| ② 全変数重回帰（見送り） | 0.0 万円 | 0.0 万円 | **0.0 万円** | 0.0 万円 | 0 店舗 |

単回帰の結論に従って300万円を配ると、実際の売上増加額こそ週+665.8万円あったものの、粗利（30%）から広告費300万円を引いた純増益では、週729万円の黒字どころか**週100万円の純損失（広告費倒れ）**になってしまいました。営業中21店舗のうち12店舗で追加配分が赤字になっています。

一方、決定係数0.97超の全変数重回帰に従って増額を見送れば赤字は出ませんが、本来得られるはずだった利益の増加機会を丸ごと逃している可能性があります。

## 次回に向けて：機械学習モデルなら解決するのか？

ここまでの結果を振り返ると、2つの疑問が残ります。

1. なぜ単回帰では傾きが `11.4` にもなり、それを信じて配ると週100万円もの赤字（21店中12店で赤字）になるのか
2. なぜ説明変数をすべて入れて $R^2 = 0.9749$ まで当てはまりを良くした重回帰で、広告の効果が消えてしまったのか

「線形回帰で変数をそのまま直線で当てはめているのが悪いのではないか。非線形な関係も交互作用も自動で捉えられる決定木系の機械学習モデル（ランダムフォレストなど）を使えば、もっと正確に効果を見積もれるのではないか」と考えた方もいるかもしれません。

次回の第2回では、このデータにランダムフォレストを適用し、交差検証の切り方による予測精度の違いと、予測精度の高い機械学習モデルで予算配分を決めたときに何が起きるのかを検証します。

次回からはデータの構造や聞き取りメモの中身に踏み込んでいくため、まずはその前に問題データとメモを手元で眺め、ご自身の配分案をフォームから提出して試してみてください。

- **ケース詳細・提出ページ**
  https://www.interestat.jp/datasets/ad-budget-v1?utm_campaign=reg_dataset_v1&utm_source=zenn&utm_medium=article&utm_content=analysis_part1
