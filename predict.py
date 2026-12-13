import os
import smtplib
from email.mime.text import MIMEText
import yfinance as yf
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 設定パラメータ（予算30万円以内・トップ4銘柄）
# ==========================================
STOCKS = {
    "6723.T": "ルネサスエレクトロニクス",
    "3436.T": "SUMCO",
    "6479.T": "ミネベアミツミ",
    "6337.T": "テセック",
}
BUDGET_LIMIT = 300000   # 予算上限（30万円）
THRESHOLD = 0.58        # 買いシグナル閾値（58%）
TO_EMAIL = "macray.moriya@gmail.com"
GMAIL_USER = os.environ["GMAIL_USER"]
GMAIL_PASS = os.environ["GMAIL_PASS"]

# 1. 米国S&P500 と SOX指数データを事前取得
us_sp = yf.download("^GSPC", period="4y", progress=False)
us_sox = yf.download("^SOX", period="4y", progress=False)

for d in [us_sp, us_sox]:
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)

sp_close = us_sp['Close'].copy()
sp_close.index = sp_close.index.tz_localize(None)
sp_ret = sp_close.pct_change()

sox_close = us_sox['Close'].copy()
sox_close.index = sox_close.index.tz_localize(None)
sox_ret = sox_close.pct_change()

buy_candidates = []
report_lines = []
latest_date_str = ""

# 2. トップ4銘柄を順番に分析
for ticker, name in STOCKS.items():
    try:
        jp = yf.download(ticker, period="4y", progress=False)
        if isinstance(jp.columns, pd.MultiIndex):
            jp.columns = jp.columns.get_level_values(0)

        df = jp[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        df.index = df.index.tz_localize(None)
        df['US_前日比'] = sp_ret.reindex(df.index).ffill()
        df['SOX_前日比'] = sox_ret.reindex(df.index).ffill()

        # 特徴量の作成
        df['前日比'] = df['Close'].pct_change()
        df['5日乖離率'] = (df['Close'] - df['Close'].rolling(5).mean()) / df['Close']
        df['25日乖離率'] = (df['Close'] - df['Close'].rolling(25).mean()) / df['Close']
        df['出来高変化率'] = df['Volume'].pct_change()

        delta = df['Close'].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        df['RSI'] = 100 - (100 / (1 + gain / loss))

        df['翌日終値リターン'] = (df['Close'].shift(-1) - df['Close']) / df['Close']
        df['翌日上昇'] = (df['翌日終値リターン'] > 0).astype(int)

        df_clean = df.dropna().copy()

        # 3モデル学習
        features = ['前日比', '5日乖離率', '25日乖離率', '出来高変化率', 'RSI', 'US_前日比', 'SOX_前日比']
        X_train = df_clean[features]
        y_train = df_clean['翌日上昇']

        model_lgb = lgb.LGBMClassifier(random_state=42, verbose=-1).fit(X_train, y_train)
        model_xgb = xgb.XGBClassifier(random_state=42, eval_metric='logloss').fit(X_train, y_train)
        model_rf  = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(X_train, y_train)

        # 最新データで予測
        latest_row = df[features].iloc[[-1]]
        latest_date_str = df.index[-1].strftime('%Y-%m-%d')
        latest_close = float(df['Close'].iloc[-1])
        unit_cost = int(latest_close * 100)

        p1 = model_lgb.predict_proba(latest_row)[0][1]
        p2 = model_xgb.predict_proba(latest_row)[0][1]
        p3 = model_rf.predict_proba(latest_row)[0][1]
        avg_prob = (p1 + p2 + p3) / 3

        is_signal = (p1 >= THRESHOLD) and (p2 >= THRESHOLD) and (p3 >= THRESHOLD)
        within_budget = (unit_cost <= BUDGET_LIMIT)

        if is_signal and within_budget:
            status = "★買いシグナル"
            buy_candidates.append({
                "ticker": ticker,
                "name": name,
                "avg_prob": avg_prob,
                "unit_cost": unit_cost,
                "close": latest_close
            })
        elif is_signal and not within_budget:
            status = "※予算オーバー見送り"
        else:
            status = "見送り"

        report_lines.append(
            f"■ {name} ({ticker}) | 判定: 【{status}】\n"
            f"   終値: {latest_close:,.0f}円（100株資金: 約{unit_cost:,}円）\n"
            f"   上昇確率(平均 {avg_prob*100:.1f}%): LGB {p1*100:.1f}% / XGB {p2*100:.1f}% / RF {p3*100:.1f}%"
        )
    except Exception as e:
        report_lines.append(f"■ {name} ({ticker}) | エラーにより取得失敗: {e}")

# 3. 複数点灯時の優先順位付け（平均予測確率が最も高い1銘柄を選出）
buy_candidates.sort(key=lambda x: x["avg_prob"], reverse=True)

if buy_candidates:
    top_pick = buy_candidates[0]
    header_status = f"【本日買い推奨: {top_pick['name']}】"
    action_guide = (
        f"★ 最優先購入候補（100株）: {top_pick['name']} ({top_pick['ticker']})\n"
        f"   ・平均上昇予測確率: {top_pick['avg_prob']*100:.1f}%\n"
        f"   ・必要資金目安: 約{top_pick['unit_cost']:,}円（予算30万円以内）\n"
        f"   ・注意: 現在ほかの銘柄を保有中（翌日決済待ち）の場合は新規購入を見送ってください。"
    )
else:
    header_status = "【本日の買い見送り】"
    action_guide = "・条件を満たす銘柄はありません。本日は新規購入を見送り、保有株がある場合は翌日決済ルールに従って管理してください。"

# 4. メール本文の組み立てと送信
subject = f"{header_status} 日本株AIレポート ({latest_date_str}基準)"

body = f"""予算30万円以内・トップ4銘柄の翌営業日株価予測レポートです。
■ 基準日: {latest_date_str}
■ 買い基準: 3モデルすべて {int(THRESHOLD*100)}% 以上 ＆ 100株30万円以下

【本日のアクション指示】
{action_guide}

--------------------------------------------------
【全4銘柄の詳細スコア】
""" + "\n\n".join(report_lines)

msg = MIMEText(body, "plain", "utf-8")
msg["Subject"] = subject
msg["From"] = GMAIL_USER
msg["To"] = TO_EMAIL

with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
    server.login(GMAIL_USER, GMAIL_PASS)
    server.send_message(msg)

print("実運用ルール反映版のメール送信が完了しました。")
