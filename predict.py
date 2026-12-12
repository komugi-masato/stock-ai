import os
import smtplib
from email.mime.text import MIMEText
import yfinance as yf
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 設定パラメータ
# ==========================================
TICKER = "6337.T"       # テセック
THRESHOLD = 0.58        # 買いシグナル閾値（58%）
TO_EMAIL = "macray.moriya@gmail.com"
GMAIL_USER = os.environ["GMAIL_USER"]
GMAIL_PASS = os.environ["GMAIL_PASS"]

# 1. 株価データの取得
jp = yf.download(TICKER, period="4y", progress=False)
us = yf.download("^GSPC", period="4y", progress=False)

if isinstance(jp.columns, pd.MultiIndex):
    jp.columns = jp.columns.get_level_values(0)
if isinstance(us.columns, pd.MultiIndex):
    us.columns = us.columns.get_level_values(0)

df = jp[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
df.index = df.index.tz_localize(None)

us_close = us['Close'].copy()
us_close.index = us_close.index.tz_localize(None)
df['US_前日比'] = us_close.pct_change().reindex(df.index).ffill()

# 2. 特徴量の作成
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

# 3. 3つのAIモデルで学習
features = ['前日比', '5日乖離率', '25日乖離率', '出来高変化率', 'RSI', 'US_前日比']
X_train = df_clean[features]
y_train = df_clean['翌日上昇']

model_lgb = lgb.LGBMClassifier(random_state=42, verbose=-1).fit(X_train, y_train)
model_xgb = xgb.XGBClassifier(random_state=42, eval_metric='logloss').fit(X_train, y_train)
model_rf  = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(X_train, y_train)

# 4. 最新データで予測
latest_row = df[features].iloc[[-1]]
latest_date = df.index[-1].strftime('%Y-%m-%d')
latest_close = df['Close'].iloc[-1]

p1 = model_lgb.predict_proba(latest_row)[0][1]
p2 = model_xgb.predict_proba(latest_row)[0][1]
p3 = model_rf.predict_proba(latest_row)[0][1]

is_buy = (p1 >= THRESHOLD) and (p2 >= THRESHOLD) and (p3 >= THRESHOLD)
signal_text = "【買いシグナル点灯】" if is_buy else "【見送り】"

# 5. メール本文の作成と送信
subject = f"{signal_text} テセック({TICKER}) AI予測 ({latest_date}基準)"
body = f"""テセック ({TICKER}) の翌営業日株価予測レポートです。

■ 判定結果: {signal_text}
■ 基準日: {latest_date}（終値: {latest_close:,.0f}円）
■ 買い基準（閾値）: 3モデルすべて {int(THRESHOLD*100)}% 以上

【各AIモデルの上昇予測確率】
・LightGBM:     {p1*100:.1f}%
・XGBoost:      {p2*100:.1f}%
・RandomForest: {p3*100:.1f}%
"""

msg = MIMEText(body, "plain", "utf-8")
msg["Subject"] = subject
msg["From"] = GMAIL_USER
msg["To"] = TO_EMAIL

with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
    server.login(GMAIL_USER, GMAIL_PASS)
    server.send_message(msg)

print("メール送信が完了しました。")
