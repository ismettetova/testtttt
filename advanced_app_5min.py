import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.graph_objs as go

st.set_page_config(page_title="Advanced 5-min Breakout+ML Bot", layout="wide")
st.title("🚀 Advanced 5-min Breakout+ML Trading Bot 3-in-1")

assets = {
    "Dow Jones": "^DJI",
    "Nasdaq": "^IXIC",
    "Gold": "GC=F"
}

def get_data(symbol):
    data = yf.download(symbol, period="5d", interval="1m")
    if data.empty:
        return None
    data['MA_5'] = data['Close'].rolling(5).mean()
    data['Breakout_Signal'] = data['Close'] > data['MA_5']
    # Target: 1=rritje, 0=zbritje për 1 minutë
    data['Target'] = (data['Close'].shift(-1) > data['Close']).astype(int)
    return data.dropna()

def train_model(data):
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA_5']
    X = data[features]
    y = data['Target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return model, acc

def predict_next_minutes(model, last_row, n=5):
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA_5']
    preds = []
    row = last_row.copy()
    for _ in range(n):
        pred = model.predict(row[features].values.reshape(1, -1))[0]
        preds.append(pred)
        # Për minutën tjetër, supozojmë rritje ose zbritje sipas prediksionit
        row['Close'] = row['Close'] * (1.001 if pred==1 else 0.999)
        row['Open'] = row['Close']
        row['High'] = row['Close']
        row['Low'] = row['Close']
        row['MA_5'] = row['MA_5'] * 0.999 + row['Close']*0.001
    return preds

col1, col2, col3 = st.columns(3)

for idx, (name, symbol) in enumerate(assets.items()):
    data = get_data(symbol)
    if data is None:
        st.error(f"{name} nuk ka të dhëna.")
        continue
    last_row = data.iloc[-1]
    model, acc = train_model(data)
    preds = predict_next_minutes(model, last_row, 5)

    col = [col1, col2, col3][idx]
    with col:
        st.subheader(f"{name} (Accuracy model: {acc:.2f})")
        st.dataframe(data.tail(5))

        if last_row['Breakout_Signal']:
            st.success("📈 Sinjal Breakout: Çmimi është mbi MA 5!")
        else:
            st.info("Nuk ka breakout tani.")

        st.markdown("⏱️ **Prediksioni 1-5 minutat e ardhshme:**")
        for i, p in enumerate(preds, start=1):
            arrow = "⬆️" if p==1 else "⬇️"
            st.write(f"{i} minutë: {arrow}")

        # Grafika Plotly
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data.index[-50:], y=data['Close'][-50:], mode='lines', name='Close'))
        fig.add_trace(go.Scatter(x=data.index[-50:], y=data['MA_5'][-50:], mode='lines', name='MA_5'))
        fig.update_layout(title=f"{name} - 50 minutat e fundit", xaxis_title="Koha", yaxis_title="Çmimi")
        st.plotly_chart(fig, use_container_width=True)
