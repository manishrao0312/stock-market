# ai_model.py
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from datetime import datetime, timedelta
import io, base64

def get_stock_prediction(ticker: str, start_date="2022-01-01", end_date="2024-01-01"):
    ticker = ticker.upper()
    
    # --- DOWNLOAD DATA ---
    stock = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False)
    if isinstance(stock.columns, pd.MultiIndex):
        stock.columns = stock.columns.get_level_values(0)
    if stock.empty:
        return {"error": f"No data found for ticker '{ticker}'."}
    
    # --- DAILY CHANGE ---
    stock['Daily_Change'] = stock['Close'] - stock['Close'].shift(1)
    
    # --- MOVING AVERAGES ---
    stock['MA_5'] = stock['Close'].rolling(5).mean()
    stock['MA_20'] = stock['Close'].rolling(20).mean()
    stock['MA_50'] = stock['Close'].rolling(50).mean()
    
    # --- TECHNICAL INDICATORS ---
    stock['Volatility'] = stock['Close'].rolling(20).std()
    stock['Price_Change_Pct'] = stock['Close'].pct_change()
    stock['Volume_MA'] = stock['Volume'].rolling(20).mean()
    stock['Volume_Ratio'] = stock['Volume'] / stock['Volume_MA']
    
    # --- PREDICTION TARGET ---
    stock['Tomorrow_Close'] = stock['Close'].shift(-1)
    stock['Price_Up_Tomorrow'] = (stock['Tomorrow_Close'] > stock['Close']).astype(int)
    
    # --- FEATURES & TARGET ---
    features = ['MA_5', 'MA_20', 'MA_50', 'Volatility', 'Price_Change_Pct', 'Volume_Ratio']
    data = stock[features + ['Price_Up_Tomorrow']].dropna()
    X = data[features]
    y = data['Price_Up_Tomorrow']
    
    # --- SCALE & SPLIT ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # --- RANDOM FOREST MODEL ---
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # --- FEATURE IMPORTANCE CHART (BASE64) ---
    feature_importance = rf_model.feature_importances_
    plt.figure(figsize=(8,4))
    bars = plt.bar(features, feature_importance, color='skyblue')
    for bar, imp in zip(bars, feature_importance):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{imp:.2f}', ha='center', va='bottom')
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png')
    buf.seek(0)
    chart_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    # --- OPTIONAL LSTM MODEL ---
    champion = "RandomForest"
    champion_accuracy = accuracy
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.optimizers import Adam
        
        def create_sequences(data, target, seq_len=5):
            X_seq, y_seq = [], []
            for i in range(seq_len, len(data)):
                X_seq.append(data[i-seq_len:i])
                y_seq.append(target[i])
            return np.array(X_seq), np.array(y_seq)
        
        stock_clean = stock.dropna()
        X_lstm_raw = stock_clean[features].values
        y_lstm_raw = stock_clean['Price_Up_Tomorrow'].values
        scaler_lstm = StandardScaler()
        X_lstm_scaled = scaler_lstm.fit_transform(X_lstm_raw)
        X_lstm, y_lstm = create_sequences(X_lstm_scaled, y_lstm_raw)
        
        split_idx = int(0.8 * len(X_lstm))
        X_lstm_train = X_lstm[:split_idx]
        X_lstm_test = X_lstm[split_idx:]
        y_lstm_train = y_lstm[:split_idx]
        y_lstm_test = y_lstm[split_idx:]
        
        lstm_model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(X_lstm.shape[1], X_lstm.shape[2])),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])
        lstm_model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
        lstm_model.fit(X_lstm_train, y_lstm_train, epochs=50, batch_size=32, validation_split=0.2, verbose=0)
        
        lstm_pred = lstm_model.predict(X_lstm_test)
        lstm_pred_bin = (lstm_pred > 0.5).astype(int).flatten()
        lstm_accuracy = accuracy_score(y_lstm_test, lstm_pred_bin)
        
        if lstm_accuracy > accuracy:
            champion = "LSTM"
            champion_accuracy = lstm_accuracy
    except:
        lstm_accuracy = 0.0
    
    # --- LATEST DATA FOR TOMORROW PREDICTION ---
    latest_stock = yf.download(
        ticker, 
        start=(datetime.now() - timedelta(days=100)).strftime('%Y-%m-%d'),
        end=datetime.now().strftime('%Y-%m-%d')
    )
    if isinstance(latest_stock.columns, pd.MultiIndex):
        latest_stock.columns = latest_stock.columns.get_level_values(0)

    latest_stock['MA_5'] = latest_stock['Close'].rolling(5).mean()
    latest_stock['MA_20'] = latest_stock['Close'].rolling(20).mean()
    latest_stock['MA_50'] = latest_stock['Close'].rolling(50).mean()
    latest_stock['Volatility'] = latest_stock['Close'].rolling(20).std()
    latest_stock['Price_Change_Pct'] = latest_stock['Close'].pct_change()
    latest_stock['Volume_MA'] = latest_stock['Volume'].rolling(20).mean()
    latest_stock['Volume_Ratio'] = latest_stock['Volume'] / latest_stock['Volume_MA']

    latest_complete = latest_stock.dropna()
    if latest_complete.empty:
        return {"error": "Not enough recent data to calculate features for prediction."}
    
    most_recent = latest_complete.iloc[[-1]]  # keep as DataFrame
    current_features = most_recent[features].values
    current_features_scaled = scaler.transform(current_features)
    
    prediction = rf_model.predict(current_features_scaled)[0]
    prediction_proba = rf_model.predict_proba(current_features_scaled)[0]
    confidence_score = max(prediction_proba)
    
    direction = "UP 📈" if prediction == 1 else "DOWN 📉"
    risk_level = "LOW" if confidence_score>0.7 else ("MEDIUM" if confidence_score>0.6 else "HIGH")
    recommendation = "BUY" if prediction==1 else "SELL/HOLD"
    
    return {
        "ticker": ticker,
        "champion": champion,
        "accuracy": champion_accuracy,
        "direction": direction,
        "confidence": confidence_score,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "chart_base64": chart_base64
    }
