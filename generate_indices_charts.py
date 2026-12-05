#!/usr/bin/env python3
import os
import yfinance as yf
import pandas as pd
import numpy as np
import ta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from analysis_utils import calculate_heikin_ashi

BASE_DOCS_DIR = "docs"
CONFIG_FILE = "titoli.csv"

def calculate_historical_score(df: pd.DataFrame) -> list:
    """Calcola lo score giorno per giorno per creare la linea storica."""
    if len(df) < 31:
        return []
    
    ha = calculate_heikin_ashi(df)
    close = df['Close'].squeeze()
    ema10 = ta.trend.ema_indicator(close, window=10)
    ma31 = ta.trend.sma_indicator(close, window=31)
    
    scores = []
    
    # Iniziamo dal giorno 30 (quando le medie iniziano ad avere dati validi)
    for i in range(30, len(df)):
        current_price = close.iloc[i]
        current_ema10 = ema10.iloc[i]
        current_ma31 = ma31.iloc[i]
        
        score = 0
        
        # 1. Forza Heikin Ashi (25%)
        ha_body = (ha['HA_Close'] - ha['HA_Open']).abs()
        current_body = ha_body.iloc[i]
        # Media delle ultime 30 candele fino al giorno i
        start_avg_idx = max(0, i - 30)
        avg_body = ha_body.iloc[start_avg_idx:i].mean() 
        
        if pd.notna(current_body) and pd.notna(avg_body) and avg_body > 0:
            if current_body > avg_body:
                score += 25
            else:
                score -= 25
                
        # 2. Incrocio Medie (25%)
        if pd.notna(current_ma31) and pd.notna(current_ema10):
            if current_ma31 > current_ema10:
                score += 25
            else:
                score -= 25
                
        # 3. Cambio Colore Heikin Ashi (25%)
        colors = np.where(ha['HA_Close'] > ha['HA_Open'], 'green', 'red')
        if i >= 2:
            last_3 = colors[i-2:i+1]
            if list(last_3) == ['green', 'green', 'green']:
                score += 25
            elif list(last_3) == ['red', 'red', 'red']:
                score -= 25
            elif last_3[-1] == 'green' and last_3[-2] == 'red':
                score += 25
            elif last_3[-1] == 'red' and last_3[-2] == 'green':
                score -= 25
                
        # 4. Prezzo vs Medie (25%)
        if pd.notna(current_ema10) and pd.notna(current_ma31):
            if current_price > current_ema10 and current_price > current_ma31:
                score += 25
            elif current_price < current_ema10 and current_price < current_ma31:
                score -= 25
                
        scores.append(score)
        
    return scores

def generate_indices_dashboard():
    if not os.path.exists(CONFIG_FILE):
        print("File titoli.csv non trovato.")
        return

    df_titoli = pd.read_csv(CONFIG_FILE)
    indici_df = df_titoli[df_titoli['tipo'].str.upper() == 'INDICI']
    
    if indici_df.empty:
        print("Nessun indice trovato in titoli.csv")
        return

    num_indices = len(indici_df)
    # Crea una griglia di subplots: 1 colonna, N righe
    fig = make_subplots(
        rows=num_indices, 
        cols=1, 
        shared_xaxes=False, 
        vertical_spacing=0.1,
        subplot_titles=[f"{row['codice']} - {row['descrizione']}" for _, row in indici_df.iterrows()]
    )
    
    row_idx = 1
    for _, row in indici_df.iterrows():
        ticker = row['codice']
        print(f"Generazione grafico per {ticker}...")
        
        try:
            # Scarichiamo 6 mesi di storico
            tk = yf.Ticker(ticker)
            df = tk.history(period="6mo", interval="1d", auto_adjust=True)
            
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
            
            if len(df) < 31:
                print(f"Dati insufficienti per {ticker}")
                continue
                
            # Calcola score storici
            scores = calculate_historical_score(df)
            
            # Allinea le date (partono dal 31esimo giorno)
            dates = df.index[30:]
            
            # Aggiungi linea dello score
            fig.add_trace(go.Scatter(
                x=dates, 
                y=scores, 
                mode='lines+markers', 
                name=ticker,
                line=dict(color='#00bcd4', width=2),
                marker=dict(size=4)
            ), row=row_idx, col=1)
            
            # Aggiungi linee BUY / SELL / NEUTRALE
            fig.add_hline(y=25, line_dash="dash", line_color="green", annotation_text="BUY (>25)", annotation_position="bottom right", row=row_idx, col=1)
            fig.add_hline(y=0, line_dash="dot", line_color="gray", row=row_idx, col=1)
            fig.add_hline(y=-25, line_dash="dash", line_color="red", annotation_text="SELL (<-25)", annotation_position="top right", row=row_idx, col=1)
            
            # Imposta i limiti dell'asse Y per far vedere bene l'oscillazione
            fig.update_yaxes(range=[-110, 110], row=row_idx, col=1, title_text="Score (-100/+100)")
            
        except Exception as e:
            print(f"Errore su {ticker}: {e}")
            
        row_idx += 1

    # Aggiorna il layout per il tema scuro
    fig.update_layout(
        title="Andamento Indici - Storico Score",
        template="plotly_dark",
        height=400 * num_indices, # Altezza dinamica in base al numero di indici
        showlegend=False,
        paper_bgcolor="#1e1e1e",
        plot_bgcolor="#1e1e1e"
    )
    
    chart_html = fig.to_html(include_plotlyjs='cdn', full_html=False)

    html_content = f"""<!DOCTYPE html>
<html lang="it" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dashboard Indici</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body class="bg-dark text-light p-4">
    <div class="container-fluid">
        <h2 class="mb-4">📊 Dashboard Indici - Storico Score</h2>
        <p class="text-muted">Grafico generato sullo storico giornaliero. Le linee tratteggiate indicano le soglie di acquisto (BUY) e vendita (SELL).</p>
        
        <div class="card p-3 mb-4">
            {chart_html}
        </div>
    </div>
</body>
</html>"""

    os.makedirs(BASE_DOCS_DIR, exist_ok=True)
    file_path = os.path.join(BASE_DOCS_DIR, "indici.html")
    
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Dashboard generata in: {file_path}")

if __name__ == "__main__":
    generate_indices_dashboard()
