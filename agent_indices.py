#!/usr/bin/env python3
import os
import json
import yfinance as yf
import pandas as pd
import numpy as np
import ta
import requests
from datetime import datetime
from analysis_utils import calculate_heikin_ashi

# ============================================================================
# CONFIGURAZIONE
# ============================================================================
CONFIG_FILE = "titoli.csv"
HISTORY_FILE = "data_state/indici_history.json"
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
LOOKBACK_CANDLES = 150

os.makedirs("data_state", exist_ok=True)

# ============================================================================
# FUNZIONI DI CALCOLO SCORE
# ============================================================================
def calculate_indices_score(df: pd.DataFrame) -> tuple:
    """Calcola lo score da -100 a +100 basato sui 4 fattori richiesti."""
    if len(df) < 31:
        return 0, []

    ha = calculate_heikin_ashi(df)
    close = df['Close'].squeeze()
    
    # Medie
    ema10 = ta.trend.ema_indicator(close, window=10)
    ma31 = ta.trend.sma_indicator(close, window=31)
    
    # Valori attuali
    current_price = close.iloc[-1]
    current_ema10 = ema10.iloc[-1]
    current_ma31 = ma31.iloc[-1]
    
    score = 0
    signals = []

    # 1. Forza Heikin Ashi (25%)
    ha_body = (ha['HA_Close'] - ha['HA_Open']).abs()
    current_body = ha_body.iloc[-1]
    avg_body = ha_body.iloc[-30:].mean()
    
    if current_body > avg_body:
        score += 25
        signals.append("🟢 HA Forza: Corpo attuale > media 30gg (+25)")
    else:
        score -= 25
        signals.append("🔴 HA Forza: Corpo attuale < media 30gg (-25)")

    # 2. Incrocio Medie (EMA10 vs MA31) (25%)
    if current_ma31 > current_ema10:
        score += 25
        signals.append("🟢 Trend: MA31 > EMA10 (+25)")
    else:
        score -= 25
        signals.append("🔴 Trend: EMA10 > MA31 (-25)")

    # 3. Cambio Colore Heikin Ashi (25%)
    # Verifichiamo le ultime 3 candele
    colors = np.where(ha['HA_Close'] > ha['HA_Open'], 'green', 'red')
    last_3_colors = colors[-3:]
    
    if list(last_3_colors) == ['green', 'green', 'green']:
        score += 25
        signals.append("🟢 HA Colore: 3 candele verdi consecutive (Trend rialzista confermato) (+25)")
    elif list(last_3_colors) == ['red', 'red', 'red']:
        score -= 25
        signals.append("🔴 HA Colore: 3 candele rosse consecutive (Trend ribassista confermato) (-25)")
    elif last_3_colors[-1] == 'green' and last_3_colors[-2] == 'red':
        score += 25
        signals.append("🟢 HA Colore: Cambio colore (Rosso -> Verde) (+25)")
    elif last_3_colors[-1] == 'red' and last_3_colors[-2] == 'green':
        score -= 25
        signals.append("🔴 HA Colore: Cambio colore (Verde -> Rosso) (-25)")
    else:
        signals.append("⚪ HA Colore: Nessun cambio rilevante (0)")

    # 4. Prezzo vs Medie (25%)
    if current_price > current_ema10 and current_price > current_ma31:
        score += 25
        signals.append("🟢 Prezzo: Sopra entrambe le medie (+25)")
    elif current_price < current_ema10 and current_price < current_ma31:
        score -= 25
        signals.append("🔴 Prezzo: Sotto entrambe le medie (-25)")
    else:
        signals.append("⚪ Prezzo: In mezzo alle medie (0)")

    return score, signals

# ============================================================================
# GESTIONE DATI E SALVATAGGIO
# ============================================================================
def update_history(ticker: str, current_price: float):
    """Salva lo snapshot delle 13:00 nel file JSON."""
    history = {}
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)
    
    if ticker not in history:
        history[ticker] = {}
        
    today = datetime.now().strftime("%Y-%m-%d")
    history[ticker][today] = current_price
    
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=4)

# ============================================================================
# MAIN
# ============================================================================
def main():
    if not os.path.exists(CONFIG_FILE):
        print(f"❌ File {CONFIG_FILE} non trovato.")
        return

    df_titoli = pd.read_csv(CONFIG_FILE)
    # Filtra solo gli INDICI
    indici_df = df_titoli[df_titoli['tipo'].str.upper() == 'INDICI']
    
    print(f"🔎 Trovati {len(indici_df)} indici da analizzare.")
    if indici_df.empty:
        print("❌ Nessun indice trovato in titoli.csv con categoria 'INDICI'. Controlla il file!")
        return

    report_lines = []
    
    for _, row in indici_df.iterrows():
        ticker = row['codice']
        desc = row['descrizione']
        
        print(f"⏳ Analisi di {ticker}...")
        try:
            # Scarica dati
            df = yf.download(ticker, period="1y", interval="1d", progress=False)
            print(f"📊 Scaricate {len(df)} candele per {ticker}")
            
            if len(df) < 31: # Se non ha almeno 31 candele non possiamo fare le medie
                print(f"⚠️ Dati insufficienti per {ticker} (trovate {len(df)} candele, servono almeno 31)")
                continue
                
            df = df.tail(LOOKBACK_CANDLES)
            
            # Calcola score
            score, signals = calculate_indices_score(df)
            print(f"✅ Score calcolato per {ticker}: {score}")
            
            # Salva nel database storico
            update_history(ticker, float(df['Close'].iloc[-1]))

            # Formatta il messaggio
            emoji_score = "🟢" if score > 0 else ("🔴" if score < 0 else "⚪")
            report_lines.append(f"🔹 [{ticker}](https://antoniotonti.github.io/agente_borsa/indici.html) - {desc}")
            report_lines.append(f"├ {emoji_score} Score: {score:+d}")
            report_lines.append(f"└ Dettagli: {', '.join(signals[:2])}...") 
            
        except Exception as e:
            print(f"❌ Errore su {ticker}: {e}")

    # Invio Telegram
    print(f"📨 Preparazione invio Telegram. Messaggi da inviare: {len(report_lines)}")
    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID and report_lines:
        message = "📊 *Report Indici*\n\n" + "\n".join(report_lines)
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown", "disable_web_page_preview": True}
        
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            print("✅ Report Telegram inviato con successo!")
        else:
            print(f"❌ Errore invio Telegram: {response.status_code} - {response.text}")
    else:
        if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
            print("❌ Mancano TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID nei secrets di GitHub.")
        if not report_lines:
            print("❌ Nessun dato raccolto, messaggio non inviato.")
