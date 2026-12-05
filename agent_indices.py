#!/usr/bin/env python3
import os
import time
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
# TELEGRAM (Metodo Kenzo)
# ============================================================================
def send_telegram_message(token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id, 
        "text": text,
        "parse_mode": "Markdown", 
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code != 200:
            print(f"❌ Errore Telegram ({resp.status_code}): {resp.text}")
            return False
        else:
            print("   ✅ Messaggio Telegram inviato con successo!")
            return True
    except Exception as e:
        print(f"❌ Errore Telegram: {e}")
        return False

# ============================================================================
# MAIN
# ============================================================================
def main():
    start_time = time.time()
    print("=" * 60)
    print("📊 AGENTE INDICI - ANALISI GIORNALIERA")
    print(f"Avvio: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    print("=" * 60)

    if not os.path.exists(CONFIG_FILE):
        print(f"❌ File {CONFIG_FILE} non trovato.")
        return

    df_titoli = pd.read_csv(CONFIG_FILE)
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
            # Utilizziamo yf.Ticker().history come in Kenzo per evitare problemi di MultiIndex
            tk = yf.Ticker(ticker)
            df = tk.history(period="1y", interval="1d", auto_adjust=True)
            
            # Pulisce il MultiIndex se presente
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
                
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
            print(f"📊 Scaricate {len(df)} candele per {ticker}")
            
            if len(df) < 31:
                print(f"⚠️ Dati insufficienti per {ticker} (trovate {len(df)} candele, servono almeno 31)")
                continue
                
            df = df.tail(LOOKBACK_CANDLES)
            
            score, signals = calculate_indices_score(df)
            print(f"✅ Score calcolato per {ticker}: {score}")
            
            update_history(ticker, float(df['Close'].iloc[-1]))

            emoji_score = "🟢" if score > 0 else ("🔴" if score < 0 else "⚪")
            url = "https://antoniotonti.github.io/agente_borsa/indici.html"
            
            # Struttura pulita per Telegram
            report_lines.append(f"🔹 [{ticker}]({url}) - *{desc}*")
            report_lines.append(f"   ├ {emoji_score} Score: `{score:+d}`")
            report_lines.append(f"   └ Dettagli: {', '.join(signals[:2])}...")
            report_lines.append("")
            
        except Exception as e:
            print(f"❌ Errore su {ticker}: {e}")
        time.sleep(0.5)

    # Invio Telegram
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    
    if token and chat_id and report_lines:
        print("\n📩 Preparazione invio Telegram...")
        message = "📊 *Report Indici*\n\n" + "\n".join(report_lines)
        send_telegram_message(token, chat_id, message)
    else:
        if not token or not chat_id:
            print("❌ Mancano TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID nei secrets di GitHub.")
        if not report_lines:
            print("❌ Nessun dato raccolto, messaggio non inviato.")
            
    print(f"\n🏁 Completato in {time.time() - start_time:.1f}s")

if __name__ == "__main__":
    main()
