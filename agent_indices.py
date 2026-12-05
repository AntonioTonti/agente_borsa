#!/usr/bin/env python3
import os
import time
import yfinance as yf
import pandas as pd
import numpy as np
import ta
import requests
from datetime import datetime
from analysis_utils import calculate_heikin_ashi, get_bullet
from web_generator import generate_web_page
from db_manager import set_db_path, init_db, save_previsione, direzione_da_score

# ============================================================================
# CONFIGURAZIONE
# ============================================================================
CONFIG_FILE = "titoli.csv"
DB_PATH = "indici_history.db"
LOOKBACK_CANDLES = 150

# ============================================================================
# FUNZIONI DI CALCOLO SCORE (0.0 / 1.0)
# ============================================================================
def calculate_indices_score(df: pd.DataFrame) -> tuple:
    if len(df) < 31:
        return 0.5, []

    ha = calculate_heikin_ashi(df)
    close = df['Close'].squeeze()
    
    ema10 = ta.trend.ema_indicator(close, window=10)
    ma31 = ta.trend.sma_indicator(close, window=31)
    
    current_price = close.iloc[-1]
    current_ema10 = ema10.iloc[-1]
    current_ma31 = ma31.iloc[-1]
    
    score = 0.5
    signals = []

    # 1. Forza Heikin Ashi (25%)
    ha_body = (ha['HA_Close'] - ha['HA_Open']).abs()
    current_body = ha_body.iloc[-1]
    avg_body = ha_body.iloc[-30:].mean()
    
    if pd.notna(current_body) and pd.notna(avg_body) and current_body > avg_body:
        score += 0.25
        signals.append("🟢 HA Forza: Corpo > media 30gg (+25%)")
    else:
        score -= 0.25
        signals.append("🔴 HA Forza: Corpo < media 30gg (-25%)")

    # 2. Incrocio Medie (25%)
    if pd.notna(current_ma31) and pd.notna(current_ema10) and current_ma31 > current_ema10:
        score += 0.25
        signals.append("🟢 Trend: MA31 > EMA10 (+25%)")
    else:
        score -= 0.25
        signals.append("🔴 Trend: EMA10 > MA31 (-25%)")

    # 3. Cambio Colore Heikin Ashi (25%)
    colors = np.where(ha['HA_Close'] > ha['HA_Open'], 'green', 'red')
    last_3_colors = colors[-3:]
    
    if list(last_3_colors) == ['green', 'green', 'green']:
        score += 0.25
        signals.append("🟢 HA Colore: 3 verdi consecutive (+25%)")
    elif list(last_3_colors) == ['red', 'red', 'red']:
        score -= 0.25
        signals.append("🔴 HA Colore: 3 rosse consecutive (-25%)")
    elif last_3_colors[-1] == 'green' and last_3_colors[-2] == 'red':
        score += 0.25
        signals.append("🟢 HA Colore: Cambio Rosso->Verde (+25%)")
    elif last_3_colors[-1] == 'red' and last_3_colors[-2] == 'green':
        score -= 0.25
        signals.append("🔴 HA Colore: Cambio Verde->Rosso (-25%)")
    else:
        signals.append("⚪ HA Colore: Nessun cambio (0%)")

    # 4. Prezzo vs Medie (25%)
    if pd.notna(current_price) and pd.notna(current_ema10) and pd.notna(current_ma31):
        if current_price > current_ema10 and current_price > current_ma31:
            score += 0.25
            signals.append("🟢 Prezzo: Sopra entrambe le medie (+25%)")
        elif current_price < current_ema10 and current_price < current_ma31:
            score -= 0.25
            signals.append("🔴 Prezzo: Sotto entrambe le medie (-25%)")
        else:
            signals.append("⚪ Prezzo: In mezzo alle medie (0%)")

    # Clampiamo tra 0.001 e 0.999 per evitare blocchi visivi a 0.000
    score = max(0.001, min(0.999, score))
    
    return round(score, 3), signals

# ============================================================================
# TELEGRAM
# ============================================================================
def send_telegram_message(token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown", "disable_web_page_preview": True}
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code != 200:
            print(f"❌ Errore Telegram ({resp.status_code}): {resp.text}")
            return False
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

    set_db_path(DB_PATH)
    init_db()

    if not os.path.exists(CONFIG_FILE):
        print(f"❌ File {CONFIG_FILE} non trovato.")
        return

    df_titoli = pd.read_csv(CONFIG_FILE)
    indici_df = df_titoli[df_titoli['tipo'].str.upper() == 'INDICI']
    
    print(f"🔎 Trovati {len(indici_df)} indici da analizzare.")
    if indici_df.empty:
        print("❌ Nessun indice trovato in titoli.csv con categoria 'INDICI'. Controlla il file!")
        return

    report_lines = ["📊 *Report Indici*\n"]
    
    for _, row in indici_df.iterrows():
        ticker = row['codice']
        desc = row['descrizione']
        
        print(f"⏳ Analisi di {ticker}...")
        try:
            tk = yf.Ticker(ticker)
            df = tk.history(period="1y", interval="1d", auto_adjust=True)
            
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
                
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
            print(f"📊 Scaricate {len(df)} candele per {ticker}")
            
            if len(df) < 31:
                print(f"⚠️ Dati insufficienti per {ticker}")
                continue
                
            df = df.tail(LOOKBACK_CANDLES)
            
            score, signals = calculate_indices_score(df)
            print(f"✅ Score calcolato per {ticker}: {score}")
            
            generate_web_page(ticker, desc, "indici", df, score, signals)

            save_previsione(
                ticker=ticker, categoria="INDICI",
                prezzo_emissione=float(df['Close'].iloc[-1]), 
                score=score, 
                direzione=direzione_da_score(score),
                sub_scores={}
            )
            print(f"💾 {ticker}: salvato nel DB (score: {score:.3f})")

            bullet = get_bullet(score)
            url = f"https://antoniotonti.github.io/agente_borsa/indici/{ticker}.html"
            
            # Formattazione stile ETF
            report_lines.append(f"🔹 [{ticker}]({url}) - *{desc}*")
            report_lines.append(f"   ├ {bullet} Score: `{score:.3f}`")
            
            # Inserisci tutti i dettagli (i 4 componenti)
            for i, sig in enumerate(signals):
                if i == len(signals) - 1:
                    report_lines.append(f"   └ {sig}")
                else:
                    report_lines.append(f"   ├ {sig}")
            
            report_lines.append("")
            
        except Exception as e:
            print(f"❌ Errore su {ticker}: {e}")
        time.sleep(0.5)

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    
    if token and chat_id and len(report_lines) > 1:
        print("\n📩 Preparazione invio Telegram...")
        message = "\n".join(report_lines)
        send_telegram_message(token, chat_id, message)
    else:
        if not token or not chat_id:
            print("❌ Mancano TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID nei secrets di GitHub.")
            
    print(f"\n🏁 Completato in {time.time() - start_time:.1f}s")

if __name__ == "__main__":
    main()
