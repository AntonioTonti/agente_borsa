#!/usr/bin/env python3
import os
import json
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE_DOCS_DIR = "docs"
HISTORY_FILE = "data_state/indici_history.json"

def generate_indices_dashboard():
    if not os.path.exists(HISTORY_FILE):
        print("Nessuno storico trovato per gli indici.")
        return

    with open(HISTORY_FILE, "r") as f:
        history = json.load(f)

    os.makedirs(BASE_DOCS_DIR, exist_ok=True)
    file_path = os.path.join(BASE_DOCS_DIR, "indici.html")

    # Crea un grafico per ogni indice
    fig = make_subplots(rows=len(history), cols=1, shared_xaxes=True, vertical_spacing=0.05, subplot_titles=list(history.keys()))
    
    row = 1
    for ticker, dates_dict in history.items():
        # Ordina le date cronologicamente
        sorted_dates = sorted(dates_dict.keys())
        prices = [dates_dict[d] for d in sorted_dates]
        
        fig.add_trace(go.Scatter(
            x=sorted_dates, y=prices, mode='lines+markers', name=ticker,
            line=dict(width=2), marker=dict(size=6)
        ), row=row, col=1)
        
        row += 1

    fig.update_layout(
        title="Andamento Indici (Fotografia ore 13:00)",
        template="plotly_dark",
        height=300 * len(history) if history else 500,
        showlegend=False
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
        <h2 class="mb-4">📊 Dashboard Indici</h2>
        <p class="text-muted">Grafici generati dalle fotografie giornaliere delle ore 13:00.</p>
        
        <div class="card p-3 mb-4">
            {chart_html}
        </div>
    </div>
</body>
</html>"""

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Dashboard generata in: {file_path}")

if __name__ == "__main__":
    generate_indices_dashboard()
