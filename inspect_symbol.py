#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnóstico de una altcoin (futuros Bitget) vs BTC.
Analiza correlación, z-score residual, half-life y volumen.
No se detiene si hay pocos datos: calcula con lo disponible.
"""
import argparse
import math
import ccxt
import numpy as np
import pandas as pd
import yaml

# --- Utilidades básicas ---
def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std(ddof=0) + 1e-9)

def hl_estimate_ar1(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) < 20:
        return float("nan")
    y = s.shift(1).dropna()
    x = s.loc[y.index]
    X = np.vstack([np.ones(len(x)), x]).T
    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0][1]
        if beta >= 1:
            return float("nan")
        return float(-1.0 / math.log(max(beta, 1e-6)))
    except Exception:
        return float("nan")

# --- Config / Exchange ---
def load_config(path: str = "config.yaml"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}

def make_bitget() -> ccxt.bitget:
    ex = ccxt.bitget({"options": {"defaultType": "swap"}})
    ex.load_markets()
    return ex

def fetch_ohlcv(ex: ccxt.Exchange, symbol: str, tf: str, limit: int) -> pd.DataFrame:
    o = ex.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
    df = pd.DataFrame(o, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    df.set_index("ts", inplace=True)
    return df

# --- Núcleo diagnóstico ---
def inspect_symbol(symbol: str, tf: str, lookback_minutes: int, corr_win: int | None):
    ex = make_bitget()
    btc = "BTC/USDT:USDT"

    if symbol.upper().startswith("BTC"):
        raise ValueError("Pasa una altcoin (ej: SOL/USDT:USDT). BTC es la referencia.")

    # Calcular cuántas velas pedir según timeframe
    tf_minutes = 1
    if tf.endswith("m"):
        tf_minutes = int(tf[:-1])
    elif tf.endswith("h"):
        tf_minutes = int(tf[:-1]) * 60
    lookback_bars = int(max(lookback_minutes // tf_minutes, 60))
    limit = min(max(lookback_bars, 60), 1000)
    print(f"[INFO] Descargando {limit} velas de {tf} por símbolo...")

    # Descargar BTC y símbolo
    df_btc = fetch_ohlcv(ex, btc, tf, limit)
    df_coi = fetch_ohlcv(ex, symbol, tf, limit)

    df_btc["ret"] = np.log(df_btc["close"]).diff()
    df_coi["ret"] = np.log(df_coi["close"]).diff()
    aligned = pd.concat([df_btc["ret"], df_coi["ret"]], axis=1, join="inner").dropna()
    aligned.columns = ["btc_ret", "ret"]

    print(f"[DEBUG] velas_btc={len(df_btc)}, velas_sym={len(df_coi)}, alineadas={len(aligned)}")

    # Ventana dinámica (no detiene ejecución)
    base_win = 120 if corr_win is None else int(corr_win)
    if len(aligned) < base_win + 20:
        base_win = max(30, len(aligned) - 20)
    if base_win < 30:
        print("[WARN] Muy pocos datos alineados; métricas orientativas. Sube --lb o usa --tf 5m.")
        base_win = 30

    corr_series = aligned["ret"].rolling(base_win).corr(aligned["btc_ret"])
    last_corr = float(corr_series.dropna().iloc[-1]) if corr_series.dropna().size else float("nan")

    btc_var = aligned["btc_ret"].rolling(base_win).var()
    cov = aligned["ret"].rolling(base_win).cov(aligned["btc_ret"])
    beta = (cov / (btc_var + 1e-12)).fillna(method="ffill")

    resid = aligned["ret"] - beta * aligned["btc_ret"]
    resid_rolling = resid.rolling(60)
    resid_z = (resid - resid_rolling.mean()) / (resid_rolling.std(ddof=0) + 1e-9)
    last_z = float(resid_z.dropna().iloc[-1]) if resid_z.dropna().size else float("nan")

    hl = hl_estimate_ar1(resid)
    df_coi["zvol"] = zscore(df_coi["volume"].rolling(30).mean())
    last_zvol = float(df_coi["zvol"].dropna().iloc[-1]) if df_coi["zvol"].dropna().size else float("nan")

    close = df_coi["close"].dropna()
    lastp = float(close.iloc[-1])
    hi30 = float(close.iloc[-30:].max()) if len(close) >= 30 else float("nan")
    lo30 = float(close.iloc[-30:].min()) if len(close) >= 30 else float("nan")
    hi60 = float(close.iloc[-60:].max()) if len(close) >= 60 else float("nan")
    lo60 = float(close.iloc[-60:].min()) if len(close) >= 60 else float("nan")

    print("\n========== DIAGNÓSTICO ==========")
    print(f"Símbolo:         {symbol}   (TF={tf}, lookback≈{lookback_minutes}m, win={base_win})")
    print(f"Corr(BTC,win):   {last_corr:.3f}")
    last_beta = float(beta.dropna().iloc[-1]) if beta.dropna().size else float("nan")
    print(f"Beta(BTC,win):   {last_beta:.3f}")
    print(f"z(residual):     {last_z:.2f}")
    print(f"Half-Life (m):   {hl:.2f}")
    print(f"zVol(30):        {last_zvol:.2f}")
    print(f"Último cierre:   {lastp:.6g}")
    print(f"Rango 30m:       [{lo30:.6g} .. {hi30:.6g}]")
    print(f"Rango 60m:       [{lo60:.6g} .. {hi60:.6g}]")

    print("\nSugerencias:")
    hints = []
    if not math.isnan(last_corr) and abs(last_corr) < 0.20:
        hints.append("Descorrelación aceptable (|corr|<0.20).")
    if not math.isnan(last_z) and abs(last_z) >= 2.0:
        hints.append("Desviación idiosincrática significativa (|z|≥2).")
    if not math.isnan(hl) and hl <= 20:
        hints.append("Half-life corto (≤20m): apto para scalping.")
    if not hints:
        hints.append("Sin condiciones fuertes ahora mismo.")
    for h in hints:
        print(f" - {h}")
    print("================================\n")

# --- CLI ---
def parse_args():
    cfg = load_config()
    p = argparse.ArgumentParser(description="Diagnóstico puntual de una altcoin de futuros en Bitget")
    p.add_argument("symbol", help="Símbolo perp de Bitget, p.ej. SOL/USDT:USDT")
    p.add_argument("--tf", default=cfg.get("timeframe", "1m"), help="Timeframe (1m, 5m, 15m, 1h)")
    p.add_argument("--lb", type=int, default=int(cfg.get("lookback_minutes", 900)), help="Lookback en minutos")
    p.add_argument("--corr", type=int, default=None, help="Ventana de correlación (por defecto dinámica)")
    return p.parse_args()

def main():
    args = parse_args()
    inspect_symbol(symbol=args.symbol, tf=args.tf, lookback_minutes=args.lb, corr_win=args.corr)

if __name__ == "__main__":
    main()
