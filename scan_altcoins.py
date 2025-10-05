#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Escanea un conjunto de altcoins y avisa si alguna cumple condiciones de entrada.
Basado en las métricas del script inspect_symbol.py
"""
import math
import ccxt
import numpy as np
import pandas as pd
import time
from datetime import datetime
from inspect_symbol import zscore, hl_estimate_ar1, make_bitget, fetch_ohlcv

# ======= CONFIG =======
symbols = [
    "RNDR/USDT:USDT", "FET/USDT:USDT", "INJ/USDT:USDT", "AR/USDT:USDT",
    "WLD/USDT:USDT", "TIA/USDT:USDT", "SUI/USDT:USDT", "IMX/USDT:USDT",
    "GALA/USDT:USDT", "APT/USDT:USDT", "SEI/USDT:USDT", "PYTH/USDT:USDT"
]

timeframe = "5m"
lookback_minutes = 720
corr_thresh = 0.25
z_thresh = 2.0
hl_thresh = 20
zvol_thresh = 1.0

# ======= FUNCIONES =======
def analyze_pair(ex, sym, tf, lookback):
    btc = "BTC/USDT:USDT"
    tf_minutes = 5 if tf.endswith("m") else 60
    lookback_bars = int(max(lookback // tf_minutes, 60))
    limit = min(max(lookback_bars, 60), 1000)
    
    df_btc = fetch_ohlcv(ex, btc, tf, limit)
    df_coi = fetch_ohlcv(ex, sym, tf, limit)
    if df_btc.empty or df_coi.empty:
        return None
    
    df_btc["ret"] = np.log(df_btc["close"]).diff()
    df_coi["ret"] = np.log(df_coi["close"]).diff()
    aligned = pd.concat([df_btc["ret"], df_coi["ret"]], axis=1, join="inner").dropna()
    if len(aligned) < 80:
        return None
    
    aligned.columns = ["btc_ret", "ret"]
    base_win = min(120, len(aligned)//2)
    corr = aligned["ret"].rolling(base_win).corr(aligned["btc_ret"]).dropna()
    last_corr = float(corr.iloc[-1]) if len(corr) else math.nan
    
    btc_var = aligned["btc_ret"].rolling(base_win).var()
    cov = aligned["ret"].rolling(base_win).cov(aligned["btc_ret"])
    beta = (cov / (btc_var + 1e-12)).fillna(method="ffill")
    resid = aligned["ret"] - beta * aligned["btc_ret"]
    hl = hl_estimate_ar1(resid)
    
    resid_z = zscore(resid.rolling(30).mean())
    last_z = float(resid_z.dropna().iloc[-1]) if len(resid_z.dropna()) else 0.0
    
    df_coi["zvol"] = zscore(df_coi["volume"].rolling(30).mean())
    last_zvol = float(df_coi["zvol"].dropna().iloc[-1]) if len(df_coi["zvol"].dropna()) else 0.0

    return {
        "symbol": sym,
        "corr": last_corr,
        "z": last_z,
        "hl": hl,
        "zvol": last_zvol
    }

# ======= LOOP PRINCIPAL =======
def main():
    ex = make_bitget()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Escaneando {len(symbols)} altcoins en {timeframe}...")
    while True:
        try:
            signals = []
            for sym in symbols:
                info = analyze_pair(ex, sym, timeframe, lookback_minutes)
                if not info: 
                    continue
                c, z, hl, zv = info["corr"], info["z"], info["hl"], info["zvol"]
                if abs(c) < corr_thresh and abs(z) >= z_thresh and hl <= hl_thresh and zv >= zvol_thresh:
                    signals.append(info)
                    print(f"⚡ {sym} señal! corr={c:.2f}, z={z:.2f}, hl={hl:.1f}, zVol={zv:.2f}")
            if not signals:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Sin señales. Esperando 5 min...")
            else:
                print(f"🚀 {len(signals)} señales detectadas.")
            time.sleep(300)  # 5 minutos
        except KeyboardInterrupt:
            print("\n[INFO] Escaneo detenido por el usuario.")
            break
        except Exception as e:
            print("[ERROR]", e)
            time.sleep(10)

if __name__ == "__main__":
    main()
