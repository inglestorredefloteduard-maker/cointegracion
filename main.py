
import time
import math
import traceback
from dataclasses import dataclass
from typing import Dict, List

import ccxt
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import statsmodels.api as sm
import requests
import yaml

# ------------- Utilidades -------------

def zscore(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / (series.std(ddof=0) + 1e-9)

def hl_estimate_ar1(series: pd.Series) -> float:
    # Half-life de reversión estimando un AR(1). Devuelve minutos aprox (para 1m).
    if series.isna().sum() > 0:
        series = series.dropna()
    if len(series) < 20:
        return np.nan
    y = series.shift(1).dropna()
    x = series.loc[y.index]
    x = sm.add_constant(x)
    try:
        model = sm.OLS(y, x).fit()
        phi = model.params.iloc[1]
        if phi >= 1:
            return np.nan
        hl = -1 / math.log(max(phi, 1e-6))
        return float(hl)
    except Exception:
        return np.nan

@dataclass
class Signal:
    symbol: str
    kind: str
    details: str
    score: float

# ------------- Config -------------

def load_config(path: str = 'config.yaml') -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

# ------------- Bitget (ccxt) -------------

def make_bitget() -> ccxt.bitget:
    ex = ccxt.bitget({'options': {'defaultType': 'swap'}})
    ex.load_markets()
    return ex

def universe_perps_usdt(ex: ccxt.Exchange, top_n: int) -> List[str]:
    markets = ex.markets
    rows = []
    for m in markets.values():
        if m.get('swap') and m.get('quote') == 'USDT' and m.get('active', True):
            info = m.get('info', {})
            vol = info.get('baseVolume24h') or info.get('volume24h') or 0
            try:
                vol = float(vol)
            except Exception:
                vol = 0.0
            rows.append((m['symbol'], vol))
    df = pd.DataFrame(rows, columns=['symbol', 'vol']).sort_values('vol', ascending=False)
    # Garantiza BTC al frente
    ordered = (['BTC/USDT:USDT'] + [s for s in df['symbol'].tolist() if s != 'BTC/USDT:USDT'])
    return ordered[:top_n+1]

def fetch_ohlcv_batch(ex: ccxt.Exchange, symbols: List[str], tf: str, lookback_minutes: int) -> Dict[str, pd.DataFrame]:
    limit = min(max(lookback_minutes, 50), 1000)
    data = {}
    for sym in symbols:
        try:
            ohlcv = ex.fetch_ohlcv(sym, timeframe=tf, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['ts','open','high','low','close','volume'])
            df['ts'] = pd.to_datetime(df['ts'], unit='ms')
            df.set_index('ts', inplace=True)
            data[sym] = df
            time.sleep(ex.rateLimit / 1000.0)
        except Exception as e:
            print(f"[WARN] OHLCV fallo {sym}: {e}")
    return data

# ------------- Señales BTC-neutral -------------

def compute_btc_neutral_signals(data: Dict[str, pd.DataFrame], cfg: dict):
    signals = []
    # Localiza BTC
    btc_key = 'BTC/USDT:USDT' if 'BTC/USDT:USDT' in data else next((k for k in data if k.startswith('BTC/')), None)
    if not btc_key:
        print("[ERROR] No hay BTC en el dataset; añade BTC a tu universo.")
        return signals
    btc = data[btc_key].copy()
    btc['ret'] = np.log(btc['close']).diff()
    btc['zvol'] = zscore(btc['volume'].rolling(30).mean())

    win = max(int(cfg.get('lookback_minutes', 240) // 1), 60)
    btc_ret = btc['ret']

    corr_abs_max = float(cfg.get('corr_abs_max', 0.20))
    z_enter = float(cfg.get('z_enter', 2.0))
    z_exit  = float(cfg.get('z_exit', 0.75))
    min_zvol = float(cfg.get('min_zvol', 1.0))

    for sym, df in data.items():
        if sym == btc_key:
            continue
        d = df.copy()
        d['ret'] = np.log(d['close']).diff()
        d['zvol'] = zscore(d['volume'].rolling(30).mean())

        aligned = pd.concat([btc_ret, d['ret']], axis=1, join='inner')
        aligned.columns = ['btc_ret', 'ret']
        if len(aligned) < win + 5:
            continue

        # Corr rolling con BTC
        corr = aligned['ret'].rolling(win).corr(aligned['btc_ret'])
        last_corr = float(corr.dropna().iloc[-1]) if corr.dropna().size else np.nan

        # Beta rolling y residual idio
        btc_var = aligned['btc_ret'].rolling(win).var()
        cov = aligned['ret'].rolling(win).cov(aligned['btc_ret'])
        beta = (cov / (btc_var + 1e-12)).fillna(method='ffill')

        resid = aligned['ret'] - beta * aligned['btc_ret']
        # Z-score del residual con ventana corta
        resid_rolling = resid.rolling(60)
        resid_z = (resid - resid_rolling.mean()) / (resid_rolling.std(ddof=0) + 1e-9)

        hl = hl_estimate_ar1(resid.dropna())
        last_zvol = float(d['zvol'].dropna().iloc[-1]) if d['zvol'].dropna().size else 0.0
        if pd.isna(last_corr):
            continue

        # DESCORR
        corr_series = corr.dropna()
        dcorr = (corr_series.iloc[-1] - corr_series.iloc[-6]) if corr_series.size >= 6 else 0.0
        if abs(last_corr) < corr_abs_max and dcorr < -0.15 and last_zvol > min_zvol:
            signals.append(Signal(sym, 'DESCORR', f"corr={last_corr:.2f}, Δcorr={dcorr:.2f}, zVol={last_zvol:.2f}", -abs(last_corr)))

        # ID MOM ±
        last_z = float(resid_z.dropna().iloc[-1]) if resid_z.dropna().size else 0.0
        if abs(last_corr) < corr_abs_max and last_zvol > min_zvol:
            if last_z >= z_enter:
                signals.append(Signal(sym, 'ID MOM +', f"z(resid)={last_z:.2f}, corr={last_corr:.2f}, zVol={last_zvol:.2f}, HL≈{(hl if not math.isnan(hl) else float('nan')):.1f}m", last_z))
            elif last_z <= -z_enter:
                signals.append(Signal(sym, 'ID MOM -', f"z(resid)={last_z:.2f}, corr={last_corr:.2f}, zVol={last_zvol:.2f}, HL≈{(hl if not math.isnan(hl) else float('nan')):.1f}m", -last_z))

        # ID MR ▲/▼ (mean reversion) si HL corto
        if abs(last_corr) < corr_abs_max and last_zvol > min_zvol and not math.isnan(hl) and hl <= 20:
            if last_z >= z_enter:
                signals.append(Signal(sym, 'ID MR ▼', f"z(resid)={last_z:.2f} alto, HL≈{hl:.1f}m, corr={last_corr:.2f}", last_z))
            elif last_z <= -z_enter:
                signals.append(Signal(sym, 'ID MR ▲', f"z(resid)={last_z:.2f} bajo, HL≈{hl:.1f}m, corr={last_corr:.2f}", -last_z))

        # BRK OUT ↑/↓ (rango 30/60m)
        try:
            closes = d['close'].dropna()
            if len(closes) >= 60 and abs(last_corr) < corr_abs_max and last_zvol > min_zvol:
                lastp = float(closes.iloc[-1])
                hi30, lo30 = float(closes.iloc[-30:].max()), float(closes.iloc[-30:].min())
                hi60, lo60 = float(closes.iloc[-60:].max()), float(closes.iloc[-60:].min())
                if lastp > hi30 or lastp > hi60:
                    signals.append(Signal(sym, 'BRK OUT ↑', f"last>{'H30' if lastp>hi30 else ''}{'H60' if lastp>hi60 else ''}, corr={last_corr:.2f}, zVol={last_zvol:.2f}", 1.0))
                if lastp < lo30 or lastp < lo60:
                    signals.append(Signal(sym, 'BRK OUT ↓', f"last<{'L30' if lastp<lo30 else ''}{'L60' if lastp<lo60 else ''}, corr={last_corr:.2f}, zVol={last_zvol:.2f}", 1.0))
        except Exception:
            pass

    return signals

# ------------- Telegram -------------

def send_telegram(text: str, cfg: dict):
    tg = cfg.get('telegram', {})
    if not tg.get('enabled'):
        return
    token = tg.get('bot_token')
    chat_id = tg.get('chat_id')
    if not token or not chat_id:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        requests.post(url, json={"chat_id": chat_id, "text": text})
    except Exception as e:
        print(f"[WARN] Telegram fallo: {e}")

# ------------- Loop principal -------------

def main():
    cfg = load_config()
    ex = make_bitget()
    tf = cfg.get('timeframe', '1m')
    lb = int(cfg.get('lookback_minutes', 240))
    refresh = int(cfg.get('refresh_seconds', 60))
    topn = int(cfg.get('universe_top_n', 30))

    uni = universe_perps_usdt(ex, topn)
    if 'BTC/USDT:USDT' not in uni:
        uni = ['BTC/USDT:USDT'] + uni
    print(f"[INFO] Universo {len(uni)} símbolos: {', '.join(uni[:12])}{'...' if len(uni)>12 else ''}")

    while True:
        try:
            data = fetch_ohlcv_batch(ex, uni, tf, lb)
            if not data:
                print("[WARN] No se obtuvieron datos. Reintentando...")
                time.sleep(refresh)
                continue
            signals = compute_btc_neutral_signals(data, cfg)
            signals = sorted(signals, key=lambda s: abs(s.score), reverse=True)
            if signals:
                print("\n===== Señales =====")
                msg_lines = []
                for s in signals[:20]:
                    line = f"[{s.kind}] {s.symbol} :: {s.details}"
                    print(line)
                    msg_lines.append(line)
                send_telegram("\n".join(msg_lines), cfg)
            else:
                print("[INFO] Sin señales en este ciclo.")
        except Exception as e:
            print("[ERROR]", e)
            traceback.print_exc()

        time.sleep(refresh)

if __name__ == '__main__':
    main()
