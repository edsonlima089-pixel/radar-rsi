#!/usr/bin/env python3
"""Radar RSI — verifica o RSI 14 (1D, 4h, 1h, 15m), avisa no Telegram e gera os dados do site.

Também avisa a "entrada na tendência": esticada forte com volume no 1h e o primeiro
recuo do RSI 14 no 5m (sobrevenda na alta, sobrecompra na baixa).

Roda sozinho no GitHub Actions a cada 15 minutos. As listas de ativos e os
limites ficam em config.json. O token do Telegram e o chat ID ficam nos
"Secrets" do repositório (TELEGRAM_TOKEN e TELEGRAM_CHAT_ID).
"""
import datetime as dt
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
BRT = dt.timezone(dt.timedelta(hours=-3))
TFS = ("1d", "4h", "1h", "15m")
LOW = TFS[1:]


def load(name, default):
    try:
        with open(os.path.join(ROOT, name), encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


CFG = load("config.json", {})


def C(key, default):
    return CFG.get(key, default)


HI_D = float(C("diario_sobrecompra_acima_de", 80))
LO_D = float(C("diario_sobrevenda_abaixo_de", 20))
HI_L = float(C("4h_1h_15m_sobrecompra_acima_de", 70))
LO_L = float(C("4h_1h_15m_sobrevenda_abaixo_de", 30))
TG_TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
TG_CHAT = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
WA_PHONE = os.environ.get("WHATSAPP_PHONE", "").strip()
WA_KEY = os.environ.get("WHATSAPP_APIKEY", "").strip()
GA_URL = (os.environ.get("GREENAPI_URL", "").strip() or "https://api.greenapi.com").rstrip("/")
GA_ID = os.environ.get("GREENAPI_ID", "").strip()
GA_TOKEN = os.environ.get("GREENAPI_TOKEN", "").strip()
WA_FILA = []


def wa_ativo():
    return bool(WA_PHONE and ((GA_ID and GA_TOKEN) or WA_KEY))

HTTP = requests.Session()
HTTP.headers["User-Agent"] = "radar-rsi/2.0"
HTTP.mount("https://", requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16))


# ---------------------------------------------------------------- RSI
def rsi(closes, p=14):
    """RSI de Wilder (o mesmo do TradingView). Devolve o último valor."""
    c = [float(x) for x in closes if x is not None and x == x]
    if len(c) < p + 1:
        return None
    g = l = 0.0
    for i in range(1, p + 1):
        d = c[i] - c[i - 1]
        g += max(d, 0)
        l += max(-d, 0)
    g /= p
    l /= p
    for i in range(p + 1, len(c)):
        d = c[i] - c[i - 1]
        g = (g * (p - 1) + max(d, 0)) / p
        l = (l * (p - 1) + max(-d, 0)) / p
    return 100.0 if l == 0 else 100 - 100 / (1 + g / l)


def rsi_series(c, p=14):
    """Série completa do RSI, com None nas primeiras velas."""
    out = [None] * len(c)
    if len(c) < p + 1:
        return out
    g = l = 0.0
    for i in range(1, p + 1):
        d = c[i] - c[i - 1]
        g += max(d, 0)
        l += max(-d, 0)
    g /= p
    l /= p
    out[p] = 100.0 if l == 0 else 100 - 100 / (1 + g / l)
    for i in range(p + 1, len(c)):
        d = c[i] - c[i - 1]
        g = (g * (p - 1) + max(d, 0)) / p
        l = (l * (p - 1) + max(-d, 0)) / p
        out[i] = 100.0 if l == 0 else 100 - 100 / (1 + g / l)
    return out


VELAS = 120


def pack(candles):
    """Últimas velas para o gráfico do site: [tempo, abertura, máxima, mínima, fechamento, rsi]."""
    if not candles:
        return []
    rs = rsi_series([x[4] for x in candles])
    out = []
    for x, r in list(zip(candles, rs))[-VELAS:]:
        out.append([int(x[0])] + [float(f"{v:.6g}") for v in x[1:5]] + [None if r is None else round(r, 1)])
    return out


def velas(ks):
    """Klines da corretora -> [[tempo, abertura, máxima, mínima, fechamento, volume], ...] em ordem."""
    return sorted({int(k[0]) // 1000: [int(k[0]) // 1000, float(k[1]), float(k[2]), float(k[3]), float(k[4]),
                                       float(k[5]) if len(k) > 5 else 0.0] for k in ks}.values())


# ---------------------------------------------------------------- Entrada na tendência (1h + 5m)
def ema_series(v, n):
    k, e, out = 2 / (n + 1), None, []
    for x in v:
        e = x if e is None else e + k * (x - e)
        out.append(e)
    return out


def atr_series(c, n=14):
    out = [None] * len(c)
    if len(c) < n + 1:
        return out
    tr = [0.0] + [max(c[i][2] - c[i][3], abs(c[i][2] - c[i - 1][4]), abs(c[i][3] - c[i - 1][4]))
                  for i in range(1, len(c))]
    a = sum(tr[1:n + 1]) / n
    out[n] = a
    for i in range(n + 1, len(c)):
        a = (a * (n - 1) + tr[i]) / n
        out[i] = a
    return out


def tendencia_1h(c):
    """Procura no gráfico de 1h uma esticada forte, com volume, a favor da tendência (EMA 20 x EMA 50).

    Alta: nas últimas horas o preço subiu da base até o topo pelo menos X vezes o ATR normal,
    com volume acima da média, a EMA 20 está acima da EMA 50 e o preço ainda está acima da base.
    Baixa: o mesmo, ao contrário. Devolve None quando não há esticada válida.
    """
    if not C("tendencia_alerta", True) or len(c) < 80:
        return None
    if not any(len(x) > 5 and x[5] > 0 for x in c[-40:]):
        return None  # sem volume (ex.: forex no Yahoo): não dá para medir
    jan = int(C("tendencia_janela_horas", 24))
    kmax = int(C("tendencia_impulso_max_velas", 12))
    f_atr = float(C("tendencia_esticada_atr", 4))
    f_vol = float(C("tendencia_volume_multiplo", 1.5))
    fech = [x[4] for x in c]
    e20, e50, atr = ema_series(fech, 20), ema_series(fech, 50), atr_series(c)
    n, preco = len(c), fech[-1]
    achados = []
    for d in ("a", "b"):
        faixa = range(n - jan, n)
        if d == "a":
            ie = max(faixa, key=lambda i: c[i][2])
            ib = min(range(max(ie - kmax, 21), ie + 1), key=lambda i: c[i][3])
            ext, base = c[ie][2], c[ib][3]
            if not (e20[-1] > e50[-1] and preco > base):
                continue
        else:
            ie = min(faixa, key=lambda i: c[i][3])
            ib = max(range(max(ie - kmax, 21), ie + 1), key=lambda i: c[i][2])
            ext, base = c[ie][3], c[ib][2]
            if not (e20[-1] < e50[-1] and preco < base):
                continue
        if ib >= ie or not atr[ib - 1]:
            continue
        mov = abs(ext - base)
        if mov < f_atr * atr[ib - 1]:
            continue
        antes = [x[5] for x in c[ib - 20:ib] if x[5] > 0]
        imp = [x[5] for x in c[ib:ie + 1]]
        if len(antes) < 10:
            continue
        vm = (sum(imp) / len(imp)) / (sum(antes) / len(antes))
        if vm < f_vol:
            continue
        achados.append({"d": d, "i": ie, "t_ext": c[ie][0], "ext": ext, "base": base,
                        "pct": (ext / base - 1) * 100, "atr": mov / atr[ib - 1], "vm": vm,
                        "horas": ie - ib + 1, "ema20": e20[-1], "ema50": e50[-1]})
    if not achados:
        return None
    t = max(achados, key=lambda m: m["i"])  # a esticada mais recente
    t.pop("i")
    return t


def gatilho_5m(t, c5, agora=None):
    """Primeira vela de 5m (já fechada) depois do topo/fundo em que o RSI 14 entrou na zona."""
    agora = time.time() if agora is None else agora
    seg = [i for i, x in enumerate(c5) if x[0] >= t["t_ext"]]
    if not seg:
        return None
    if t["d"] == "a":
        ie = max(seg, key=lambda i: c5[i][2])
        lim, entra = float(C("tendencia_rsi5m_sobrevenda", 30)), (lambda v: v < lim)
    else:
        ie = min(seg, key=lambda i: c5[i][3])
        lim, entra = float(C("tendencia_rsi5m_sobrecompra", 70)), (lambda v: v > lim)
    rs = rsi_series([x[4] for x in c5])
    for i in range(ie + 1, len(c5)):
        if c5[i][0] + 300 > agora:
            break  # vela ainda aberta
        if rs[i] is not None and entra(rs[i]):
            return {"t": c5[i][0] + 300, "rsi": rs[i], "preco": c5[i][4]}
    return None


# ---------------------------------------------------------------- Bases de preço (MA12 + RSI do tempo menor)
# (gráfico da tendência, gráfico do RSI, nome)
NIVEIS_TODOS = (("1w", "4h", "semanal"), ("1d", "1h", "diário"), ("4h", "15m", "4h"))
NIVEIS = tuple(n for n in NIVEIS_TODOS if n[0] in C("bases_niveis", ["1w", "1d"]))


def semanal(c1d):
    """Velas diárias -> semanais (semana começando na segunda-feira, como na corretora)."""
    sem = {}
    for x in c1d:
        d = dt.datetime.fromtimestamp(x[0], dt.timezone.utc)
        k = int(x[0]) - d.weekday() * 86400 - (int(x[0]) % 86400)
        if k not in sem:
            sem[k] = [k, x[1], x[2], x[3], x[4]]
        else:
            s = sem[k]
            s[2], s[3], s[4] = max(s[2], x[2]), min(s[3], x[3]), x[4]
    return [sem[k] for k in sorted(sem)]


def media(cs, n=None):
    """Média dos últimos n fechamentos (simples ou exponencial, conforme config)."""
    n = n or int(C("bases_media_periodos", 12))
    fech = [x[4] for x in cs]
    if len(fech) < n:
        return None
    if str(C("bases_media_tipo", "simples")).lower().startswith("exp"):
        return ema_series(fech, n)[-1]
    return sum(fech[-n:]) / n


def bases_de(x):
    """Níveis em que o ativo está numa base agora: {'1w': 'a', '4h': 'b', ...}."""
    lo, hi = float(C("bases_rsi_sobrevenda", 30)), float(C("bases_rsi_sobrecompra", 70))
    out = {}
    for tf_t, tf_r, _ in NIVEIS:
        m, r = (x.get("mm") or {}).get(tf_t), x["rsi"].get(tf_r)
        if m is None or r is None:
            continue
        if x["preco"] > m and r < lo:
            out[tf_t] = "a"
        elif x["preco"] < m and r > hi:
            out[tf_t] = "b"
    return out


def ainda_na_base(x, tf_t, d):
    """Para não repetir o aviso: continua 'na base' até o RSI sair da zona com folga."""
    folga = float(C("bases_folga_rsi", 5))
    tf_r = {a: b for a, b, _ in NIVEIS_TODOS}[tf_t]
    m, r = (x.get("mm") or {}).get(tf_t), x["rsi"].get(tf_r)
    if m is None or r is None:
        return True
    if d == "a":
        return x["preco"] > m and r < float(C("bases_rsi_sobrevenda", 30)) + folga
    return x["preco"] < m and r > float(C("bases_rsi_sobrecompra", 70)) - folga


def state_of(r):
    d = r.get("1d")
    if d is None:
        return ""
    low = [r.get(t) for t in LOW]
    if d < LO_D:
        return "maxv" if all(x is not None and x < LO_L for x in low) else "v"
    if d > HI_D:
        return "maxc" if all(x is not None and x > HI_L for x in low) else "c"
    return ""


# ---------------------------------------------------------------- Cripto (Binance)
BINANCE = ["https://data-api.binance.vision/api/v3/", "https://api.binance.com/api/v3/"]
STABLES = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "EURI", "USD1", "PYUSD", "AEUR",
           "XUSD", "BFUSD", "USDE", "UST", "PAX", "SUSD", "GBP", "TRY", "BRL", "USDS", "RLUSD", "U",
           "USDT", "PAXG", "XAUT", "WBTC", "WBETH", "BNSOL", "USDQ", "USDF", "FRAX", "LISUSD"}
_lock = threading.Lock()
_next = [0.0]
RPS = float(C("binance_consultas_por_segundo", 18))


def _throttle():
    with _lock:
        now = time.monotonic()
        t = max(now, _next[0])
        _next[0] = t + 1.0 / RPS
    if t > now:
        time.sleep(t - now)


def bn(path, params):
    last = "sem resposta"
    for base in BINANCE:
        for _ in range(3):
            _throttle()
            try:
                r = HTTP.get(base + path, params=params, timeout=20)
            except requests.RequestException as e:
                last = str(e)
                time.sleep(1)
                continue
            used = int(r.headers.get("x-mbx-used-weight-1m", "0") or 0)
            if used > 4800:
                time.sleep(15)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (418, 429):
                time.sleep(min(int(r.headers.get("Retry-After", "30") or 30), 60))
                last = f"limite da Binance (HTTP {r.status_code})"
                continue
            last = f"HTTP {r.status_code} {r.text[:120]}"
            break
    raise RuntimeError(last)


WEEX = "https://api-contract.weex.com/capi/v3/market/"
_wlock = threading.Lock()
_wnext = [0.0]
TENTADOS = set()


def wx(path, params):
    last = "sem resposta"
    for _ in range(3):
        with _wlock:
            now = time.monotonic()
            t = max(now, _wnext[0])
            _wnext[0] = t + 1.0 / float(C("weex_consultas_por_segundo", 40))
        if t > now:
            time.sleep(t - now)
        try:
            r = HTTP.get(WEEX + path, params=params, timeout=20)
        except requests.RequestException as e:
            last = str(e)
            time.sleep(1)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (418, 429):
            time.sleep(12)
            last = f"limite da WEEX (HTTP {r.status_code})"
            continue
        last = f"HTTP {r.status_code} {r.text[:120]}"
        break
    raise RuntimeError(last)


TIPO_PT = {"Stocks": "Ação", "Indices": "Índice/ETF", "Metals": "Metal", "Forex": "Forex",
           "Commodities": "Commodity", "Pre-IPO": "Pré-IPO"}


def norm_crypto(s):
    s = "".join(ch for ch in s.upper() if ch.isalnum())
    return s if s.endswith("USDT") else s + "USDT"


def is_stable(t):
    """Moeda presa ao dólar: preço perto de 1 e quase sem variação."""
    try:
        p, h, l = float(t["lastPrice"]), float(t["highPrice"]), float(t["lowPrice"])
    except (KeyError, ValueError):
        return False
    return 0.97 < p < 1.03 and h - l < 0.012


def crypto_exchange(fonte):
    """Criptos da WEEX (contratos perpétuos em USDT) ou da Binance (à vista em USDT)."""
    api = wx if fonte == "weex" else bn
    tick = api("ticker/24hr", {})
    if isinstance(tick, dict):
        tick = tick.get("data") or []
    base, tipo = {}, {}
    if fonte == "weex":
        info = api("exchangeInfo", {})
        aceitos = {"PERPETUAL"} | ({"TRADIFI_PERPETUAL"} if C("weex_tradfi", True) else set())
        for s in info.get("symbols", []):
            if s.get("contractType") in aceitos and s.get("quoteAsset") == "USDT":
                base[s["symbol"]] = s.get("baseAsset") or s["symbol"][:-4]
                if s["contractType"] == "TRADIFI_PERPETUAL":
                    tipo[s["symbol"]] = TIPO_PT.get(s.get("underlyingType"), s.get("underlyingType") or "TradFi")
        tick = [t for t in tick if t.get("symbol") in base]
    by_sym = {t["symbol"]: t for t in tick}
    fora = {norm_crypto(s) for s in C("cripto_excluir", [])}
    ok = [t for t in tick if t["symbol"].endswith("USDT") and t["symbol"] not in fora
          and float(t.get("count", 1)) > 0 and float(t["lastPrice"]) > 0
          and (t["symbol"] in tipo or (t["symbol"][:-4] not in STABLES and not is_stable(t)))]
    ok.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)
    want = [t["symbol"] for t in ok[: int(C("cripto_top_volume", 2000))]]

    def idf(sym):
        return ("tradfi:" if sym in tipo else "cripto:") + sym
    errs = []
    for s in C("cripto_extras", []):
        s = norm_crypto(s)
        if s not in by_sym:
            errs.append(f"{s}: par não existe na {fonte.upper()}")
        elif s not in want:
            want.append(s)
    TENTADOS.update(idf(s) for s in want)
    mult = 100.0 if fonte == "weex" else 1.0

    def one(sym):
        r, g, todas = {}, {}, {}
        for tf in TFS:
            cs = velas(api("klines", {"symbol": sym, "interval": tf, "limit": 250}))
            r[tf] = rsi([x[4] for x in cs])
            g[tf] = pack(cs)
            todas[tf] = cs
        mercado = "TradFi" if sym in tipo else "Cripto"
        tend = tendencia_1h(todas["1h"]) if mercado in C("tendencia_mercados", ["Cripto"]) else None
        mm = None
        if mercado in C("bases_mercados", ["Cripto"]):
            mm = {"4h": media(todas["4h"]), "1d": media(todas["1d"]), "1w": media(semanal(todas["1d"]))}
        if tend:
            try:
                tend["gatilho"] = gatilho_5m(tend, velas(api("klines", {"symbol": sym, "interval": "5m", "limit": 300})))
            except Exception as e:  # noqa: BLE001
                print(f"{sym} 5m: {e}")
        t = by_sym[sym]
        rsi5 = None
        if mm and C("entrada_5m_alerta", True):
            prov = {"mm": mm, "rsi": r, "preco": float(t["lastPrice"])}
            if bases_de(prov):
                try:
                    rsi5 = rsi([x[4] for x in velas(api("klines", {"symbol": sym, "interval": "5m", "limit": 120}))])
                except Exception as e:  # noqa: BLE001
                    print(f"{sym} 5m: {e}")
        nome = base.get(sym) or sym[:-4]
        link = ("https://www.weex.com/pt/futures/" + nome + "-USDT" if fonte == "weex"
                else "https://www.tradingview.com/chart/?symbol=BINANCE%3A" + sym)
        return {"id": idf(sym), "nome": nome, "mercado": mercado,
                "sub": tipo.get(sym, ""), "tv": "BINANCE:" + sym, "link": link,
                "preco": float(t["lastPrice"]), "var": float(t["priceChangePercent"]) * mult,
                "vol": float(t["quoteVolume"]), "rsi": r, "graf": g, "tend": tend, "mm": mm,
                "abre_d": todas["1d"][-1][1] if todas.get("1d") else None, "rsi5": rsi5}

    out = []
    with ThreadPoolExecutor(int(C("conexoes_paralelas", 12))) as ex:
        futs = [(s, ex.submit(one, s)) for s in want]
        for s, f in futs:
            try:
                out.append(f.result())
            except Exception as e:  # noqa: BLE001
                errs.append(f"{s}: {e}")
    return out, errs


# ---------------------------------------------------------------- Ações, índices (Yahoo)
TV_IDX = {"^BVSP": "BMFBOVESPA:IBOV", "^GSPC": "SP:SPX", "^IXIC": "NASDAQ:IXIC", "^DJI": "DJ:DJI",
          "^NDX": "NASDAQ:NDX", "^RUT": "TVC:RUT", "^VIX": "TVC:VIX", "^SOX": "NASDAQ:SOX"}


def to_list(df):
    """DataFrame do Yahoo -> [[tempo, abertura, máxima, mínima, fechamento], ...]"""
    if df is None:
        return []
    vol = df["Volume"] if "Volume" in df.columns else [0.0] * len(df)
    return [[int(ts.timestamp()), float(o), float(h), float(l), float(c), float(v) if v == v else 0.0]
            for ts, o, h, l, c, v in zip(df.index, df["Open"], df["High"], df["Low"], df["Close"], vol)]


def four_h(df):
    """Junta velas de 1h em blocos de 4h contados a partir da abertura de cada dia."""
    out = []
    if df is None:
        return out
    for _, day in df.groupby(df.index.date):
        v = to_list(day)
        for i in range(0, len(v), 4):
            b = v[i:i + 4]
            out.append([b[0][0], b[0][1], max(x[2] for x in b), min(x[3] for x in b), b[-1][4]])
    return out


def yahoo(items):
    """items: lista de dicts com nome, mercado, yahoo (ticker no Yahoo) e tv."""
    if not items:
        return [], []
    import pandas as pd
    import yfinance as yf

    tickers = [i["yahoo"] for i in items]

    def dl(period, interval, lista=None):
        res, lista = {}, tickers if lista is None else lista
        for i in range(0, len(lista), 60):
            part = lista[i:i + 60]
            try:
                df = yf.download(part, period=period, interval=interval, group_by="ticker",
                                 auto_adjust=False, progress=False, threads=4)
            except Exception as e:  # noqa: BLE001
                print(f"Yahoo {interval}: {e}")
                continue
            for t in part:
                try:
                    sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    cols = ["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in sub.columns else [])
                    s = sub[cols].dropna(subset=["Open", "High", "Low", "Close"])
                    res[t] = s if len(s) else None
                except Exception:  # noqa: BLE001
                    res[t] = None
            time.sleep(1)
        return res

    TENTADOS.update(f"{i['mercado']}:{i['nome']}" for i in items)
    d, h, m = dl("1y", "1d"), dl("60d", "1h"), dl("10d", "15m")
    out, errs = [], []
    for it in items:
        t = it["yahoo"]
        sd, sh, sm = d.get(t), h.get(t), m.get(t)
        if sd is None or len(sd) < 15:
            errs.append(f"{it['nome']}: sem dados no Yahoo")
            continue
        cs = {"1d": to_list(sd), "4h": four_h(sh), "1h": to_list(sh), "15m": to_list(sm)}
        r = {tf: rsi([x[4] for x in cs[tf]]) for tf in TFS}
        preco = cs["1d"][-1][4]
        var = (preco / cs["1d"][-2][4] - 1) * 100 if len(cs["1d"]) > 1 else None
        out.append({"id": f"{it['mercado']}:{it['nome']}", "nome": it["nome"], "mercado": it["mercado"],
                    "tv": it["tv"], "link": "https://www.tradingview.com/chart/?symbol=" + it["tv"].replace(":", "%3A"),
                    "preco": preco, "var": var, "vol": 0, "rsi": r,
                    "tend": tendencia_1h(cs["1h"]) if it["mercado"] in C("tendencia_mercados", ["Cripto"]) else None,
                    "graf": {tf: pack(cs[tf]) for tf in TFS}, "_y": t})
    # 5 minutos só para quem está com esticada forte no 1h
    com = [x for x in out if x["tend"]]
    if com:
        m5 = dl("5d", "5m", [x["_y"] for x in com])
        for x in com:
            c5 = to_list(m5.get(x["_y"]))
            if c5:
                x["tend"]["gatilho"] = gatilho_5m(x["tend"], c5)
    for x in out:
        x.pop("_y", None)
    return out, errs


def stock_items():
    items, seen = [], set()
    for s in C("b3", []):
        s = s.strip().upper()
        if s and ("B3", s) not in seen:
            seen.add(("B3", s))
            items.append({"nome": s, "mercado": "B3", "yahoo": s if s.startswith("^") else s + ".SA",
                          "tv": TV_IDX.get(s, "BMFBOVESPA:" + s)})
    for s in C("eua", []):
        s = s.strip().upper()
        if s and ("EUA", s) not in seen:
            seen.add(("EUA", s))
            items.append({"nome": s, "mercado": "EUA", "yahoo": s, "tv": TV_IDX.get(s, s.replace("-", "."))})
    return items


# ---------------------------------------------------------------- WhatsApp (CallMeBot)
def wa_guardar(text, maximo=False):
    """Guarda a mensagem; no fim da verificação tudo vai junto para o WhatsApp."""
    nivel = str(C("whatsapp_alertas", "todos")).lower()
    if wa_ativo() and nivel != "nenhum" and (nivel == "todos" or maximo):
        WA_FILA.append(text)


def wa_enviar():
    if not WA_FILA:
        return
    limite = 3500 if GA_ID else 1400
    blocos, atual = [], ""
    for t in WA_FILA:
        t = t[:limite]
        if atual and len(atual) + len(t) + 2 > limite:
            blocos.append(atual)
            atual = ""
        atual = (atual + "\n\n" + t) if atual else t
    if atual:
        blocos.append(atual)
    for b in blocos[: int(C("whatsapp_max_mensagens", 6))]:
        try:
            if GA_ID and GA_TOKEN:  # GREEN-API
                numero = "".join(ch for ch in WA_PHONE if ch.isdigit())
                r = HTTP.post(f"{GA_URL}/waInstance{GA_ID}/sendMessage/{GA_TOKEN}",
                              json={"chatId": numero + "@c.us", "message": b, "linkPreview": False}, timeout=30)
            else:  # CallMeBot
                r = HTTP.get("https://api.callmebot.com/whatsapp.php",
                             params={"phone": WA_PHONE, "text": b, "apikey": WA_KEY}, timeout=30)
            if r.status_code != 200:
                print("WhatsApp recusou:", r.status_code, r.text[:200])
        except requests.RequestException as e:
            print("WhatsApp falhou:", e)
        time.sleep(4)


# ---------------------------------------------------------------- Telegram
def send(text, maximo=False):
    wa_guardar(text, maximo)
    if not (TG_TOKEN and TG_CHAT):
        print("[Telegram não configurado]\n" + text)
        return False
    for _ in range(3):
        try:
            r = HTTP.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                          data={"chat_id": TG_CHAT, "text": text[:4000], "disable_web_page_preview": "true"},
                          timeout=20)
        except requests.RequestException as e:
            print("Telegram falhou:", e)
            time.sleep(2)
            continue
        if r.status_code == 429:
            time.sleep(min(int(r.json().get("parameters", {}).get("retry_after", 5)), 30))
            continue
        if r.status_code != 200:
            print("Telegram recusou:", r.status_code, r.text[:200])
            return False
        time.sleep(0.5)
        return True
    return False


def num(x, casas=2):
    if x is None:
        return "–"
    s = f"{x:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def preco_txt(p):
    if p is None:
        return "–"
    if p >= 1:
        return num(p, 2)
    return f"{p:.6g}".replace(".", ",")


def rsi_line(r):
    return " | ".join(f"{tf.upper()} {num(r.get(tf), 1)}" for tf in TFS)


TITULO = {"maxc": "🚨 ALERTA MÁXIMO de sobrecompra", "maxv": "🚨 ALERTA MÁXIMO de sobrevenda",
          "c": "⚠️ Sobrecompra no diário", "v": "⚠️ Sobrevenda no diário"}
RANK = {"maxc": 2, "maxv": 2, "c": 1, "v": 1}


def card(a):
    link = a.get("link") or "https://www.tradingview.com/chart/?symbol=" + a["tv"].replace(":", "%3A")
    return (f"{TITULO[a['estado']]}\n{a['nome']} ({mercado_txt(a)}) · {preco_txt(a['preco'])}\n"
            f"RSI {rsi_line(a['rsi'])}\n{link}")


TIT_T = {"a": "🎯 ENTRADA NA TENDÊNCIA DE ALTA (1h)", "b": "🎯 ENTRADA NA TENDÊNCIA DE BAIXA (1h)"}


def pct_txt(x):
    return ("+" if x > 0 else "") + num(x, 1) + "%"


def tend_resumo(a):
    """Texto curto da esticada, usado no histórico do site."""
    t, g = a["tend"], a["tend"].get("gatilho") or {}
    zona = "sobrevenda" if t["d"] == "a" else "sobrecompra"
    return (f"1h {pct_txt(t['pct'])} em {t['horas']}h, volume {num(t['vm'], 1)}x · "
            f"5m RSI {num(g.get('rsi'), 1)} (1ª {zona}) · base {preco_txt(t['base'])}")


def card_tend(a):
    t, g = a["tend"], a["tend"]["gatilho"]
    link = a.get("link") or "https://www.tradingview.com/chart/?symbol=" + a["tv"].replace(":", "%3A")
    sobe = t["d"] == "a"
    recuo = (a["preco"] - t["ext"]) / (t["base"] - t["ext"]) * 100 if t["base"] != t["ext"] else 0
    return (f"{TIT_T[t['d']]}\n{a['nome']} ({mercado_txt(a)}) · {preco_txt(a['preco'])}\n"
            f"1h: {'subiu' if sobe else 'caiu'} {pct_txt(t['pct'])} em {t['horas']}h "
            f"({num(t['atr'], 1)}x o ATR) com volume {num(t['vm'], 1)}x a média\n"
            f"5m: RSI {num(g['rsi'], 1)}, primeira {'sobrevenda' if sobe else 'sobrecompra'} desde o "
            f"{'topo' if sobe else 'fundo'}\n"
            f"{'Topo' if sobe else 'Fundo'} {preco_txt(t['ext'])} · Base da esticada {preco_txt(t['base'])} · "
            f"devolveu {num(recuo, 0)}% do movimento\n"
            f"Tendência perde força se {'perder' if sobe else 'passar'} a base de {preco_txt(t['base'])}\n{link}")


def mercado_txt(a):
    return f"{a['sub']} WEEX" if a.get("sub") else a["mercado"]


def linha_curta(a):
    return f"• {a['nome']} ({mercado_txt(a)}) RSI 1D {num(a['rsi']['1d'], 1)}"


def arquivo(x):
    """Nome de arquivo seguro para o gráfico de um ativo."""
    base = (x["mercado"] + "_" + x["nome"]).lower()
    return "".join(ch if ch.isalnum() else "_" for ch in base)


def r1(x):
    return None if x is None else round(x, 1)


def sig(x):
    if x is None:
        return None
    return float(f"{x:.6g}")


# ---------------------------------------------------------------- execução
def main():
    st = load("state.json", {})
    prev = st.get("alertas", {})
    hist = st.get("historico", [])
    ativos, erros = [], []
    agora = dt.datetime.now(BRT)

    fontes = [C("cripto_fonte", "weex")] + ["binance"]
    fontes = list(dict.fromkeys(f.lower() for f in fontes))
    fonte_ok = ""
    for fonte in fontes:
        try:
            a, e = crypto_exchange(fonte)
            ativos += a
            erros += e
            fonte_ok = fonte
            st.pop(fonte + "_bloqueada", None)
            break
        except Exception as e:  # noqa: BLE001
            erros.append(f"{fonte.upper()}: {e}")
            if not st.get(fonte + "_bloqueada"):
                send(f"Radar RSI: a {fonte.upper()} recusou o servidor ({str(e)[:100]}). Tentando outra fonte de criptos.")
                st[fonte + "_bloqueada"] = True
    if not fonte_ok:
        reserva = [{"nome": s.replace("-USD", ""), "mercado": "Cripto", "yahoo": s,
                    "tv": "BINANCE:" + s.replace("-USD", "USDT")} for s in C("cripto_reserva_yahoo", [])]
        a, e = yahoo(reserva)
        ativos += a
        erros += e

    a, e = yahoo(stock_items())
    ativos += a
    erros += e

    # estados e novos alertas
    ids = {x["id"] for x in ativos}
    novos = {k: v for k, v in prev.items() if k not in ids and k in TENTADOS}  # sem dados agora: mantém
    disparar = []
    for x in ativos:
        s = state_of(x["rsi"])
        x["estado"] = s
        p = prev.get(x["id"], "")
        if s and s != p and p != "max" + s:  # não avisa de novo quando cai de máximo para normal
            disparar.append(x)
        elif s:
            novos[x["id"]] = s if p != "max" + s else p

    if not st.get("iniciado"):
        if send(f"Radar RSI ligado. Monitorando {len(ativos)} ativos a cada 15 minutos.\n"
                f"Alerta: RSI 14 diário acima de {num(HI_D, 0)} ou abaixo de {num(LO_D, 0)}.\n"
                f"Alerta máximo: além disso, 4h, 1h e 15m acima de {num(HI_L, 0)} ou abaixo de {num(LO_L, 0)}."):
            st["iniciado"] = True

    disparar.sort(key=lambda x: (-RANK[x["estado"]], x["nome"]))
    maximos = [x for x in disparar if x["estado"].startswith("max")]
    normais = [x for x in disparar if not x["estado"].startswith("max")]
    enviados = []
    for x in maximos:
        if send(card(x), True):
            novos[x["id"]] = x["estado"]
            enviados.append(x)
    if normais and C("telegram_alertas_normais", True):
        site = C("endereco_do_site", "")
        for kind in ("c", "v"):
            grupo = [x for x in normais if x["estado"] == kind]
            for i in range(0, len(grupo), 25):
                parte = grupo[i:i + 25]
                txt = TITULO[kind] + f" ({len(parte)})\n" + "\n".join(linha_curta(x) for x in parte)
                if site:
                    txt += "\n\nDetalhes: " + site
                if send(txt):
                    for x in parte:
                        novos[x["id"]] = x["estado"]
                        enviados.append(x)
    elif normais:
        for x in normais:
            novos[x["id"]] = x["estado"]
            enviados.append(x)

    for x in enviados:
        hist.insert(0, {"t": agora.isoformat(timespec="minutes"), "n": x["nome"], "m": x["mercado"],
                        "e": x["estado"], "r": [r1(x["rsi"].get(t)) for t in TFS]})

    # entrada na tendência (esticada no 1h + primeira sobrevenda/sobrecompra no 5m)
    if C("tendencia_alerta", True):
        if not st.get("tendencia_iniciado"):
            if send("Radar RSI: novo alerta ligado 🎯 ENTRADA NA TENDÊNCIA.\n"
                    f"Quando um ativo esticar forte no gráfico de 1h (pelo menos {num(float(C('tendencia_esticada_atr', 4)), 0)}x o ATR, "
                    f"com volume {num(float(C('tendencia_volume_multiplo', 1.5)), 1)}x a média) a favor da tendência "
                    "(EMA 20 acima da EMA 50 na alta, abaixo na baixa), o robô espera o primeiro recuo: "
                    f"RSI 14 do 5m abaixo de {num(float(C('tendencia_rsi5m_sobrevenda', 30)), 0)} na alta "
                    f"ou acima de {num(float(C('tendencia_rsi5m_sobrecompra', 70)), 0)} na baixa. "
                    "Um aviso por esticada."):
                st["tendencia_iniciado"] = True
        ja = st.get("tendencia", {})
        marcados, fila = {}, []
        janela = float(C("tendencia_alerta_ate_minutos", 45)) * 60
        for x in ativos:
            t = x.get("tend")
            if not t:
                continue
            chave = f"{t['d']}{t['t_ext']}"
            g = t.get("gatilho")
            if ja.get(x["id"]) == chave:
                marcados[x["id"]] = chave  # já avisado nesta esticada
            elif g:
                valido = g["preco"] > t["base"] if t["d"] == "a" else g["preco"] < t["base"]
                if valido and time.time() - g["t"] <= janela:
                    fila.append(x)
                else:
                    marcados[x["id"]] = chave  # aconteceu há muito tempo: não avisa atrasado
        fila.sort(key=lambda x: -x["tend"]["vm"])
        lim = int(C("tendencia_max_avisos_por_vez", 15))
        for x in fila[:lim]:
            if send(card_tend(x)):
                marcados[x["id"]] = f"{x['tend']['d']}{x['tend']['t_ext']}"
                hist.insert(0, {"t": agora.isoformat(timespec="minutes"), "n": x["nome"], "m": x["mercado"],
                                "e": "t" + x["tend"]["d"], "x": tend_resumo(x),
                                "r": [r1(x["rsi"].get(t)) for t in TFS]})
        resto = fila[lim:]
        if resto:
            txt = f"🎯 Mais {len(resto)} entradas na tendência agora:\n" + "\n".join(
                f"• {x['nome']} ({mercado_txt(x)}) {'alta' if x['tend']['d'] == 'a' else 'baixa'} · "
                f"1h {pct_txt(x['tend']['pct'])} · 5m RSI {num(x['tend']['gatilho']['rsi'], 1)}" for x in resto)
            if C("endereco_do_site", ""):
                txt += "\n\nDetalhes: " + C("endereco_do_site", "")
            if send(txt):
                for x in resto:
                    marcados[x["id"]] = f"{x['tend']['d']}{x['tend']['t_ext']}"
        for k, v in ja.items():  # guarda por 2 dias, para não repetir se a esticada sumir e voltar
            if k not in marcados and time.time() - int(v[1:]) < 2 * 86400:
                marcados[k] = v
        st["tendencia"] = marcados
        tend_enviados = len(fila)
    else:
        tend_enviados = 0

    # bases de preço (MA12 no gráfico maior + RSI 30/70 no gráfico menor), filtradas pelo BTC
    btc_dir, bases_enviadas = None, 0
    btc = next((x for x in ativos if x["nome"] == "BTC" and x["mercado"] == "Cripto" and x.get("mm")), None)
    regra_media = str(C("bases_btc_regra", "dia")).lower().startswith("media")
    btc_ref = None  # abertura do dia (padrão) ou média 12 do diário
    if btc:
        btc_ref = btc["mm"].get("1d") if regra_media else btc.get("abre_d")
    if btc_ref:
        btc_dir = "a" if btc["preco"] > btc_ref else "b"
    btc_regra = ("acima da média 12 do diário" if regra_media else "dia positivo: preço acima da abertura de hoje",
                 "abaixo da média 12 do diário" if regra_media else "dia negativo: preço abaixo da abertura de hoje")
    btc_ref_nome = "média 12 do diário" if regra_media else "abertura do dia"
    if C("bases_alerta", True):
        filtro = C("bases_filtro_btc", True) and btc_dir
        ja = st.get("bases", {})
        marc, novas = {}, {n[0]: [] for n in NIVEIS}
        for x in ativos:
            if not x.get("mm"):
                continue
            x["bases"] = bases_de(x)
            for tf_t, d in x["bases"].items():
                k = f"{x['id']}|{tf_t}"
                if ja.get(k) == d:
                    marc[k] = d
                elif not filtro or d == btc_dir:
                    novas[tf_t].append(x)
            for tf_t, d in ((k.split("|")[1], v) for k, v in ja.items() if k.startswith(x["id"] + "|") and k.split("|")[1] in novas):
                k = f"{x['id']}|{tf_t}"
                if k not in marc and ainda_na_base(x, tf_t, d):
                    marc[k] = d  # ainda perto da zona: não repete
        if not st.get("bases_iniciado"):
            # primeira vez: registra o que já está na base, sem disparar uma enxurrada de avisos
            for tf_t, lst in novas.items():
                for x in lst:
                    marc[f"{x['id']}|{tf_t}"] = x["bases"][tf_t]
            txt = ("Radar RSI: novo alerta ligado 📍 BASES DE PREÇO (só criptos da WEEX).\n"
                   f"Semanal: preço acima da média {C('bases_media_periodos', 12)} semanal e RSI 4h abaixo de "
                   f"{num(float(C('bases_rsi_sobrevenda', 30)), 0)} (alta) — ou abaixo da média e RSI 4h acima de "
                   f"{num(float(C('bases_rsi_sobrecompra', 70)), 0)} (baixa).\n"
                   "Diário: mesma regra com a média diária e o RSI 1h.\n"
                   + (f"Filtro do BTC: {btc_regra[0]} → só avisos de alta; {btc_regra[1]} → só de baixa.\n"
                      if C("bases_filtro_btc", True) else "")
                   + (f"BTC agora: {'🟢 em alta' if btc_dir == 'a' else '🔴 em baixa'} no dia "
                      f"(preço {preco_txt(btc['preco'])} · {btc_ref_nome} {preco_txt(btc_ref)})." if btc_dir else ""))
            if send(txt):
                st["bases_iniciado"] = True
                st["bases_regra"] = btc_ref_nome
            novas = {k: [] for k in novas}
        elif st.get("bases_regra") != btc_ref_nome and C("bases_filtro_btc", True):
            if send(f"Radar RSI · 📍 Bases de preço: o filtro do BTC agora usa a {btc_ref_nome}.\n"
                    f"{btc_regra[0].capitalize()} → só avisos de alta; {btc_regra[1]} → só de baixa."
                    + (f"\nBTC agora: {'🟢 em alta' if btc_dir == 'a' else '🔴 em baixa'} no dia "
                       f"(preço {preco_txt(btc['preco'])} · {btc_ref_nome} {preco_txt(btc_ref)})." if btc_dir else "")):
                st["bases_regra"] = btc_ref_nome
        lado = {"a": ("🟢", "ALTA", "<", "acima"), "b": ("🔴", "BAIXA", ">", "abaixo")}
        lim = int(C("bases_max_por_nivel", 25))
        for d in ("a", "b"):
            msgs, regs = [], []
            for tf_t, tf_r, nome in NIVEIS:
                lst = sorted([x for x in novas[tf_t] if x["bases"][tf_t] == d], key=lambda x: -(x.get("vol") or 0))
                if not lst:
                    continue
                zona = num(float(C("bases_rsi_sobrevenda", 30) if d == "a" else C("bases_rsi_sobrecompra", 70)), 0)
                linhas = []
                for x in lst[:lim]:
                    dist = pct_txt((x["preco"] / x["mm"][tf_t] - 1) * 100)
                    estrela = " ⭐" if sum(1 for v in x["bases"].values() if v == d) > 1 else ""
                    linhas.append(f"• {x['nome']} {preco_txt(x['preco'])} · RSI {tf_r} {num(x['rsi'][tf_r], 1)} · "
                                  f"{dist} da média{estrela}")
                    regs.append((x, tf_t, {"t": agora.isoformat(timespec="minutes"), "n": x["nome"], "m": x["mercado"],
                                           "e": "b" + d, "x": f"Base do {nome} · RSI {tf_r} {num(x['rsi'][tf_r], 1)} · "
                                                              f"{dist} da média {C('bases_media_periodos', 12)}",
                                           "r": [r1(x["rsi"].get(t)) for t in TFS]}))
                if len(lst) > lim:
                    linhas.append(f"… e mais {len(lst) - lim} (veja no site)")
                    regs += [(x, tf_t, None) for x in lst[lim:]]
                msgs.append(f"Base do {nome.upper()} · preço {lado[d][3]} da média {C('bases_media_periodos', 12)} "
                            f"do {nome} e RSI {tf_r} {lado[d][2]} {zona}:\n" + "\n".join(linhas))
            if not msgs:
                continue
            cab = (f"📍 BASES DE PREÇO · tendência de {lado[d][1]} {lado[d][0]}\n"
                   + (f"BTC em {lado[btc_dir][1].lower()} no dia ({btc_regra[0 if btc_dir == 'a' else 1]})\n" if btc_dir else ""))
            rod = ("\n\n⭐ = base em mais de um tempo gráfico" if any("⭐" in m for m in msgs) else "")
            if C("endereco_do_site", ""):
                rod += "\nSite: " + C("endereco_do_site", "")
            # junta os níveis numa mensagem só, se couber no Telegram
            partes, atual = [], cab
            for m in msgs:
                if len(atual) + len(m) + len(rod) + 2 > 3900 and atual != cab:
                    partes.append(atual)
                    atual = cab
                atual += "\n" + m + "\n"
            partes.append(atual.rstrip() + rod)
            ok = all([send(p) for p in partes])
            if ok:
                for x, tf_t, h in regs:
                    marc[f"{x['id']}|{tf_t}"] = d
                    if h:
                        hist.insert(0, h)
                bases_enviadas += len({x["id"] for x, _, _ in regs})
        st["bases"] = marc

        # 🎯 ponto de entrada: ativo numa base (semanal/diário) e o RSI 5m também na zona
        if C("entrada_5m_alerta", True):
            lo5, hi5 = float(C("entrada_rsi5m_sobrevenda", 30)), float(C("entrada_rsi5m_sobrecompra", 70))
            folga = float(C("bases_folga_rsi", 5))
            gap = float(C("entrada_intervalo_min_minutos", 60)) * 60
            ent_ant, ent, sinais = st.get("entradas", {}), {}, []
            agora_ts = time.time()
            for x in ativos:
                r5 = x.get("rsi5")
                if r5 is None or not x.get("bases"):
                    continue
                for tf_t, tf_r, nome in NIVEIS:
                    d = x["bases"].get(tf_t)
                    if not d or (filtro and d != btc_dir):
                        continue
                    k = f"{x['id']}|{tf_t}"
                    ant = ent_ant.get(k) or {}
                    dentro = r5 < lo5 if d == "a" else r5 > hi5
                    perto = r5 < lo5 + folga if d == "a" else r5 > hi5 - folga
                    if dentro and not ant.get("z") and agora_ts - ant.get("t", 0) >= gap:
                        sinais.append((x, tf_t, tf_r, nome, d))
                        ent[k] = {"z": True, "t": agora_ts, "pend": True}
                    else:
                        ent[k] = {"z": bool(ant.get("z") and perto) or dentro, "t": ant.get("t", 0)}
            for d in ("a", "b"):
                lst = [s_ for s_ in sinais if s_[4] == d]
                if not lst:
                    continue
                por = {}
                for s_ in lst:
                    por.setdefault(s_[0]["id"], []).append(s_)
                grupos = sorted(por.values(), key=lambda g: (-len(g), g[0][1] != "1w", -(g[0][0].get("vol") or 0)))
                linhas = []
                for g in grupos[:30]:
                    x = g[0][0]
                    niveis = " + ".join(nome for _, _, _, nome, _ in g)
                    rsis = " · ".join(f"RSI {tf_r} {num(x['rsi'][tf_r], 1)}" for _, _, tf_r, _, _ in g)
                    estrela = " ⭐" if len(g) > 1 else ""
                    linhas.append(f"• {x['nome']} {preco_txt(x['preco'])} · base do {niveis}{estrela}\n"
                                  f"  {rsis} · RSI 5m {num(x['rsi5'], 1)}\n  {x['link']}")
                if len(grupos) > 30:
                    linhas.append(f"… e mais {len(grupos) - 30} (veja no site)")
                if any(len(g) > 1 for g in grupos[:30]):
                    linhas.append("⭐ = base no semanal e no diário ao mesmo tempo")
                txt = (f"🎯 PONTO DE ENTRADA · {'ALTA 🟢' if d == 'a' else 'BAIXA 🔴'}\n"
                       f"Base de preço + RSI 5m {'abaixo de ' + num(lo5, 0) if d == 'a' else 'acima de ' + num(hi5, 0)}"
                       + (f" · BTC em {'alta' if btc_dir == 'a' else 'baixa'} no dia" if btc_dir else "") + "\n\n"
                       + "\n".join(linhas))
                if send(txt[:3990]):
                    for x, tf_t, tf_r, nome, _ in lst:
                        ent[f"{x['id']}|{tf_t}"].pop("pend", None)
                        hist.insert(0, {"t": agora.isoformat(timespec="minutes"), "n": x["nome"], "m": x["mercado"],
                                        "e": "e" + d, "x": f"Base do {nome} · RSI {tf_r} {num(x['rsi'][tf_r], 1)} + "
                                                           f"RSI 5m {num(x['rsi5'], 1)}",
                                        "r": [r1(x["rsi"].get(t)) for t in TFS]})
            for k, v in ent_ant.items():
                if k not in ent and agora_ts - v.get("t", 0) < gap:
                    ent[k] = {"z": False, "t": v["t"]}
            for k, v in list(ent.items()):
                if v.pop("pend", None):
                    ent[k] = {"z": False, "t": 0}  # não foi enviado: tenta de novo na próxima
            st["entradas"] = ent
    hist = hist[:300]

    # resumo diário
    hora = C("resumo_diario_hora", 9)
    hoje = agora.date().isoformat()
    if hora is not None and agora.hour >= int(hora) and st.get("resumo") != hoje and ativos:
        em = sorted([x for x in ativos if x["estado"]], key=lambda x: (-RANK[x["estado"]], x["nome"]))
        txt = f"Resumo do Radar RSI · {agora:%d/%m %H:%M}\n{len(ativos)} ativos monitorados, {len(em)} em alerta.\n"
        for kind in ("maxc", "maxv", "c", "v"):
            g = [x for x in em if x["estado"] == kind]
            if g:
                txt += f"\n{TITULO[kind]} ({len(g)})\n" + "\n".join(linha_curta(x) for x in g[:40]) + "\n"
        if not em:
            txt += "\nNenhum ativo nas zonas de alerta agora."
        ta = sum(1 for x in ativos if x.get("tend") and x["tend"]["d"] == "a")
        tb = sum(1 for x in ativos if x.get("tend") and x["tend"]["d"] == "b")
        if C("tendencia_alerta", True):
            txt += f"\n🎯 Com esticada forte no 1h agora: {ta} em alta, {tb} em baixa."
        if C("bases_alerta", True) and btc_dir:
            nb = sum(1 for x in ativos if any(v == btc_dir for v in (x.get("bases") or {}).values()))
            txt += (f"\n📍 BTC {'🟢 em alta' if btc_dir == 'a' else '🔴 em baixa'} no dia · "
                    f"{nb} criptos numa base de {'alta' if btc_dir == 'a' else 'baixa'} agora.")
        if C("endereco_do_site", ""):
            txt += "\nSite: " + C("endereco_do_site", "")
        if send(txt, True):
            st["resumo"] = hoje

    if wa_ativo() and not st.get("wa_iniciado"):
        WA_FILA.insert(0, f"Radar RSI ligado no WhatsApp. Monitorando {len(ativos)} ativos a cada "
                          f"{C('intervalo_minutos', 15)} minutos. Site: {C('endereco_do_site', '')}")
        st["wa_iniciado"] = True
    wa_enviar()
    st["alertas"] = novos
    st["historico"] = hist
    st["semana"] = "%d-%02d" % agora.isocalendar()[:2]  # mantém o repositório ativo
    with open(os.path.join(ROOT, "state.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=0, sort_keys=True)

    # dados do site
    dados = {
        "atualizado": agora.isoformat(timespec="seconds"),
        "fonte_cripto": {"weex": "WEEX", "binance": "Binance"}.get(fonte_ok, "Yahoo"),
        "intervalo": int(C("intervalo_minutos", 15)),
        "limites": {"hiD": HI_D, "loD": LO_D, "hiL": HI_L, "loL": LO_L},
        "ativos": [{"n": x["nome"], "m": x["mercado"], "s": x.get("sub", ""), "tv": x["tv"], "l": x.get("link", ""), "p": sig(x["preco"]),
                    "v": None if x["var"] is None else round(x["var"], 2), "q": round(x.get("vol") or 0),
                    "r": [r1(x["rsi"].get(t)) for t in TFS], "e": x["estado"],
                    **({"t": {"d": x["tend"]["d"], "p": round(x["tend"]["pct"], 1), "h": x["tend"]["horas"],
                              "vm": round(x["tend"]["vm"], 1), "a": round(x["tend"]["atr"], 1), "b": sig(x["tend"]["base"]), "x": sig(x["tend"]["ext"]),
                              "g": r1((x["tend"].get("gatilho") or {}).get("rsi"))}} if x.get("tend") else {}),
                    **({"bp": x["bases"]} if x.get("bases") else {}),
                    **({"r5": r1(x["rsi5"])} if x.get("rsi5") is not None else {})}
                   for x in ativos],
        "historico": hist[:150],
        "btc": {"d": btc_dir, "p": sig(btc["preco"]), "m": sig(btc_ref), "r": btc_ref_nome} if btc_dir else None,
        "avisos": erros[:60],
    }
    os.makedirs(os.path.join(ROOT, "site", "g"), exist_ok=True)
    for x, item in zip(ativos, dados["ativos"]):
        nome = arquivo(x)
        item["g"] = nome
        with open(os.path.join(ROOT, "site", "g", nome + ".json"), "w", encoding="utf-8") as f:
            json.dump(x.get("graf", {}), f, separators=(",", ":"))
    with open(os.path.join(ROOT, "site", "dados.json"), "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, separators=(",", ":"))

    # resumo na página da execução no GitHub
    em = sorted([x for x in ativos if x["estado"]], key=lambda x: (-RANK[x["estado"]], x["nome"]))
    nome_estado = {"maxc": "**MÁXIMO sobrecompra**", "maxv": "**MÁXIMO sobrevenda**",
                   "c": "Sobrecompra", "v": "Sobrevenda"}
    md = [f"## Radar RSI · {agora:%d/%m/%Y %H:%M} (Brasília)", "",
          f"{len(ativos)} ativos analisados · {len(em)} em alerta · {len(enviados)} avisos novos enviados · "
          f"{sum(1 for x in ativos if x.get('tend'))} com esticada forte no 1h · {tend_enviados} entradas na tendência avisadas · "
          f"BTC {'em alta' if btc_dir == 'a' else 'em baixa' if btc_dir else '?'} no dia · {bases_enviadas} criptos em bases de preço avisadas", "",
          "| Ativo | Mercado | Preço | RSI 1D | 4h | 1h | 15m | Sinal |", "|---|---|--:|--:|--:|--:|--:|---|"]
    for x in em:
        r = x["rsi"]
        md.append(f"| {x['nome']} | {x['mercado']} | {preco_txt(x['preco'])} | "
                  + " | ".join(num(r.get(t), 1) for t in TFS) + f" | {nome_estado[x['estado']]} |")
    if erros:
        md += ["", f"### Avisos ({len(erros)})", ""] + [f"- {e}" for e in erros[:60]]
    painel = "\n".join(md)
    print(painel)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(painel + "\n")


if __name__ == "__main__":
    main()
