#!/usr/bin/env python3
"""Radar RSI — verifica o RSI 14 (1D, 4h, 1h, 15m) e avisa no Telegram.

Roda sozinho no GitHub Actions a cada 15 minutos. As listas de ativos e os
limites ficam em config.json. O token do Telegram e o chat ID ficam nos
"Secrets" do repositório (TELEGRAM_TOKEN e TELEGRAM_CHAT_ID).
"""
import datetime as dt
import json
import os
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

HTTP = requests.Session()
HTTP.headers["User-Agent"] = "radar-rsi/1.0"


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
STABLES = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "EURI", "USD1", "PYUSD",
           "AEUR", "XUSD", "BFUSD", "USDE", "UST", "PAX", "SUSD", "GBP", "TRY", "BRL", "USDS", "RLUSD"}


def bn(path, params):
    last = "sem resposta"
    for base in BINANCE:
        try:
            r = HTTP.get(base + path, params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code} {r.text[:120]}"
        except requests.RequestException as e:
            last = str(e)
    raise RuntimeError(last)


def norm_crypto(s):
    s = "".join(ch for ch in s.upper() if ch.isalnum())
    return s if s.endswith("USDT") else s + "USDT"


def crypto_binance():
    tick = bn("ticker/24hr", {})
    by_sym = {t["symbol"]: t for t in tick}
    ok = [t for t in tick if t["symbol"].endswith("USDT") and t["symbol"][:-4] not in STABLES
          and float(t.get("count", 0)) > 0 and float(t["lastPrice"]) > 0]
    ok.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)
    want = [t["symbol"] for t in ok[: int(C("cripto_top_volume", 50))]]
    errs = []
    for s in C("cripto_extras", []):
        s = norm_crypto(s)
        if s not in by_sym:
            errs.append(f"{s}: par não existe na Binance")
        elif s not in want:
            want.append(s)

    def one(sym):
        r = {tf: rsi([k[4] for k in bn("klines", {"symbol": sym, "interval": tf, "limit": 200})]) for tf in TFS}
        t = by_sym[sym]
        return {"id": "cripto:" + sym, "nome": sym[:-4], "mercado": "Cripto", "tv": "BINANCE:" + sym,
                "preco": float(t["lastPrice"]), "var": float(t["priceChangePercent"]), "rsi": r}

    out = []
    with ThreadPoolExecutor(8) as ex:
        futs = [(s, ex.submit(one, s)) for s in want]
        for s, f in futs:
            try:
                out.append(f.result())
            except Exception as e:  # noqa: BLE001
                errs.append(f"{s}: {e}")
    return out, errs


# ---------------------------------------------------------------- Ações, índices (Yahoo)
TV_IDX = {"^BVSP": "BMFBOVESPA:IBOV", "^GSPC": "SP:SPX", "^IXIC": "NASDAQ:IXIC", "^DJI": "DJ:DJI",
          "^NDX": "NASDAQ:NDX", "^RUT": "TVC:RUT", "^VIX": "TVC:VIX"}


def four_h(series):
    """Junta candles de 1h em blocos de 4h contados a partir da abertura de cada dia."""
    closes = []
    for _, day in series.groupby(series.index.date):
        v = day.tolist()
        closes += [v[min(i + 3, len(v) - 1)] for i in range(0, len(v), 4)]
    return closes


def yahoo(items):
    """items: lista de dicts com nome, mercado, yahoo (ticker no Yahoo) e tv."""
    if not items:
        return [], []
    import pandas as pd
    import yfinance as yf

    tickers = [i["yahoo"] for i in items]

    def dl(period, interval):
        try:
            df = yf.download(tickers, period=period, interval=interval, group_by="ticker",
                             auto_adjust=False, progress=False, threads=True)
        except Exception as e:  # noqa: BLE001
            print(f"Yahoo {interval}: {e}")
            return {}
        res = {}
        for t in tickers:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                s = sub["Close"].dropna()
                res[t] = s if len(s) else None
            except Exception:  # noqa: BLE001
                res[t] = None
        return res

    d, h, m = dl("1y", "1d"), dl("60d", "1h"), dl("10d", "15m")
    out, errs = [], []
    for it in items:
        t = it["yahoo"]
        sd, sh, sm = d.get(t), h.get(t), m.get(t)
        if sd is None or len(sd) < 15:
            errs.append(f"{it['nome']}: sem dados no Yahoo")
            continue
        r = {
            "1d": rsi(sd.tolist()),
            "4h": rsi(four_h(sh)) if sh is not None else None,
            "1h": rsi(sh.tolist()) if sh is not None else None,
            "15m": rsi(sm.tolist()) if sm is not None else None,
        }
        preco = float(sd.iloc[-1])
        var = (preco / float(sd.iloc[-2]) - 1) * 100 if len(sd) > 1 else None
        out.append({"id": f"{it['mercado']}:{it['nome']}", "nome": it["nome"], "mercado": it["mercado"],
                    "tv": it["tv"], "preco": preco, "var": var, "rsi": r})
    return out, errs


def stock_items():
    items = []
    for s in C("b3", []):
        s = s.strip().upper()
        items.append({"nome": s, "mercado": "B3", "yahoo": s if s.startswith("^") else s + ".SA",
                      "tv": TV_IDX.get(s, "BMFBOVESPA:" + s)})
    for s in C("eua", []):
        s = s.strip().upper()
        items.append({"nome": s, "mercado": "EUA", "yahoo": s, "tv": TV_IDX.get(s, s)})
    return items


# ---------------------------------------------------------------- Telegram
def send(text):
    if not (TG_TOKEN and TG_CHAT):
        print("[Telegram não configurado]\n" + text)
        return False
    try:
        r = HTTP.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                      data={"chat_id": TG_CHAT, "text": text[:4000], "disable_web_page_preview": "true"},
                      timeout=20)
        if r.status_code != 200:
            print("Telegram recusou:", r.status_code, r.text[:200])
            return False
        return True
    except requests.RequestException as e:
        print("Telegram falhou:", e)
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


def card(a, with_title=True):
    top = (TITULO[a["estado"]] + "\n") if with_title else ""
    link = "https://www.tradingview.com/chart/?symbol=" + a["tv"].replace(":", "%3A")
    return (f"{top}{a['nome']} ({a['mercado']}) · {preco_txt(a['preco'])}\n"
            f"RSI {rsi_line(a['rsi'])}\n{link}")


# ---------------------------------------------------------------- execução
def main():
    st = load("state.json", {})
    prev = st.get("alertas", {})
    ativos, erros = [], []

    try:
        a, e = crypto_binance()
        ativos += a
        erros += e
        st.pop("binance_bloqueada", None)
    except Exception as e:  # noqa: BLE001
        erros.append(f"Binance: {e}")
        if not st.get("binance_bloqueada"):
            send(f"Radar RSI: a Binance recusou o servidor ({str(e)[:100]}). "
                 "Passei a usar a lista de criptos reserva do Yahoo (config.json).")
            st["binance_bloqueada"] = True
        reserva = [{"nome": s.replace("-USD", ""), "mercado": "Cripto", "yahoo": s,
                    "tv": "BINANCE:" + s.replace("-USD", "USDT")} for s in C("cripto_reserva_yahoo", [])]
        a, e = yahoo(reserva)
        ativos += a
        erros += e

    a, e = yahoo(stock_items())
    ativos += a
    erros += e

    # estados e novos alertas
    novos = {k: v for k, v in prev.items() if k not in {x["id"] for x in ativos}}  # sem dados agora: mantém
    disparar = []
    for x in ativos:
        s = state_of(x["rsi"])
        x["estado"] = s
        p = prev.get(x["id"], "")
        if s and s != p and p != "max" + s:  # não avisa de novo quando cai de máximo para normal
            disparar.append(x)
        elif s:
            novos[x["id"]] = s if p != "max" + s else p
    for x in ativos:  # volta ao normal: limpa
        if not x["estado"]:
            novos.pop(x["id"], None)

    if not st.get("iniciado"):
        if send(f"Radar RSI ligado. Monitorando {len(ativos)} ativos a cada 15 minutos.\n"
                f"Alerta: RSI 14 diário acima de {num(HI_D, 0)} ou abaixo de {num(LO_D, 0)}.\n"
                f"Alerta máximo: além disso, 4h, 1h e 15m acima de {num(HI_L, 0)} ou abaixo de {num(LO_L, 0)}."):
            st["iniciado"] = True

    disparar.sort(key=lambda x: -RANK[x["estado"]])
    maximos = [x for x in disparar if x["estado"].startswith("max")]
    normais = [x for x in disparar if not x["estado"].startswith("max")]
    for x in maximos:
        if send(card(x)):
            novos[x["id"]] = x["estado"]
    if normais:
        blocos = [card(x) for x in normais]
        for i in range(0, len(blocos), 8):
            if send("\n\n".join(blocos[i:i + 8])):
                for x in normais[i:i + 8]:
                    novos[x["id"]] = x["estado"]

    # resumo diário
    agora = dt.datetime.now(BRT)
    hora = C("resumo_diario_hora", 9)
    hoje = agora.date().isoformat()
    if hora is not None and agora.hour >= int(hora) and st.get("resumo") != hoje and ativos:
        em = sorted([x for x in ativos if x["estado"]], key=lambda x: (-RANK[x["estado"]], x["nome"]))
        txt = f"Resumo do Radar RSI · {agora:%d/%m %H:%M}\n{len(ativos)} ativos monitorados.\n\n"
        txt += "\n\n".join(card(x) for x in em) if em else "Nenhum ativo nas zonas de alerta agora."
        if send(txt):
            st["resumo"] = hoje

    st["alertas"] = novos
    st["semana"] = "%d-%02d" % agora.isocalendar()[:2]  # mantém o repositório ativo
    with open(os.path.join(ROOT, "state.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1, sort_keys=True)

    # painel visível na página da execução no GitHub
    ordem = sorted(ativos, key=lambda x: (-RANK.get(x["estado"], 0), -abs((x["rsi"]["1d"] or 50) - 50)))
    nome_estado = {"maxc": "**MÁXIMO sobrecompra**", "maxv": "**MÁXIMO sobrevenda**",
                   "c": "Sobrecompra", "v": "Sobrevenda", "": ""}
    md = [f"## Radar RSI · {agora:%d/%m/%Y %H:%M} (Brasília)", "",
          "| Ativo | Mercado | Preço | RSI 1D | 4h | 1h | 15m | Sinal |", "|---|---|--:|--:|--:|--:|--:|---|"]
    for x in ordem:
        r = x["rsi"]
        md.append(f"| {x['nome']} | {x['mercado']} | {preco_txt(x['preco'])} | "
                  + " | ".join(num(r.get(t), 1) for t in TFS) + f" | {nome_estado[x['estado']]} |")
    if erros:
        md += ["", "### Avisos", ""] + [f"- {e}" for e in erros[:40]]
    painel = "\n".join(md)
    print(painel)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(painel + "\n")


if __name__ == "__main__":
    main()
