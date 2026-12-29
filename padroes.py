"""Varredura de PADRÕES GRÁFICOS nas criptos da WEEX (1h, 4h e diário), com mais histórico.

O que testa:
  A) ~20 padrões gráficos (falso rompimento, fundo/topo duplo, OCO, bandeira, triângulo/compressão,
     reteste, martelo, inside bar, NR7, divergência de RSI, vela gigante...), sozinhos, com 1 indicador
     ou filtro a favor, e com 2 filtros a favor.
  B) Horário do dia e dia da semana (padrões de tempo que se repetem).
  C) Padrões entre moedas: comprar as que mais caíram / vender as que mais subiram (e o contrário).

Honestidade:
  - O histórico é dividido em 3 períodos seguidos; uma combinação só conta se for bem nos 3.
  - "Controle do acaso": os mesmos sinais deslocados no tempo ao acaso. Mostra quantas combinações
    passariam nos critérios só por sorte, para comparar com as de verdade.
  - Saídas: stop 1,5 ATR; alvo 1,5 ATR (1:1) e 3 ATR (1:2); até 48 velas; taxa 0,12% ida e volta.

Rodar:  python padroes.py 300
"""
import os
import sys
import time
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import threading

import numpy as np
import pandas as pd
import requests

import varredura as V

W = V.W
TFS = ("1h", "4h", "1d")
PAGINAS = {"1h": 3, "4h": 2, "1d": 1}
SEG = {"1h": 3600, "4h": 14400, "1d": 86400}
MIN_N = 30            # sinais mínimos em CADA período
_lock = threading.Lock()
_next = [0.0]


def get(S, path, params):
    for _ in range(4):
        with _lock:
            now = time.monotonic()
            t = max(now, _next[0])
            _next[0] = t + 1 / 15
        if t > now:
            time.sleep(t - now)
        try:
            r = S.get(W + path, params=params, timeout=30)
        except requests.RequestException:
            time.sleep(2)
            continue
        if r.status_code == 429:
            time.sleep(10)
            continue
        if r.status_code != 200:
            return None
        return r.json()
    return None


def velas(S, sym, tf):
    d = {}
    end = None
    for _ in range(PAGINAS[tf]):
        p = {"symbol": sym, "interval": tf, "limit": 1000}
        if end:
            p["endTime"] = end
        ks = get(S, "klines", p)
        if not ks:
            break
        antes = len(d)
        for k in ks:
            d[int(k[0]) // 1000] = [float(x) for x in k[1:6]]
        if len(d) == antes:
            break  # a WEEX não devolveu velas mais antigas
        end = min(d) * 1000 - 1
    if len(d) < 400:
        return None
    a = np.asarray([[t] + v for t, v in sorted(d.items())])
    return a[a[:, 0] + SEG[tf] <= time.time()]


def baixar(qtd):
    S = requests.Session()
    info = S.get(W + "exchangeInfo", timeout=30).json()
    perp = {s["symbol"] for s in info.get("symbols", []) if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT"}
    tick = [t for t in S.get(W + "ticker/24hr", timeout=30).json() if t["symbol"] in perp]
    tick.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)
    syms = [t["symbol"] for t in tick[:qtd]]
    if "BTCUSDT" not in syms:
        syms.insert(0, "BTCUSDT")
    tarefas = [(s, tf) for s in syms for tf in TFS]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda x: velas(S, *x), tarefas))
    return {k: v for k, v in zip(tarefas, res) if v is not None}


# ---------------------------------------------------------------- padrões gráficos
def pivos(x, k, alto):
    """Pivô confirmado: índice i é topo (ou fundo) entre i-k e i+k; só é conhecido em i+k."""
    s = pd.Series(x)
    w = s.rolling(2 * k + 1, center=True)
    m = (w.max() if alto else w.min()).to_numpy()
    return np.where(x == m)[0]


def padroes(o, h, l, c, v, a):
    N = len(c)
    P = {}
    pv = V.prev
    body = abs(c - o)
    rng = np.where(h - l > 0, h - l, np.nan)
    up_w, dn_w = h - np.maximum(o, c), np.minimum(o, c) - l
    with np.errstate(invalid="ignore", divide="ignore"):
        lo20, hi20 = pv(pd.Series(l).rolling(20).min().to_numpy()), pv(pd.Series(h).rolling(20).max().to_numpy())
        lo50, hi50 = pv(pd.Series(l).rolling(50).min().to_numpy()), pv(pd.Series(h).rolling(50).max().to_numpy())
        e20, e50, e200 = V.ema(c, 20), V.ema(c, 50), V.ema(c, 200)

        P["Falso rompimento (varre o fundo/topo de 20 velas e volta)"] = (
            (l < lo20) & (c > lo20) & (c > o) & (dn_w > body), (h > hi20) & (c < hi20) & (c < o) & (up_w > body))
        P["Martelo / estrela cadente no fundo/topo de 20 velas"] = (
            (dn_w >= 2 * body) & (up_w <= 0.3 * rng) & (l <= lo20 * 1.002),
            (up_w >= 2 * body) & (dn_w <= 0.3 * rng) & (h >= hi20 * 0.998))
        ins = (pv(h) < pv(h, 2)) & (pv(l) > pv(l, 2))
        P["Inside bar rompendo a favor da EMA 50"] = (ins & (c > pv(h)) & (c > e50), ins & (c < pv(l)) & (c < e50))
        r7 = pd.Series(h - l).rolling(7).min().to_numpy()
        nr7 = pv(h - l) <= pv(r7)
        P["NR7 (vela mais estreita de 7) rompendo"] = (nr7 & (c > pv(h)), nr7 & (c < pv(l)))
        at5, at50 = V.rma(h - l, 5), V.rma(h - l, 50)
        comp = pv(at5 / at50) < 0.6
        P["Compressão (triângulo) e rompimento de 20 velas"] = (comp & (c > hi20), comp & (c < lo20))
        P["Rompimento do topo/fundo de 50 velas"] = ((c > hi50) & (pv(c) <= pv(hi50)), (c < lo50) & (pv(c) >= pv(lo50)))
        # bandeira: impulso forte e consolidação curta, rompendo a favor
        imp_up = pd.Series(c).shift(6).rolling(10).max().to_numpy() - pd.Series(c).shift(12).rolling(10).min().to_numpy()
        imp_dn = pd.Series(c).shift(12).rolling(10).max().to_numpy() - pd.Series(c).shift(6).rolling(10).min().to_numpy()
        ch, cl = pv(pd.Series(h).rolling(6).max().to_numpy()), pv(pd.Series(l).rolling(6).min().to_numpy())
        P["Bandeira (impulso + consolidação + rompimento)"] = (
            (imp_up > 4 * a) & (ch - cl < 2.5 * a) & (c > ch), (imp_dn > 4 * a) & (ch - cl < 2.5 * a) & (c < cl))
        # reteste de nível rompido
        lvl_h = pd.Series(h).shift(10).rolling(20).max().to_numpy()
        lvl_l = pd.Series(l).shift(10).rolling(20).min().to_numpy()
        rompeu_c = pd.Series(pv(c) > pv(lvl_h)).rolling(8).max().to_numpy() > 0
        rompeu_v = pd.Series(pv(c) < pv(lvl_l)).rolling(8).max().to_numpy() > 0
        P["Reteste do nível rompido"] = (
            rompeu_c & (l <= lvl_h + 0.2 * a) & (c > lvl_h) & (c > o), rompeu_v & (h >= lvl_l - 0.2 * a) & (c < lvl_l) & (c < o))
        b3 = (c > o) & (pv(c) > pv(o)) & (pv(c, 2) > pv(o, 2)) & (c > pv(c)) & (pv(c) > pv(c, 2)) & (body > 0.5 * rng)
        s3 = (c < o) & (pv(c) < pv(o)) & (pv(c, 2) < pv(o, 2)) & (c < pv(c)) & (pv(c) < pv(c, 2)) & (body > 0.5 * rng)
        P["Três soldados / três corvos (a favor)"] = (b3, s3)
        P["Três soldados / três corvos (contra)"] = (s3, b3)
        mstar = (pv(c, 2) < pv(o, 2)) & (pv(body, 2) > a) & (pv(body) < 0.3 * a) & (c > o) & (c > (pv(o, 2) + pv(c, 2)) / 2)
        estar = (pv(c, 2) > pv(o, 2)) & (pv(body, 2) > a) & (pv(body) < 0.3 * a) & (c < o) & (c < (pv(o, 2) + pv(c, 2)) / 2)
        P["Estrela da manhã / da tarde"] = (mstar, estar)
        P["Vela gigante (corpo > 3 ATR): operar contra"] = ((c < o) & (body > 3 * pv(a)), (c > o) & (body > 3 * pv(a)))
        P["Vela gigante (corpo > 3 ATR): operar a favor"] = ((c > o) & (body > 3 * pv(a)), (c < o) & (body > 3 * pv(a)))
        forte = (e20 > e50) & (e50 > e200)
        fraco = (e20 < e50) & (e50 < e200)
        P["Pullback na EMA 20 em tendência forte"] = (forte & (l <= e20) & (c > e20) & (pv(c) > pv(e20)),
                                                     fraco & (h >= e20) & (c < e20) & (pv(c) < pv(e20)))
        caiu3 = (pv(c) < pv(c, 2)) & (pv(c, 2) < pv(c, 3)) & (pv(c, 3) < pv(c, 4))
        subiu3 = (pv(c) > pv(c, 2)) & (pv(c, 2) > pv(c, 3)) & (pv(c, 3) > pv(c, 4))
        P["3 velas de correção na tendência e retomada"] = ((c > e200) & caiu3 & (c > pv(h)), (c < e200) & subiu3 & (c < pv(l)))
        tp = (h + l + c) / 3
        vw = pd.Series(tp * v).rolling(24).sum().to_numpy() / pd.Series(v).rolling(24).sum().to_numpy()
        sd = pd.Series(tp).rolling(24).std().to_numpy()
        P["Desvio forte da VWAP 24 (volta à média)"] = ((c < vw - 2.5 * sd) & (pv(c) >= pv(vw - 2.5 * sd)),
                                                        (c > vw + 2.5 * sd) & (pv(c) <= pv(vw + 2.5 * sd)))
    # padrões com pivôs (loop): fundo/topo duplo, OCO, divergência de RSI
    k = 3
    pl, ph = pivos(l, k, False), pivos(h, k, True)
    r14 = V.rsi(c, 14)
    dbl_a, dbl_b = np.zeros(N, bool), np.zeros(N, bool)
    oco_a, oco_b = np.zeros(N, bool), np.zeros(N, bool)
    div_a, div_b = np.zeros(N, bool), np.zeros(N, bool)
    for piv, arr, lado in ((pl, dbl_a, "a"), (ph, dbl_b, "b")):
        for j in range(1, len(piv)):
            i1, i2 = piv[j - 1], piv[j]
            if not (8 <= i2 - i1 <= 60) or not np.isfinite(a[i2]):
                continue
            p1, p2 = (l[i1], l[i2]) if lado == "a" else (h[i1], h[i2])
            if abs(p1 - p2) > 0.5 * a[i2]:
                continue
            neck = h[i1:i2].max() if lado == "a" else l[i1:i2].min()
            for t in range(i2 + k, min(N, i2 + 30)):
                if (lado == "a" and c[t] > neck) or (lado == "b" and c[t] < neck):
                    if (lado == "a" and c[t - 1] <= neck) or (lado == "b" and c[t - 1] >= neck):
                        arr[t] = True
                    break
    for piv, arr, lado in ((ph, oco_b, "b"), (pl, oco_a, "a")):
        for j in range(2, len(piv)):
            i1, i2, i3 = piv[j - 2], piv[j - 1], piv[j]
            if i3 - i1 > 80 or not np.isfinite(a[i3]):
                continue
            x1, x2, x3 = (h[i1], h[i2], h[i3]) if lado == "b" else (-l[i1], -l[i2], -l[i3])
            if not (x2 > x1 and x2 > x3 and abs(x1 - x3) < 1.0 * a[i3] and x2 - max(x1, x3) > 0.5 * a[i3]):
                continue
            neck = min(l[i1:i2].min(), l[i2:i3].min()) if lado == "b" else max(h[i1:i2].max(), h[i2:i3].max())
            for t in range(i3 + k, min(N, i3 + 30)):
                if (lado == "b" and c[t] < neck) or (lado == "a" and c[t] > neck):
                    arr[t] = True
                    break
    for piv, arr, lado in ((pl, div_a, "a"), (ph, div_b, "b")):
        for j in range(1, len(piv)):
            i1, i2 = piv[j - 1], piv[j]
            if not (5 <= i2 - i1 <= 50) or i2 + k >= N:
                continue
            if lado == "a" and l[i2] < l[i1] and r14[i2] > r14[i1] + 3 and r14[i2] < 40:
                arr[i2 + k] = True
            if lado == "b" and h[i2] > h[i1] and r14[i2] < r14[i1] - 3 and r14[i2] > 60:
                arr[i2 + k] = True
    P["Fundo duplo / topo duplo rompendo o pescoço"] = (dbl_a, dbl_b)
    P["OCO / OCO invertido rompendo o pescoço"] = (oco_a, oco_b)
    P["Divergência de RSI no fundo/topo"] = (div_a, div_b)
    return {n: (np.nan_to_num(x).astype(bool), np.nan_to_num(y).astype(bool)) for n, (x, y) in P.items()}


FILTROS = ["Tendência a favor (EMA 200)", "BTC a favor (EMA 200 do BTC)", "ADX > 25", "Mercado lateral (ADX < 20)",
           "Volume > 1,5x a média", "RSI 14 em zona (< 40 compra / > 60 venda)", "RSI 14 no meio (40 a 60)"]


def recente(m, n=5):
    return pd.Series(m.astype(float)).rolling(n, min_periods=1).max().to_numpy() > 0


# ---------------------------------------------------------------- execução
def main(qtd):
    t0 = time.time()
    dados = baixar(qtd)
    tam = {tf: [len(a) for (s, t), a in dados.items() if t == tf] for tf in TFS}
    print(f"{len(dados)} gráficos em {time.time() - t0:.0f}s ·", {tf: (min(x), max(x)) for tf, x in tam.items() if x})
    btc = {tf: (dados[("BTCUSDT", tf)][:, 0], dados[("BTCUSDT", tf)][:, 4] > V.ema(dados[("BTCUSDT", tf)][:, 4], 200))
           for tf in TFS if ("BTCUSDT", tf) in dados}
    rng = np.random.default_rng(7)
    acc = {}
    nomesP = nomesC = combos = None
    base = {}
    sazon = {}
    for (sym, tf), arr in dados.items():
        t, o, h, l, c, v = arr.T
        N = len(c)
        a, _ = V.atr_f(h, l, c, 14)
        P = padroes(o, h, l, c, v, a)
        S, _ = V.sinais(o, h, l, c, v)
        if nomesP is None:
            nomesP = list(P)
            nomesI = list(S)
            nomesC = nomesI + FILTROS
            nf = len(FILTROS)
            fidx = list(range(len(nomesI), len(nomesC)))
            combos = [(i,) for i in range(len(nomesP))] + [(i, j) for i in range(len(nomesP)) for j in range(len(nomesC))] \
                + [(i, j, k) for i in range(len(nomesP)) for j, k in combinations(fidx, 2)]
            print(f"{len(nomesP)} padrões · {len(nomesC)} componentes · {len(combos)} combinações por gráfico e lado")
        tab = V.tabela_saidas(h, l, c, a)
        e200 = V.ema(c, 200)
        um, dm = h - V.prev(h), V.prev(l) - l
        pdm, ndm = np.where((um > dm) & (um > 0), um, 0.0), np.where((dm > um) & (dm > 0), dm, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pdi, ndi = 100 * V.rma(pdm, 14) / a, 100 * V.rma(ndm, 14) / a
            adxv = V.rma(100 * abs(pdi - ndi) / np.where(pdi + ndi > 0, pdi + ndi, np.nan), 14)
            volx = v / V.prev(V.sma(v, 20)) > 1.5
            r14 = V.rsi(c, 14)
        if tf in btc:
            bt, bup = btc[tf]
            pos = np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)
            b_up = bup[pos] & (bt[pos] <= t)
        else:
            b_up = np.zeros(N, bool)
        ini = 250
        cortes = [ini + (N - ini - 48) * k // 3 for k in range(4)]
        per = np.zeros((3, N), np.float32)
        for k in range(3):
            per[k, cortes[k]:cortes[k + 1]] = 1
        # sazonalidade (só 1h e diário): retorno da próxima vela
        nxt = np.concatenate([c[1:] / c[:-1] - 1, [np.nan]])
        if tf in ("1h", "1d"):
            chave = pd.to_datetime(t, unit="s").hour if tf == "1h" else pd.to_datetime(t, unit="s").dayofweek
            for k in range(3):
                m = (per[k] > 0) & np.isfinite(nxt)
                for g in np.unique(chave[m]):
                    mm = m & (chave == g)
                    x = sazon.setdefault((tf, int(g), k), [0.0, 0])
                    x[0] += float(nxt[mm].sum())
                    x[1] += int(mm.sum())
        for lado, idx in (("a", 0), ("b", 1)):
            pm = np.array([P[n][idx] for n in nomesP])
            pm = pm & ~np.concatenate([np.zeros((len(nomesP), 1), bool), pm[:, :-1]], axis=1)
            with np.errstate(invalid="ignore"):
                filt = np.array([(c > e200) if lado == "a" else (c < e200), b_up if lado == "a" else ~b_up,
                                 adxv > 25, adxv < 20, volx, (r14 < 40) if lado == "a" else (r14 > 60), (r14 >= 40) & (r14 <= 60)])
            rec = np.array([recente(np.nan_to_num(S[n][idx]).astype(bool)) for n in nomesI])
            cm = np.concatenate([rec, np.nan_to_num(filt).astype(bool)])
            w1, r1, ok1 = tab[("1:1", lado)]
            w2, r2, ok2 = tab[("1:2", lado)]
            okb = ok1 & ok2
            z = lambda x: np.where(okb, np.nan_to_num(np.asarray(x, float), nan=0, posinf=0, neginf=0), 0.0).astype(np.float32)  # noqa: E731
            vec = np.stack([okb.astype(np.float32), z(w1), z(r1), z(w2), z(r2)])
            V3 = np.einsum("pn,mn->npm", per, vec).reshape(N, 15)
            # base: todas as velas (entrar a qualquer momento) para comparar
            base[(tf, lado)] = base.get((tf, lado), 0) + V3.sum(0)
            for modo in ("real", "acaso"):
                pmx = pm if modo == "real" else np.roll(pm, int(rng.integers(60, N - 60)), axis=1)
                res = np.zeros((len(combos), 15), np.float32)
                np_ = len(nomesP)
                res[:np_] = pmx.astype(np.float32) @ V3
                pares = np.array([cb for cb in combos if len(cb) == 2])
                trios = np.array([cb for cb in combos if len(cb) == 3])
                m2 = pmx[pares[:, 0]] & cm[pares[:, 1]]
                res[np_:np_ + len(pares)] = m2.astype(np.float32) @ V3
                m3 = pmx[trios[:, 0]] & cm[trios[:, 1]] & cm[trios[:, 2]]
                res[np_ + len(pares):] = m3.astype(np.float32) @ V3
                acc[(tf, lado, modo)] = acc.get((tf, lado, modo), 0) + res
    print(f"cálculo em {time.time() - t0:.0f}s")

    def nome(cb):
        return nomesP[cb[0]] + "".join(" + " + nomesC[x] for x in cb[1:])

    def linhas(modo):
        out = []
        for tf in TFS:
            for lado in "ab":
                res = acc.get((tf, lado, modo))
                if res is None:
                    continue
                R = res.reshape(len(combos), 3, 5)
                bs = base[(tf, lado)].reshape(3, 5)
                for kk, cb in enumerate(combos):
                    n = R[kk, :, 0]
                    if n.min() < MIN_N:
                        continue
                    a1 = R[kk, :, 1] / n * 100
                    out.append({"c": nome(cb), "tam": len(cb), "tf": tf, "lado": lado, "n": n.astype(int).tolist(),
                                "a1": a1.tolist(), "r1": (R[kk, :, 2] / n).tolist(), "a2": (R[kk, :, 3] / n * 100).tolist(),
                                "r2": (R[kk, :, 4] / n).tolist(), "base": (bs[:, 1] / bs[:, 0] * 100).tolist()})
        return out

    L, LA = linhas("real"), linhas("acaso")
    Lado = {"a": "compra", "b": "venda"}
    md = ["## Varredura de padrões gráficos — criptos da WEEX", "",
          f"{qtd} moedas · {len(dados)} gráficos · {len(nomesP)} padrões × (sozinho, + 1 de {len(nomesC)} indicadores/filtros, + 2 filtros) "
          f"= {len(combos)} combinações por gráfico e lado · histórico dividido em **3 períodos**", "",
          "Acerto 1:1 = alvo de 1,5 ATR antes do stop de 1,5 ATR (50% = cara ou coroa). R = resultado médio por operação, já com taxa. "
          "**Acaso** = os mesmos sinais deslocados no tempo ao acaso (quantas passariam só por sorte).", ""]
    for tf in TFS:
        for lado in "ab":
            bs = base.get((tf, lado))
            if bs is not None:
                b = bs.reshape(3, 5)
                md.append(f"- Entrar em qualquer vela ({tf}, {Lado[lado]}): acerto 1:1 nos 3 períodos = "
                          + " / ".join(f"{b[k, 1] / b[k, 0] * 100:.0f}%" for k in range(3)))
    md.append("")
    md += ["### Padrões sozinhos (todos)", "", "| Padrão | Gráfico | Lado | Sinais (3 períodos) | Acerto 1:1 | R 1:2 |", "|---|---|---|--:|--:|--:|"]
    for x in sorted([x for x in L if x["tam"] == 1], key=lambda x: -min(x["a1"]))[:40]:
        md.append(f"| {x['c']} | {x['tf']} | {Lado[x['lado']]} | {'/'.join(map(str, x['n']))} | "
                  + " / ".join(f"{v:.0f}%" for v in x["a1"]) + " | " + " / ".join(f"{v:+.2f}" for v in x["r2"]) + " |")
    md += ["", "### As 30 combinações mais consistentes (pior acerto 1:1 entre os 3 períodos)", "",
           "| Combinação | Gráfico | Lado | Sinais | Acerto 1:1 (3 períodos) | R 1:1 | R 1:2 |", "|---|---|---|--:|--:|--:|--:|"]
    for x in sorted(L, key=lambda x: -min(x["a1"]))[:30]:
        md.append(f"| {x['c']} | {x['tf']} | {Lado[x['lado']]} | {'/'.join(map(str, x['n']))} | "
                  + " / ".join(f"{v:.0f}%" for v in x["a1"]) + " | " + " / ".join(f"{v:+.2f}" for v in x["r1"])
                  + " | " + " / ".join(f"{v:+.2f}" for v in x["r2"]) + " |")
    md += ["", "### Quantas passam nos critérios: de verdade × por acaso", "",
           "| Critério (nos 3 períodos) | De verdade | Por acaso |", "|---|--:|--:|"]
    crits = [("Acerto 1:1 ≥ 80%", lambda x: min(x["a1"]) >= 80), ("Acerto 1:1 ≥ 70%", lambda x: min(x["a1"]) >= 70),
             ("Acerto 1:1 ≥ 65%", lambda x: min(x["a1"]) >= 65), ("Acerto 1:1 ≥ 60%", lambda x: min(x["a1"]) >= 60),
             ("R 1:2 > +0,30 nos 3", lambda x: min(x["r2"]) > 0.30), ("R 1:2 > +0,15 nos 3", lambda x: min(x["r2"]) > 0.15)]
    for nomec, f in crits:
        md.append(f"| {nomec} | {sum(1 for x in L if f(x))} | {sum(1 for x in LA if f(x))} |")
    md += ["", "Combinações analisadas com amostra suficiente: " + f"{len(L)} de verdade, {len(LA)} no controle do acaso.", ""]
    lucro = sorted([x for x in L if min(x["r2"]) > 0.15 and min(x["r1"]) > 0.05], key=lambda x: -min(x["r2"]))[:20]
    md += ["### As mais lucrativas e consistentes (R > 0 nos 3 períodos, com 1:1 e 1:2)", ""]
    for x in lucro:
        md.append(f"- {x['c']} · {x['tf']} · {Lado[x['lado']]} · sinais {'/'.join(map(str, x['n']))} · acerto 1:1 "
                  + "/".join(f"{v:.0f}%" for v in x["a1"]) + " · R 1:2 " + "/".join(f"{v:+.2f}" for v in x["r2"]))
    if not lucro:
        md.append("- nenhuma")
    # sazonalidade
    md += ["", "### Horário do dia (1h, UTC) e dia da semana — retorno médio da vela seguinte em todas as moedas", ""]
    for tf, nomes in (("1h", [f"{g:02d}h UTC ({(g - 3) % 24:02d}h Brasília)" for g in range(24)]),
                      ("1d", ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"])):
        lin = []
        for g, nm in enumerate(nomes):
            vals = [sazon.get((tf, g, k), [0, 0]) for k in range(3)]
            if min(x[1] for x in vals) == 0:
                continue
            m = [x[0] / x[1] * 100 for x in vals]
            sinal = all(v > 0.06 for v in m) or all(v < -0.06 for v in m)
            lin.append((sinal, nm, m))
        cons = [x for x in lin if x[0]]
        md.append(f"**{tf}** — {len(cons)} de {len(lin)} com o mesmo sinal nos 3 períodos e acima da taxa (0,06% por lado):")
        for s, nm, m in lin:
            if s:
                md.append(f"- {nm}: " + " / ".join(f"{v:+.3f}%" for v in m))
        md.append("")
    # padrões entre moedas (reversão / momento)
    md += ["### Entre moedas: comprar as que mais caíram / vender as que mais subiram", ""]
    for tf, look, hold in (("1h", 24, 6), ("4h", 6, 3), ("1d", 7, 3)):
        closes = {s: pd.Series(a[:, 4], index=a[:, 0].astype(int)) for (s, t), a in dados.items() if t == tf}
        if len(closes) < 50:
            continue
        df = pd.DataFrame(closes).sort_index()
        ret_p = df / df.shift(look) - 1
        ret_f = df.shift(-hold) / df - 1
        idx = df.index[250:-hold]
        tercos = np.array_split(idx, 3)
        lin = []
        for k, ids in enumerate(tercos):
            rp, rf = ret_p.loc[ids], ret_f.loc[ids]
            rk = rp.rank(axis=1, pct=True)
            media = rf.mean(axis=1)
            perd = (rf[rk <= 0.1].mean(axis=1) - media).mean() * 100
            ganh = (rf[rk >= 0.9].mean(axis=1) - media).mean() * 100
            lin.append((perd, ganh))
        md.append(f"- {tf}: as 10% que mais caíram em {look} velas, nas {hold} velas seguintes vs. a média: "
                  + " / ".join(f"{p:+.2f}%" for p, g in lin) + f" · as 10% que mais subiram: " + " / ".join(f"{g:+.2f}%" for p, g in lin))
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")
    with open("padroes_resultado.json", "w", encoding="utf-8") as f:
        json.dump({"real": sorted(L, key=lambda x: -min(x["a1"]))[:300]}, f, ensure_ascii=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
