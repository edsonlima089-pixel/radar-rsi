"""Teste com histórico longo (arquivo público da Binance) das criptos que também estão na WEEX.

- Lista as criptos perpétuas da WEEX (maior volume) e baixa 4 meses de velas de 5m e 15m dos mesmos
  pares no arquivo público data.binance.vision (futuros USDT-M). O preço é praticamente o mesmo.
- Gatilho no 5m ou no 15m (34 indicadores + 19 padrões gráficos), confirmado por:
  outro indicador nas últimas 5 velas, filtros do próprio gráfico, sessão do dia e
  CONTEXTO DE TEMPOS MAIORES (tendência e RSI do 1h e do 4h, BTC no 1h) — confluência de tempos gráficos.
- Cada mês é um cenário (o BTC subiu, caiu ou andou de lado). Uma combinação só vale se for bem nos 4.
- Controle do acaso: os mesmos sinais em datas sorteadas.
- Saídas: stop 1,5 ATR; alvo 1,5 ATR (1:1) e 3 ATR (1:2); até 48 velas. Taxa a mercado (0,12%) e maker (0,04%).

Rodar:  python historico.py 120
"""
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
import requests

import varredura as V
import padroes as PD

BV = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/{tf}/{s}-{tf}-{m}.zip"
TFS = ("15m", "5m")
SEG = {"5m": 300, "15m": 900}
TAXA_MAKER = 0.0004
MIN_N = 30


def meses(n=4):
    hoje = pd.Timestamp.utcnow()
    ult = (hoje.replace(day=1) - pd.Timedelta(days=1))
    out = []
    for _ in range(n):
        out.append(ult.strftime("%Y-%m"))
        ult = ult.replace(day=1) - pd.Timedelta(days=1)
    return out[::-1]


def baixar_mes(s, tf, m):
    for _ in range(3):
        try:
            r = requests.get(BV.format(s=s, tf=tf, m=m), timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code != 200:
                time.sleep(2)
                continue
            z = zipfile.ZipFile(io.BytesIO(r.content))
            raw = z.read(z.namelist()[0]).decode()
            lin = [x.split(",") for x in raw.strip().splitlines()]
            if lin and not lin[0][0].isdigit():
                lin = lin[1:]
            return np.array([[int(x[0]) // 1000] + [float(v) for v in x[1:6]] for x in lin])
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return None


def baixar(qtd, ms):
    S = requests.Session()
    info = S.get(V.W + "exchangeInfo", timeout=30).json()
    perp = {s["symbol"] for s in info.get("symbols", []) if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT"}
    tick = [t for t in S.get(V.W + "ticker/24hr", timeout=30).json() if t["symbol"] in perp]
    tick.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)
    syms = [t["symbol"] for t in tick[:qtd]]
    if "BTCUSDT" not in syms:
        syms.insert(0, "BTCUSDT")
    tarefas = [(s, tf, m) for s in syms for tf in TFS for m in ms]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda x: baixar_mes(*x), tarefas))
    dados = {}
    for (s, tf, m), a in zip(tarefas, res):
        if a is not None:
            dados.setdefault((s, tf), []).append(a)
    out = {}
    for k, partes in dados.items():
        if len(partes) == len(ms):
            a = np.concatenate(partes)
            a = a[np.argsort(a[:, 0])]
            out[k] = a[np.r_[True, np.diff(a[:, 0]) > 0]]
    return out, syms


def contexto(t, c, h, l, regra):
    """Indicadores do 1h e do 4h, usando só velas maiores JÁ FECHADAS, alinhados às velas menores."""
    idx = pd.to_datetime(t, unit="s")
    s = pd.DataFrame({"c": c, "h": h, "l": l}, index=idx)
    g = s.resample(regra, label="left", closed="left").agg({"c": "last", "h": "max", "l": "min"}).dropna()
    e50 = g["c"].ewm(span=50, adjust=False).mean()
    d = g["c"].diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    fe = pd.DataFrame({"acima": (g["c"] > e50).astype(float), "rsi": rsi})
    fe.index = fe.index + pd.Timedelta(regra)          # só vale depois que a vela maior fecha
    fe = fe.reindex(idx, method="ffill")
    return fe["acima"].to_numpy(), fe["rsi"].to_numpy()


FILTROS = PD.FILTROS + ["Sessão Ásia (21h–05h Brasília)", "Sessão Europa (04h–10h Brasília)", "Sessão EUA (10h–18h Brasília)",
                        "1h a favor (preço x EMA 50 do 1h)", "4h a favor (preço x EMA 50 do 4h)", "1h e 4h a favor",
                        "RSI do 1h em zona (< 40 compra / > 60 venda)", "BTC a favor no 1h (EMA 50 do 1h do BTC)"]


def main(qtd):
    t0 = time.time()
    ms = meses(4)
    dados, syms = baixar(qtd, ms)
    print(f"{len(dados)} gráficos baixados em {time.time() - t0:.0f}s · meses {ms}")
    btc5 = {}
    for tf in TFS:
        if ("BTCUSDT", tf) in dados:
            a = dados[("BTCUSDT", tf)]
            btc5[tf] = (a[:, 0], a[:, 4] > V.ema(a[:, 4], 200), contexto(a[:, 0], a[:, 4], a[:, 2], a[:, 3], "1h")[0])
    # cenários: como o BTC andou em cada mês
    cen = []
    if ("BTCUSDT", "15m") in dados:
        a = dados[("BTCUSDT", "15m")]
        mes_a = pd.to_datetime(a[:, 0], unit="s").strftime("%Y-%m")
        for m in ms:
            cc = a[mes_a == m, 4]
            ch = (cc[-1] / cc[0] - 1) * 100
            cen.append(f"{m}: BTC {ch:+.1f}% ({'alta' if ch > 5 else 'queda' if ch < -5 else 'lateral'})")
    rng = np.random.default_rng(21)
    acc, base = {}, {}
    nomesG = nomesC = combos = None
    for (sym, tf), arr in dados.items():
        t, o, h, l, c, v = arr.T
        N = len(c)
        a, _ = V.atr_f(h, l, c, 14)
        P = PD.padroes(o, h, l, c, v, a)
        S, _ = V.sinais(o, h, l, c, v)
        if nomesG is None:
            nomesI = list(S)
            nomesG = nomesI + list(P)
            nomesC = nomesI + FILTROS
            fidx = list(range(len(nomesI), len(nomesC)))
            combos = [(i,) for i in range(len(nomesG))] + \
                [(i, j) for i in range(len(nomesG)) for j in range(len(nomesC)) if not (i < len(nomesI) and j == i)] + \
                [(i, j, k) for i in range(len(nomesG)) for j, k in combinations(fidx, 2)]
            combos_arr = [np.array([cb for cb in combos if len(cb) == q]) for q in (1, 2, 3)]
            print(f"{len(nomesG)} gatilhos · {len(nomesC)} confirmações · {len(combos)} combinações por gráfico e lado")
        tab = V.tabela_saidas(h, l, c, a)
        e200 = V.ema(c, 200)
        um, dm = h - V.prev(h), V.prev(l) - l
        pdm, ndm = np.where((um > dm) & (um > 0), um, 0.0), np.where((dm > um) & (dm > 0), dm, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pdi, ndi = 100 * V.rma(pdm, 14) / a, 100 * V.rma(ndm, 14) / a
            adxv = V.rma(100 * abs(pdi - ndi) / np.where(pdi + ndi > 0, pdi + ndi, np.nan), 14)
            volx = v / V.prev(V.sma(v, 20)) > 1.5
            r14 = V.rsi(c, 14)
            ajuste = (V.TAXA - TAXA_MAKER) * c / (1.5 * a)
        hora = pd.to_datetime(t, unit="s").hour.to_numpy()
        h1_up, h1_rsi = contexto(t, c, h, l, "1h")
        h4_up, _ = contexto(t, c, h, l, "4h")
        if tf in btc5:
            bt, bup, b1 = btc5[tf]
            pos = np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)
            b_up, b1_up = bup[pos] & (bt[pos] <= t), (b1[pos] > 0.5) & (bt[pos] <= t)
        else:
            b_up = b1_up = np.zeros(N, bool)
        mes = pd.to_datetime(t, unit="s").strftime("%Y-%m").to_numpy()
        per = np.zeros((4, N), np.float32)
        for k, m in enumerate(ms):
            per[k] = (mes == m)
        per[:, :300] = 0
        per[:, N - 48:] = 0
        for lado, idx in (("a", 0), ("b", 1)):
            g = np.array([np.nan_to_num(S[n][idx]).astype(bool) for n in nomesI] + [P[n][idx] for n in P])
            g = g & ~np.concatenate([np.zeros((len(nomesG), 1), bool), g[:, :-1]], axis=1)
            fav = (lambda x: x > 0.5) if lado == "a" else (lambda x: x < 0.5)
            with np.errstate(invalid="ignore"):
                filt = np.array([(c > e200) if lado == "a" else (c < e200), b_up if lado == "a" else ~b_up,
                                 adxv > 25, adxv < 20, volx, (r14 < 40) if lado == "a" else (r14 > 60), (r14 >= 40) & (r14 <= 60),
                                 (hora >= 0) & (hora < 8), (hora >= 7) & (hora < 13), (hora >= 13) & (hora < 21),
                                 fav(h1_up), fav(h4_up), fav(h1_up) & fav(h4_up),
                                 (h1_rsi < 40) if lado == "a" else (h1_rsi > 60), b1_up if lado == "a" else ~b1_up])
            rec = np.array([PD.recente(np.nan_to_num(S[n][idx]).astype(bool)) for n in nomesI])
            cm = np.concatenate([rec, np.nan_to_num(filt).astype(bool)])
            w1, r1, ok1 = tab[("1:1", lado)]
            w2, r2, ok2 = tab[("1:2", lado)]
            okb = ok1 & ok2 & np.isfinite(ajuste)
            z = lambda x: np.where(okb, np.nan_to_num(np.asarray(x, float), nan=0, posinf=0, neginf=0), 0.0).astype(np.float32)  # noqa: E731
            vec = np.stack([okb.astype(np.float32), z(w1), z(r1), z(r2), z(np.asarray(r1) + ajuste), z(np.asarray(r2) + ajuste)])
            V4 = np.einsum("pn,mn->npm", per, vec).reshape(N, 24)
            base[(tf, lado)] = base.get((tf, lado), 0) + V4.sum(0)
            for modo in ("real", "acaso"):
                gx = g if modo == "real" else np.roll(g, int(rng.integers(500, N - 500)), axis=1)
                partes = [gx.astype(np.float32) @ V4]
                c2, c3 = combos_arr[1], combos_arr[2]
                for s0 in range(0, len(c2), 300):
                    b = c2[s0:s0 + 300]
                    partes.append((gx[b[:, 0]] & cm[b[:, 1]]).astype(np.float32) @ V4)
                for s0 in range(0, len(c3), 300):
                    b = c3[s0:s0 + 300]
                    partes.append((gx[b[:, 0]] & cm[b[:, 1]] & cm[b[:, 2]]).astype(np.float32) @ V4)
                res = np.concatenate(partes)
                acc[(tf, lado, modo)] = acc.get((tf, lado, modo), 0) + res
        print(f"  {sym} {tf} ok ({time.time() - t0:.0f}s)")
    print(f"cálculo em {time.time() - t0:.0f}s")

    ordem = [tuple(x) for q in (1, 2, 3) for x in combos_arr[q - 1]]

    def nome(cb):
        return nomesG[cb[0]] + "".join(" + " + nomesC[x] for x in cb[1:])

    def linhas(modo):
        out = []
        for tf in TFS:
            for lado in "ab":
                res = acc.get((tf, lado, modo))
                if res is None:
                    continue
                R = res.reshape(len(ordem), 4, 6)
                for kk, cb in enumerate(ordem):
                    n = R[kk, :, 0]
                    if n.min() < MIN_N:
                        continue
                    out.append({"c": nome(cb), "tf": tf, "lado": lado, "n": n.astype(int).tolist(),
                                "a1": (R[kk, :, 1] / n * 100).tolist(), "r1": (R[kk, :, 2] / n).tolist(),
                                "r2": (R[kk, :, 3] / n).tolist(), "r1m": (R[kk, :, 4] / n).tolist(), "r2m": (R[kk, :, 5] / n).tolist()})
        return out

    L, LA = linhas("real"), linhas("acaso")
    Lado = {"a": "compra", "b": "venda"}
    pct = lambda xs: " / ".join(f"{v:.0f}%" for v in xs)  # noqa: E731
    rr = lambda xs: " / ".join(f"{v:+.2f}" for v in xs)  # noqa: E731
    moedas = len({s for s, t in dados})
    md = ["## Teste com histórico longo (arquivo da Binance) — criptos da WEEX, 5m e 15m", "",
          f"{moedas} moedas da WEEX encontradas no arquivo · meses (cenários): {', '.join(ms)} · {len(nomesG)} gatilhos · "
          f"{len(nomesC)} confirmações (indicadores, filtros, sessão, **1h e 4h**) · {len(combos)} combinações por gráfico e lado", "",
          "**Cenários:** " + " · ".join(cen), "",
          "Acerto 1:1 = alvo 1,5 ATR antes do stop 1,5 ATR (50% = cara ou coroa). Valores na ordem dos 4 meses. "
          "R mercado = taxa 0,12%; R maker = taxa 0,04% (ordem limitada).", ""]
    for tf in TFS:
        for lado in "ab":
            b = base.get((tf, lado))
            if b is not None:
                b = b.reshape(4, 6)
                md.append(f"- Entrar em qualquer vela ({tf}, {Lado[lado]}): acerto {pct(b[:, 1] / b[:, 0] * 100)} · "
                          f"R 1:1 mercado {rr(b[:, 2] / b[:, 0])} · maker {rr(b[:, 4] / b[:, 0])}")
    md += ["", "### Quantas passam nos 4 meses: de verdade × por acaso", "", "| Critério | De verdade | Por acaso |", "|---|--:|--:|"]
    crits = [("Acerto 1:1 ≥ 70%", lambda x: min(x["a1"]) >= 70), ("Acerto 1:1 ≥ 65%", lambda x: min(x["a1"]) >= 65),
             ("Acerto 1:1 ≥ 60%", lambda x: min(x["a1"]) >= 60), ("Acerto 1:1 ≥ 57%", lambda x: min(x["a1"]) >= 57),
             ("R > +0,10 a mercado (1:1 e 1:2)", lambda x: min(x["r1"] + x["r2"]) > 0.10),
             ("R > +0,10 maker (1:1 e 1:2)", lambda x: min(x["r1m"] + x["r2m"]) > 0.10)]
    for nm, f in crits:
        md.append(f"| {nm} | {sum(1 for x in L if f(x))} | {sum(1 for x in LA if f(x))} |")
    md += ["", f"Combinações com ≥{MIN_N} sinais em cada mês: {len(L)} de verdade, {len(LA)} no acaso.", ""]
    md += ["### As 30 mais consistentes no acerto (pior dos 4 meses)", "",
           "| Combinação | Gráfico | Lado | Sinais por mês | Acerto 1:1 | R 1:1 mercado | R 1:1 maker | R 1:2 maker |", "|---|---|---|--:|--:|--:|--:|--:|"]
    for x in sorted(L, key=lambda x: -min(x["a1"]))[:30]:
        md.append(f"| {x['c']} | {x['tf']} | {Lado[x['lado']]} | {'/'.join(map(str, x['n']))} | {pct(x['a1'])} | {rr(x['r1'])} | {rr(x['r1m'])} | {rr(x['r2m'])} |")
    md += ["", "### As 20 com lucro mais consistente (pior R dos 4 meses, taxa a mercado)", "",
           "| Combinação | Gráfico | Lado | Sinais por mês | Acerto 1:1 | R 1:1 mercado | R 1:2 mercado | R 1:2 maker |", "|---|---|---|--:|--:|--:|--:|--:|"]
    for x in sorted(L, key=lambda x: -min(min(x["r1"]), min(x["r2"])))[:20]:
        md.append(f"| {x['c']} | {x['tf']} | {Lado[x['lado']]} | {'/'.join(map(str, x['n']))} | {pct(x['a1'])} | {rr(x['r1'])} | {rr(x['r2'])} | {rr(x['r2m'])} |")
    md += ["", "### Mesmo ranking no controle do acaso", ""]
    for x in sorted(LA, key=lambda x: -min(min(x["r1"]), min(x["r2"])))[:5]:
        md.append(f"- {x['c']} · {x['tf']} · {Lado[x['lado']]} · acerto {pct(x['a1'])} · R 1:1 {rr(x['r1'])} · R 1:2 {rr(x['r2'])}")
    md += ["", "### As duas candidatas do teste anterior (10 dias) no histórico longo", ""]
    alvos = [("MFI 14 saindo de 20/80 + RSI 14 em zona (< 40 compra / > 60 venda) + Sessão Europa (04h–10h Brasília)", "15m", "a"),
             ("Stoch RSI (cruza abaixo de 20 / acima de 80) + BTC a favor (EMA 200 do BTC) + Sessão Ásia (21h–05h Brasília)", "15m", "b")]
    todos = {(x["c"], x["tf"], x["lado"]): x for x in L}
    for c_, tf, lado in alvos:
        x = todos.get((c_, tf, lado))
        md.append(f"- {c_} · {tf} · {Lado[lado]}: " + (f"sinais {'/'.join(map(str, x['n']))} · acerto {pct(x['a1'])} · "
                  f"R 1:1 mercado {rr(x['r1'])} · R 1:2 maker {rr(x['r2m'])}" if x else "amostra pequena em algum mês"))
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
