"""Teste para operação rápida (scalping) nas criptos da WEEX: gráficos de 5 e 15 minutos.

Testa como GATILHO os 34 indicadores e os 19 padrões gráficos; sozinhos, com 1 confirmação
(outro indicador nas últimas 5 velas ou um filtro) e com 2 filtros. Filtros incluem a sessão do dia.
Saídas: stop 1,5 ATR e alvo 1,5 ATR (1:1) ou 3 ATR (1:2), até 48 velas.
Taxas: as duas contas — ordem a mercado nas duas pontas (0,12% ida e volta)
e ordem limitada/maker nas duas pontas (0,04% ida e volta).
Histórico em 3 períodos seguidos + controle do acaso (mesmos sinais em datas sorteadas).

Rodar:  python rapido.py 300
"""
import os
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd

import varredura as V
import padroes as PD

TFS = ("5m", "15m")
PD.TFS = TFS
PD.PAGINAS = {"5m": 3, "15m": 2}
PD.SEG = {"5m": 300, "15m": 900}
TAXA_MAKER = 0.0004
MIN_N = 40
FILTROS = PD.FILTROS + ["Sessão Ásia (00–08h UTC)", "Sessão Europa (07–13h UTC)", "Sessão EUA (13–21h UTC)"]


def main(qtd):
    t0 = time.time()
    dados = PD.baixar(qtd)
    tam = {tf: [len(a) for (s, t), a in dados.items() if t == tf] for tf in TFS}
    dias = {tf: round(np.median(x) * PD.SEG[tf] / 86400, 1) for tf, x in tam.items() if x}
    print(f"{len(dados)} gráficos em {time.time() - t0:.0f}s · dias de histórico (mediana): {dias}")
    btc = {tf: (dados[("BTCUSDT", tf)][:, 0], dados[("BTCUSDT", tf)][:, 4] > V.ema(dados[("BTCUSDT", tf)][:, 4], 200))
           for tf in TFS if ("BTCUSDT", tf) in dados}
    rng = np.random.default_rng(11)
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
            ajuste = (V.TAXA - TAXA_MAKER) * c / (1.5 * a)   # quanto o R melhora com taxa maker
        hora = pd.to_datetime(t, unit="s").hour.to_numpy()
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
        for lado, idx in (("a", 0), ("b", 1)):
            g = np.array([np.nan_to_num(S[n][idx]).astype(bool) for n in nomesI] + [P[n][idx] for n in P])
            g = g & ~np.concatenate([np.zeros((len(nomesG), 1), bool), g[:, :-1]], axis=1)
            with np.errstate(invalid="ignore"):
                filt = np.array([(c > e200) if lado == "a" else (c < e200), b_up if lado == "a" else ~b_up,
                                 adxv > 25, adxv < 20, volx, (r14 < 40) if lado == "a" else (r14 > 60), (r14 >= 40) & (r14 <= 60),
                                 hora < 8, (hora >= 7) & (hora < 13), (hora >= 13) & (hora < 21)])
            rec = np.array([PD.recente(np.nan_to_num(S[n][idx]).astype(bool)) for n in nomesI])
            cm = np.concatenate([rec, np.nan_to_num(filt).astype(bool)])
            w1, r1, ok1 = tab[("1:1", lado)]
            w2, r2, ok2 = tab[("1:2", lado)]
            okb = ok1 & ok2 & np.isfinite(ajuste)
            z = lambda x: np.where(okb, np.nan_to_num(np.asarray(x, float), nan=0, posinf=0, neginf=0), 0.0).astype(np.float32)  # noqa: E731
            vec = np.stack([okb.astype(np.float32), z(w1), z(r1), z(r2), z(np.asarray(r1) + ajuste), z(np.asarray(r2) + ajuste)])
            V3 = np.einsum("pn,mn->npm", per, vec).reshape(N, 18)
            base[(tf, lado)] = base.get((tf, lado), 0) + V3.sum(0)
            pares = np.array([cb for cb in combos if len(cb) == 2])
            trios = np.array([cb for cb in combos if len(cb) == 3])
            for modo in ("real", "acaso"):
                gx = g if modo == "real" else np.roll(g, int(rng.integers(100, N - 100)), axis=1)
                res = np.zeros((len(combos), 18), np.float32)
                ng = len(nomesG)
                res[:ng] = gx.astype(np.float32) @ V3
                res[ng:ng + len(pares)] = (gx[pares[:, 0]] & cm[pares[:, 1]]).astype(np.float32) @ V3
                for s0 in range(0, len(trios), 600):
                    b = trios[s0:s0 + 600]
                    res[ng + len(pares) + s0: ng + len(pares) + s0 + len(b)] = (gx[b[:, 0]] & cm[b[:, 1]] & cm[b[:, 2]]).astype(np.float32) @ V3
                acc[(tf, lado, modo)] = acc.get((tf, lado, modo), 0) + res
    print(f"cálculo em {time.time() - t0:.0f}s")

    def nome(cb):
        return nomesG[cb[0]] + "".join(" + " + nomesC[x] for x in cb[1:])

    def linhas(modo):
        out = []
        for tf in TFS:
            for lado in "ab":
                res = acc.get((tf, lado, modo))
                if res is None:
                    continue
                R = res.reshape(len(combos), 3, 6)
                for kk, cb in enumerate(combos):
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
    md = ["## Teste de operação rápida (5 e 15 minutos) — criptos da WEEX", "",
          f"{qtd} moedas · {len(dados)} gráficos · histórico (mediana): {', '.join(f'{k}: {d} dias' for k, d in dias.items())} · "
          f"{len(nomesG)} gatilhos (34 indicadores + 19 padrões) · {len(combos)} combinações por gráfico e lado · 3 períodos", "",
          "Acerto 1:1 = alvo 1,5 ATR antes do stop 1,5 ATR. R = resultado médio por operação. "
          "**R mercado** = taxa 0,12% ida e volta (ordem a mercado). **R maker** = taxa 0,04% (ordem limitada nas duas pontas).", ""]
    md += ["### Quanto a taxa pesa", ""]
    for tf in TFS:
        for lado in "ab":
            b = base.get((tf, lado))
            if b is None:
                continue
            b = b.reshape(3, 6)
            md.append(f"- Entrar em qualquer vela ({tf}, {Lado[lado]}): acerto 1:1 {pct(b[:, 1] / b[:, 0] * 100)} · "
                      f"R 1:1 a mercado {rr(b[:, 2] / b[:, 0])} · R 1:1 maker {rr(b[:, 4] / b[:, 0])}")
    md += ["", "### Quantas passam nos critérios: de verdade × por acaso", "",
           "| Critério (nos 3 períodos) | De verdade | Por acaso |", "|---|--:|--:|"]
    crits = [("Acerto 1:1 ≥ 80%", lambda x: min(x["a1"]) >= 80), ("Acerto 1:1 ≥ 70%", lambda x: min(x["a1"]) >= 70),
             ("Acerto 1:1 ≥ 65%", lambda x: min(x["a1"]) >= 65), ("Acerto 1:1 ≥ 60%", lambda x: min(x["a1"]) >= 60),
             ("R > +0,10 a mercado (1:1 e 1:2)", lambda x: min(x["r1"] + x["r2"]) > 0.10),
             ("R > +0,10 maker (1:1 e 1:2)", lambda x: min(x["r1m"] + x["r2m"]) > 0.10)]
    for nm, f in crits:
        md.append(f"| {nm} | {sum(1 for x in L if f(x))} | {sum(1 for x in LA if f(x))} |")
    md += ["", f"Combinações com amostra suficiente (≥{MIN_N} sinais em cada período): {len(L)} de verdade, {len(LA)} no acaso.", ""]
    md += ["### As 25 mais consistentes no acerto (pior dos 3 períodos)", "",
           "| Combinação | Gráfico | Lado | Sinais | Acerto 1:1 | R 1:1 mercado | R 1:1 maker | R 1:2 maker |", "|---|---|---|--:|--:|--:|--:|--:|"]
    for x in sorted(L, key=lambda x: -min(x["a1"]))[:25]:
        md.append(f"| {x['c']} | {x['tf']} | {Lado[x['lado']]} | {'/'.join(map(str, x['n']))} | {pct(x['a1'])} | {rr(x['r1'])} | {rr(x['r1m'])} | {rr(x['r2m'])} |")
    md += ["", "### As 20 com mais lucro consistente (pior R dos 3 períodos, taxa a mercado)", "",
           "| Combinação | Gráfico | Lado | Sinais | Acerto 1:1 | R 1:1 mercado | R 1:2 mercado | R 1:2 maker |", "|---|---|---|--:|--:|--:|--:|--:|"]
    for x in sorted(L, key=lambda x: -min(min(x["r1"]), min(x["r2"])))[:20]:
        md.append(f"| {x['c']} | {x['tf']} | {Lado[x['lado']]} | {'/'.join(map(str, x['n']))} | {pct(x['a1'])} | {rr(x['r1'])} | {rr(x['r2'])} | {rr(x['r2m'])} |")
    md += ["", "### Mesmo ranking no controle do acaso (para comparar)", ""]
    for x in sorted(LA, key=lambda x: -min(min(x["r1"]), min(x["r2"])))[:5]:
        md.append(f"- {x['c']} · {x['tf']} · {Lado[x['lado']]} · acerto {pct(x['a1'])} · R 1:1 {rr(x['r1'])} · R 1:2 {rr(x['r2'])}")
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
