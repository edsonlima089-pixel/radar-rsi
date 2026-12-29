"""Teste de confluência de indicadores nas criptos da WEEX (15m, 1h, 4h, diário).

Combinação = um indicador dá o sinal na vela atual (gatilho) e outros "concordam":
  - outro indicador deu sinal no mesmo sentido nas últimas 5 velas, ou
  - um filtro de análise técnica está a favor (tendência EMA 200, ADX > 25, volume > 1,5x, BTC a favor).
Testa pares (gatilho + 1) e trios (gatilho + 2). As melhores são escolhidas SÓ com o 1º período
(65% iniciais das velas) e conferidas no 2º período (35% finais), que elas não "viram".

Rodar:  python confluencia.py 300
"""
import os
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd
import requests

import varredura as V

TFS = V.TFS
JANELA = 5


def baixar(qtd):
    S = requests.Session()
    info = S.get(V.W + "exchangeInfo", timeout=30).json()
    perp = {s["symbol"] for s in info.get("symbols", []) if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT"}
    tick = [t for t in S.get(V.W + "ticker/24hr", timeout=30).json() if t["symbol"] in perp]
    tick.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)
    syms = [t["symbol"] for t in tick[:qtd]]
    if "BTCUSDT" not in syms:
        syms.insert(0, "BTCUSDT")
    dados = {}
    for s in syms:
        for tf in TFS:
            for _ in range(3):
                try:
                    r = S.get(V.W + "klines", params={"symbol": s, "interval": tf, "limit": 1000}, timeout=30)
                    if r.status_code == 429:
                        time.sleep(10)
                        continue
                    c = [[k] + v for k, v in sorted({int(x[0]) // 1000: [float(y) for y in x[1:6]] for x in r.json()}.items())]
                    if len(c) >= 300:
                        dados[(s, tf)] = np.asarray(c[:-1])
                    break
                except Exception as e:  # noqa: BLE001
                    print(s, tf, e)
                    time.sleep(1)
            time.sleep(0.04)
    return dados


def recente(m, n=JANELA):
    return pd.Series(np.nan_to_num(m).astype(float)).rolling(n, min_periods=1).max().to_numpy() > 0


def main(qtd):
    t0 = time.time()
    dados = baixar(qtd)
    print(f"{len(dados)} gráficos em {time.time() - t0:.0f}s")
    btc = {}
    for tf in TFS:
        if ("BTCUSDT", tf) in dados:
            a = dados[("BTCUSDT", tf)]
            btc[tf] = (a[:, 0], a[:, 4] > V.ema(a[:, 4], 200))
    nomes = None
    FILTROS = ["Tendência a favor (EMA 200)", "ADX > 25", "Volume > 1,5x a média", "BTC a favor (EMA 200 do BTC)"]
    acc = {}  # (tf, lado) -> array (K, 2 períodos, 5 medidas)
    combos = None
    for (sym, tf), a in dados.items():
        t, o, h, l, c, v = a.T
        N = len(c)
        at, tr = V.atr_f(h, l, c, 14)
        S, _ = V.sinais(o, h, l, c, v)
        if nomes is None:
            nomes = list(S.keys())
            comp = nomes + FILTROS
            pares = [(i, j) for i in range(len(nomes)) for j in range(len(comp)) if j != i]
            trios = [(i, j, k) for i in range(len(nomes)) for j, k in combinations(range(len(comp)), 2) if i not in (j, k)]
            combos = [(i,) for i in range(len(nomes))] + pares + trios
            print(f"{len(combos)} combinações por gráfico e lado")
        tab = V.tabela_saidas(h, l, c, at)
        e200 = V.ema(c, 200)
        um, dm = h - V.prev(h), V.prev(l) - l
        pdm, ndm = np.where((um > dm) & (um > 0), um, 0.0), np.where((dm > um) & (dm > 0), dm, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pdi, ndi = 100 * V.rma(pdm, 14) / at, 100 * V.rma(ndm, 14) / at
            adx = V.rma(100 * abs(pdi - ndi) / np.where(pdi + ndi > 0, pdi + ndi, np.nan), 14) > 25
            volx = v / V.prev(V.sma(v, 20)) > 1.5
        if tf in btc:
            bt, bup = btc[tf]
            pos = np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)
            b_up = bup[pos] & (bt[pos] <= t)
        else:
            b_up = np.zeros(N, bool)
        corte = int(N * 0.65)
        per = np.zeros((2, N), np.float32)
        per[0, 200:corte] = 1
        per[1, corte:] = 1
        for lado, idx_s in (("a", 0), ("b", 1)):
            sig = np.array([np.nan_to_num(S[n][idx_s]).astype(bool) for n in nomes])
            sig = sig & ~np.concatenate([np.zeros((len(nomes), 1), bool), sig[:, :-1]], axis=1)  # só a 1ª vela
            rec = np.array([recente(S[n][idx_s]) for n in nomes])
            with np.errstate(invalid="ignore"):
                filt = np.array([(c > e200) if lado == "a" else (c < e200), adx, volx, b_up if lado == "a" else ~b_up])
            comp_m = np.concatenate([rec, np.nan_to_num(filt).astype(bool)])
            w1, r1, ok1 = tab[("1:1", lado)]
            w2, r2, ok2 = tab[("1:2", lado)]
            okb = ok1 & ok2
            ok = okb.astype(np.float32)
            z = lambda x: np.where(okb, np.nan_to_num(x.astype(float), nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32)  # noqa: E731
            vec = np.stack([ok, z(w1), z(r1), z(w2), z(r2)])  # (5, N)
            V2 = np.einsum("pn,mn->npm", per, vec).reshape(N, 10)  # medidas por período
            # combos: monta as máscaras em blocos para caber na memória
            res = np.zeros((len(combos), 10), np.float32)
            n1 = len(nomes)
            res[:n1] = sig.astype(np.float32) @ V2
            base = n1
            pm = (sig[:, None, :] & comp_m[None, :, :])  # (n1, ncomp, N)
            np_ = len(pares)
            pi = np.array([p[0] for p in pares])
            pj = np.array([p[1] for p in pares])
            res[base:base + np_] = pm[pi, pj].astype(np.float32) @ V2
            base += np_
            tri = np.array(trios)
            for s0 in range(0, len(tri), 4000):
                b = tri[s0:s0 + 4000]
                m = pm[b[:, 0], b[:, 1]] & comp_m[b[:, 2]]
                res[base + s0: base + s0 + len(b)] = m.astype(np.float32) @ V2
            acc[(tf, lado)] = acc.get((tf, lado), 0) + res
    print(f"cálculo em {time.time() - t0:.0f}s")
    comp = nomes + FILTROS

    def nome_combo(cb):
        g = nomes[cb[0]]
        return g if len(cb) == 1 else g + " + " + " + ".join(comp[x] for x in cb[1:])

    linhas = []
    for (tf, lado), res in acc.items():
        n_i, w1_i, r1_i, w2_i, r2_i, n_f, w1_f, r1_f, w2_f, r2_f = res.T
        for k, cb in enumerate(combos):
            if n_i[k] >= 80 and n_f[k] >= 40:
                linhas.append({"c": nome_combo(cb), "g": nomes[cb[0]], "k": [comp[x] for x in cb[1:]], "tam": len(cb), "tf": tf, "lado": lado, "ni": int(n_i[k]), "nf": int(n_f[k]),
                               "a1i": w1_i[k] / n_i[k] * 100, "a1f": w1_f[k] / n_f[k] * 100,
                               "r1i": r1_i[k] / n_i[k], "r1f": r1_f[k] / n_f[k],
                               "a2i": w2_i[k] / n_i[k] * 100, "a2f": w2_f[k] / n_f[k] * 100,
                               "r2i": r2_i[k] / n_i[k], "r2f": r2_f[k] / n_f[k]})
    L = lambda x: "compra" if x == "a" else "venda"  # noqa: E731
    md = ["## Teste de confluência de indicadores — criptos da WEEX", "",
          f"{qtd} moedas · {len(dados)} gráficos (15m, 1h, 4h, diário) · {len(combos)} combinações por gráfico e lado "
          f"(gatilho sozinho, pares e trios com {len(nomes)} indicadores + {len(FILTROS)} filtros) · "
          f"{len(linhas)} combinações com amostra suficiente (≥80 sinais no 1º período e ≥40 no 2º)", "",
          "Acerto 1:1 = alvo de 1,5 ATR antes do stop de 1,5 ATR (50% = cara ou coroa). R = resultado médio por operação, já com taxa.", ""]
    for tam, titulo in ((1, "indicador sozinho"), (2, "pares"), (3, "trios")):
        g = [x for x in linhas if x["tam"] == tam]
        if not g:
            continue
        top = sorted(g, key=lambda x: -x["a1i"])[:15]
        media_f = np.mean([x["a1f"] for x in top])
        md += [f"### Melhores {titulo} escolhidos pelo 1º período → como foram no 2º", "",
               f"Acerto 1:1 médio dos 15 escolhidos: **{np.mean([x['a1i'] for x in top]):.0f}% no 1º período → {media_f:.0f}% no 2º**", "",
               "| Combinação | Gráfico | Lado | Sinais 1º/2º | Acerto 1:1 1º | **Acerto 1:1 2º** | R 1:1 2º | Acerto 1:2 2º | R 1:2 2º |",
               "|---|---|---|--:|--:|--:|--:|--:|--:|"]
        for x in top:
            md.append(f"| {x['c']} | {x['tf']} | {L(x['lado'])} | {x['ni']}/{x['nf']} | {x['a1i']:.0f}% | **{x['a1f']:.0f}%** | "
                      f"{x['r1f']:+.2f} | {x['a2f']:.0f}% | {x['r2f']:+.2f} |")
        md.append("")
    cons = sorted(linhas, key=lambda x: -min(x["a1i"], x["a1f"]))[:25]
    md += ["### As 25 mais consistentes (pior acerto entre os dois períodos)", "",
           "| Combinação | Gráfico | Lado | Sinais 1º/2º | Acerto 1:1 1º | Acerto 1:1 2º | R 1:1 1º | R 1:1 2º | R 1:2 1º | R 1:2 2º |",
           "|---|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    for x in cons:
        md.append(f"| {x['c']} | {x['tf']} | {L(x['lado'])} | {x['ni']}/{x['nf']} | {x['a1i']:.0f}% | {x['a1f']:.0f}% | "
                  f"{x['r1i']:+.2f} | {x['r1f']:+.2f} | {x['r2i']:+.2f} | {x['r2f']:+.2f} |")
    for lim in (80, 70, 65):
        k = [x for x in linhas if x["a1i"] >= lim and x["a1f"] >= lim]
        md.append(f"\nCombinações com acerto 1:1 ≥ {lim}% nos DOIS períodos: **{len(k)}**"
                  + (": " + "; ".join(f"{x['c']} ({x['tf']}, {L(x['lado'])}, {x['ni']}+{x['nf']} sinais, {x['a1i']:.0f}%/{x['a1f']:.0f}%)" for x in k[:10]) if k else ""))
    lucro = [x for x in linhas if min(x["r1i"], x["r1f"], x["r2i"], x["r2f"]) > 0.15]
    md += ["", f"Combinações que deram resultado positivo (> +0,15R) nos dois períodos, com alvo 1:1 e 1:2: **{len(lucro)}**", ""]
    for x in sorted(lucro, key=lambda x: -min(x["r2i"], x["r2f"]))[:15]:
        md.append(f"- {x['c']} · {x['tf']} · {L(x['lado'])} · {x['ni']}+{x['nf']} sinais · acerto 1:1 {x['a1i']:.0f}%/{x['a1f']:.0f}% · "
                  f"R 1:2 {x['r2i']:+.2f}/{x['r2f']:+.2f}")
    # lista usada pelos alertas ao vivo: acerto 1:1 >= 65% nos dois períodos
    escolha = sorted([x for x in linhas if x["a1i"] >= 65 and x["a1f"] >= 65], key=lambda x: -min(x["a1i"], x["a1f"]))
    import json
    with open("combos.json", "w", encoding="utf-8") as f:
        json.dump({"gerado": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "moedas": qtd,
                   "combos": [{"tf": x["tf"], "lado": x["lado"], "g": x["g"], "k": x["k"], "c": x["c"],
                               "ni": x["ni"], "nf": x["nf"], "a1i": round(float(x["a1i"]), 1), "a1f": round(float(x["a1f"]), 1),
                               "r2f": round(float(x["r2f"]), 2)} for x in escolha]}, f, ensure_ascii=False, indent=1)
    md += ["", f"Lista salva para os alertas ao vivo (combos.json): **{len(escolha)}** combinações com acerto 1:1 ≥ 65% nos dois períodos"]
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
