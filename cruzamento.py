"""Cruzamento de médias + estocástico, com stop técnico, em 9 tempos gráficos (3m a 4h).

Entradas (compra; venda é o espelho):
  A) Cruzamento EMA rápida x lenta (9x21, 20x50, 50x200), com 3 opções de estocástico (14,3,3):
     sem filtro · estocástico cruzou para cima abaixo de 20 nas últimas 5 velas · K acima de D e abaixo de 80
  B) Estocástico cruza para cima abaixo de 20 com a EMA rápida acima da lenta (tendência a favor)
Stops:
  1) abaixo da média lenta (a média que foi rompida)
  2) abaixo do último fundo (pivô confirmado)
  3) abaixo da última resistência rompida (último topo que o preço já passou)
  (folga de 0,1 ATR; stop precisa ficar entre 0,2 e 5 ATR da entrada)
Alvos: 1R, 1,5R e 2R (R = distância até o stop); até 60 velas, depois sai no preço.
Taxas em R: 0,12% (mercado) e 0,04% (maker) divididos pela distância do stop.
Dados: 4 meses (cada mês = um cenário) de 60 criptos da WEEX, velas do arquivo público da Binance.
Controle do acaso: mesmas regras de stop e alvo, com entrada em datas sorteadas.

Rodar:  python cruzamento.py 60
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import historico as H

TFS_NATIVOS = ("3m", "5m", "15m", "30m", "1h", "2h", "4h")
ORDEM = ("3m", "5m", "10m", "15m", "30m", "1h", "2h", "3h", "4h")
HZ = 60
ALVOS = (1.0, 1.5, 2.0)
TX = {"mercado": 0.0012, "maker": 0.0004}
PARES = ((9, 21), (20, 50), (50, 200))


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def juntar(a, k, seg):
    """Junta k velas em uma (ex.: 2 de 5m = 10m; 3 de 1h = 3h), alinhado ao relógio UTC."""
    t = a[:, 0]
    g = (t // (seg * k)).astype(np.int64)
    df = pd.DataFrame(a, columns=list("tohlcv"))
    df["g"] = g
    r = df.groupby("g").agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"), n=("t", "size"))
    r = r[r["n"] == k]
    return r[["t", "o", "h", "l", "c", "v"]].to_numpy()


def ultimos_pivos(x, k, alto, quantos=5):
    """Para cada vela i: valores dos últimos `quantos` pivôs confirmados (do mais recente ao mais antigo)."""
    N = len(x)
    w = pd.Series(x).rolling(2 * k + 1, center=True)
    m = (w.max() if alto else w.min()).to_numpy()
    piv = np.where(x == m)[0]
    conf = piv + k
    vals = x[piv]
    pos = np.searchsorted(conf, np.arange(N), side="right")  # quantos pivôs já confirmados
    out = np.full((quantos, N), np.nan)
    for q in range(quantos):
        j = pos - 1 - q
        ok = j >= 0
        out[q, ok] = vals[j[ok]]
    return out


def sinais(o, h, l, c):
    N = len(c)
    st = {}
    hh, ll = pd.Series(h).rolling(14).max().to_numpy(), pd.Series(l).rolling(14).min().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        k = sma(100 * (c - ll) / (hh - ll), 3)
    d = sma(k, 3)
    pk, pd_ = np.r_[np.nan, k[:-1]], np.r_[np.nan, d[:-1]]
    with np.errstate(invalid="ignore"):
        st_up = (k > d) & (pk <= pd_) & (np.minimum(k, pk) < 20)
        st_dn = (k < d) & (pk >= pd_) & (np.maximum(k, pk) > 80)
    rec = lambda m: pd.Series(m.astype(float)).rolling(5, min_periods=1).max().to_numpy() > 0  # noqa: E731
    out = {}
    medias = {}
    for a, b in PARES:
        fa, fb = ema(c, a), ema(c, b)
        medias[(a, b)] = fb
        up = (fa > fb) & (np.r_[False, fa[:-1] <= fb[:-1]])
        dn = (fa < fb) & (np.r_[False, fa[:-1] >= fb[:-1]])
        nome = f"Cruzamento EMA {a}x{b}"
        with np.errstate(invalid="ignore"):
            out[(nome, "sem estocástico", (a, b))] = (up, dn)
            out[(nome, "estocástico cruzou saindo de 20/80 (últimas 5 velas)", (a, b))] = (up & rec(st_up), dn & rec(st_dn))
            out[(nome, "estocástico a favor (K>D abaixo de 80 / K<D acima de 20)", (a, b))] = (up & (k > d) & (k < 80), dn & (k < d) & (k > 20))
            out[(f"Estocástico cruza saindo de 20/80 com EMA {a} acima/abaixo da {b}", "tendência a favor", (a, b))] = (
                st_up & (fa > fb) & (c > fb), st_dn & (fa < fb) & (c < fb))
    return out, medias


def avaliar(idx, lado, c, h, l, a, stop, mes_idx, tx):
    """Resultado em R de cada entrada, para cada alvo. Stop primeiro se os dois na mesma vela."""
    N = len(c)
    s = 1 if lado == "a" else -1
    ok = (idx < N - HZ) & np.isfinite(stop) & np.isfinite(a[idx])
    idx, stop = idx[ok], stop[ok]
    ent = c[idx]
    dist = s * (ent - stop)
    boa = (dist >= 0.2 * a[idx]) & (dist <= 5 * a[idx])
    idx, stop, ent, dist = idx[boa], stop[boa], ent[boa], dist[boa]
    if not len(idx):
        return None
    jan = idx[:, None] + 1 + np.arange(HZ)[None, :]
    HH, LL = h[jan], l[jan]
    fim = c[idx + HZ]
    contra = (LL <= stop[:, None]) if s == 1 else (HH >= stop[:, None])
    i_stop = np.where(contra.any(1), contra.argmax(1), HZ)
    res = {}
    for R in ALVOS:
        alvo = ent + s * R * dist
        fav = (HH >= alvo[:, None]) if s == 1 else (LL <= alvo[:, None])
        i_alvo = np.where(fav.any(1), fav.argmax(1), HZ)
        ganhou = i_alvo < i_stop
        perdeu = i_stop <= i_alvo
        perdeu &= i_stop < HZ
        r = np.where(ganhou, R, np.where(perdeu, -1.0, s * (fim - ent) / dist))
        res[R] = (ganhou, r)
    custo = {k: v * ent / dist for k, v in tx.items()}
    return idx, res, custo, mes_idx[idx], dist / ent


def main(qtd):
    t0 = time.time()
    ms = H.meses(4)
    H.TFS = TFS_NATIVOS
    dados, _ = H.baixar(qtd, ms)
    print(f"{len(dados)} gráficos baixados em {time.time() - t0:.0f}s")
    seg = {"3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400}
    for (s_, tf), a_ in list(dados.items()):
        if tf == "5m":
            dados[(s_, "10m")] = juntar(a_, 2, 300)
        if tf == "1h":
            dados[(s_, "3h")] = juntar(a_, 3, 3600)
    rng = np.random.default_rng(5)
    acc = {}
    for (sym, tf), arr in dados.items():
        t, o, h, l, c, v = arr.T
        N = len(c)
        if N < 500:
            continue
        a = atr(h, l, c)
        mes = pd.to_datetime(t, unit="s").strftime("%Y-%m").to_numpy()
        mes_idx = np.array([ms.index(m) if m in ms else -1 for m in mes])
        S, medias = sinais(o, h, l, c)
        pivL, pivH = ultimos_pivos(l, 3, False), ultimos_pivos(h, 3, True)
        for (gat, filt, par), (ml, mv) in S.items():
            for lado, m in (("a", ml), ("b", mv)):
                m = np.nan_to_num(m).astype(bool)
                m[:250] = False
                idx_real = np.where(m)[0]
                if not len(idx_real):
                    continue
                desloc = int(rng.integers(N // 5, N - N // 5))
                idx_acaso = np.sort((idx_real + desloc) % N)
                idx_acaso = idx_acaso[idx_acaso >= 250]
                s = 1 if lado == "a" else -1
                for modo, idx in (("real", idx_real), ("acaso", idx_acaso)):
                    folga = 0.1 * a[idx] * s
                    lenta = medias[par][idx] - folga
                    fundo = (pivL[0] if s == 1 else pivH[0])[idx] - folga
                    # última resistência rompida (compra) = topo mais recente que ficou abaixo do preço; venda: suporte acima
                    P = pivH if s == 1 else pivL
                    rr = np.full(len(idx), np.nan)
                    for q in range(P.shape[0] - 1, -1, -1):
                        val = P[q][idx]
                        cond = (val < c[idx]) if s == 1 else (val > c[idx])
                        rr = np.where(cond, val, rr)
                    rompida = rr - folga
                    for nome_stop, stp in (("abaixo da média lenta", lenta), ("abaixo do último fundo/topo", fundo),
                                           ("abaixo da última resistência/suporte rompido", rompida)):
                        out = avaliar(idx, lado, c, h, l, a, stp, mes_idx, TX)
                        if out is None:
                            continue
                        ii, res, custo, mi, dpct = out
                        for R, (g, r) in res.items():
                            k = (tf, gat, filt, lado, nome_stop, R, modo)
                            x = acc.setdefault(k, np.zeros((4, 5)))
                            for p in range(4):
                                mm = mi == p
                                if mm.any():
                                    x[p] += [mm.sum(), g[mm].sum(), r[mm].sum(), (r[mm] - custo["mercado"][mm]).sum(),
                                             (r[mm] - custo["maker"][mm]).sum()]
                            acc.setdefault(("dist",) + k, []).append(np.median(dpct) * 100)
        print(f"  {sym} {tf} ({time.time() - t0:.0f}s)")
    print(f"cálculo em {time.time() - t0:.0f}s")

    linhas = []
    for k, x in acc.items():
        if k[0] == "dist":
            continue
        tf, gat, filt, lado, nst, R, modo = k
        n = x[:, 0]
        if n.min() < 30:
            continue
        linhas.append({"tf": tf, "c": f"{gat} · {filt}", "lado": "compra" if lado == "a" else "venda", "stop": nst, "R": R, "modo": modo,
                       "n": n.astype(int).tolist(), "ac": (x[:, 1] / n * 100).tolist(), "r0": (x[:, 2] / n).tolist(),
                       "rm": (x[:, 3] / n).tolist(), "rk": (x[:, 4] / n).tolist(),
                       "dist": float(np.median(acc[("dist",) + k]))})
    real = [x for x in linhas if x["modo"] == "real"]
    acaso = [x for x in linhas if x["modo"] == "acaso"]
    pct = lambda xs: " / ".join(f"{v:.0f}%" for v in xs)  # noqa: E731
    rr_ = lambda xs: " / ".join(f"{v:+.2f}" for v in xs)  # noqa: E731
    cen = []
    if ("BTCUSDT", "1h") in dados:
        b = dados[("BTCUSDT", "1h")]
        mm = pd.to_datetime(b[:, 0], unit="s").strftime("%Y-%m")
        for m in ms:
            cc = b[mm == m, 4]
            cen.append(f"{m}: BTC {(cc[-1] / cc[0] - 1) * 100:+.1f}%")
    md = ["## Cruzamento de médias + estocástico com stop técnico — 9 tempos gráficos", "",
          f"{len({s for s, t in dados})} moedas da WEEX · 4 meses (cenários): " + " · ".join(cen), "",
          "Valores na ordem dos 4 meses. **R** = resultado médio por operação em múltiplos do risco (1R = a distância até o stop). "
          "R bruto = sem taxa; R mercado = com 0,12%; R maker = com 0,04%. **Stop %** = distância mediana do stop em % do preço "
          "(quanto menor, mais a taxa pesa).", "",
          "### Resumo por tempo gráfico (melhor combinação de cada um, pelo pior mês com taxa a mercado)", "",
          "| Gráfico | Combinações testadas | Com lucro nos 4 meses (mercado) | Idem no acaso | Com lucro nos 4 meses (maker) | Idem no acaso | Melhor: pior mês (mercado) |",
          "|---|--:|--:|--:|--:|--:|--:|"]
    for tf in ORDEM:
        R_ = [x for x in real if x["tf"] == tf]
        A_ = [x for x in acaso if x["tf"] == tf]
        if not R_:
            continue
        best = max(R_, key=lambda x: min(x["rm"]))
        md.append(f"| {tf} | {len(R_)} | {sum(1 for x in R_ if min(x['rm']) > 0)} | {sum(1 for x in A_ if min(x['rm']) > 0)} | "
                  f"{sum(1 for x in R_ if min(x['rk']) > 0)} | {sum(1 for x in A_ if min(x['rk']) > 0)} | {min(best['rm']):+.2f}R |")
    md += ["", "### As 30 melhores no geral (pior mês, taxa a mercado)", "",
           "| Gráfico | Entrada | Lado | Stop | Alvo | Stop % | Sinais por mês | Acerto | R bruto | R mercado | R maker |",
           "|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    for x in sorted(real, key=lambda x: -min(x["rm"]))[:30]:
        md.append(f"| {x['tf']} | {x['c']} | {x['lado']} | {x['stop']} | {x['R']:g}R | {x['dist']:.2f}% | {'/'.join(map(str, x['n']))} | "
                  f"{pct(x['ac'])} | {rr_(x['r0'])} | {rr_(x['rm'])} | {rr_(x['rk'])} |")
    md += ["", "### Mesmo ranking com entradas em datas sorteadas (acaso), para comparar", ""]
    for x in sorted(acaso, key=lambda x: -min(x["rm"]))[:8]:
        md.append(f"- {x['tf']} · {x['c']} · {x['lado']} · {x['stop']} · {x['R']:g}R · acerto {pct(x['ac'])} · R mercado {rr_(x['rm'])}")
    md += ["", "### A combinação que você descreveu, em cada gráfico (EMA 9x21 + estocástico saindo de 20/80, alvo 1,5R)", "",
           "| Gráfico | Lado | Stop | Stop % | Sinais por mês | Acerto | R bruto | R mercado | R maker |", "|---|---|---|--:|--:|--:|--:|--:|--:|"]
    for tf in ORDEM:
        for x in real:
            if x["tf"] == tf and x["c"].startswith("Cruzamento EMA 9x21 · estocástico cruzou") and x["R"] == 1.5:
                md.append(f"| {tf} | {x['lado']} | {x['stop']} | {x['dist']:.2f}% | {'/'.join(map(str, x['n']))} | {pct(x['ac'])} | "
                          f"{rr_(x['r0'])} | {rr_(x['rm'])} | {rr_(x['rk'])} |")
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
