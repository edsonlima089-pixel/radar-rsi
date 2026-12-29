"""Estudo probabilístico vela a vela (5m e 15m, 4 meses, arquivo público da Binance, moedas da WEEX).

Para cada vela fechada mede: volume (x média), corpo, pavios, tamanho em ATR, retorno recente,
posição no range de 20 velas, RSI 14 e 2, distância das EMAs 20/200, volatilidade, horário, dia
e o que o BTC está fazendo. Pergunta: qual a chance de o preço andar +ALVO% antes de −STOP%
nas próximas 3 horas (compra) — ou o contrário (venda)?

1) Tabela simples: volume x força da vela -> chance de alta/queda, mês a mês.
2) Modelo de probabilidade (gradient boosting) treinado em 3 meses e testado no mês que ficou de fora
   (4 rodadas: cada mês é testado uma vez, sem o modelo ter visto aquele mês).
   Opera só as velas com maior probabilidade prevista e mede acerto e lucro líquido de taxa.
Configurações: alvo 1% / stop 1%, e alvo 0,5% / stop 1% (alvo pequeno).
Taxa: 0,12% ida e volta (mercado) e 0,04% (ordem limitada/maker).

Rodar:  python probabilidade.py 120
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import varredura as V
import historico as H

H.TFS = ("5m", "15m")
HOR = {"5m": 36, "15m": 12}          # 3 horas
CONFIG = [(1.0, 1.0), (0.5, 1.0)]    # (alvo %, stop %)
TAXAS = {"mercado": 0.12, "maker": 0.04}
TOPS = [0.01, 0.03, 0.10]            # opera as velas no top 1%, 3%, 10% de probabilidade


def rot(x, k=1):
    return V.prev(x, k)


def features(arr, btc):
    t, o, h, l, c, v = arr.T
    a, _ = V.atr_f(h, l, c, 14)
    rg = np.where(h - l > 0, h - l, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo20 = pd.Series(l).rolling(20).min().to_numpy()
        hi20 = pd.Series(h).rolling(20).max().to_numpy()
        F = {
            "ret1": c / rot(c) - 1, "ret3": c / rot(c, 3) - 1, "ret12": c / rot(c, 12) - 1, "ret48": c / rot(c, 48) - 1,
            "corpo": (c - o) / rg, "pavio_sup": (h - np.maximum(o, c)) / rg, "pavio_inf": (np.minimum(o, c) - l) / rg,
            "tam_atr": (h - l) / rot(a), "forca_atr": (c - o) / rot(a),
            "vol20": v / rot(V.sma(v, 20)), "vol3_50": V.sma(v, 3) / rot(V.sma(v, 50)),
            "pos20": (c - lo20) / (hi20 - lo20), "rsi14": V.rsi(c, 14), "rsi2": V.rsi(c, 2),
            "d_ema20": (c - V.ema(c, 20)) / a, "d_ema200": (c - V.ema(c, 200)) / a, "atr_pct": a / c,
            "hora": pd.to_datetime(t, unit="s").hour.to_numpy().astype(float),
            "dia": pd.to_datetime(t, unit="s").dayofweek.to_numpy().astype(float),
        }
    bt, bret1, bret12 = btc
    pos = np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)
    F["btc_ret1"], F["btc_ret12"] = bret1[pos], bret12[pos]
    F["rel12"] = F["ret12"] - F["btc_ret12"]
    return F


def rotulos(arr, hor, alvo, stop):
    """Compra e venda: 1 se bateu o alvo antes do stop; resultado % (alvo, -stop, ou o que andou até o fim)."""
    t, o, h, l, c, v = arr.T
    N = len(c)
    out = {}
    for lado in ("a", "b"):
        alto = c * (1 + (alvo if lado == "a" else stop) / 100)
        baixo = c * (1 - (stop if lado == "a" else alvo) / 100)
        up, dn = V.primeiro_toque(h, l, alto, baixo, hor)
        fim = np.concatenate([c[hor:], np.full(hor, np.nan)])
        mov = (fim / c - 1) * 100 * (1 if lado == "a" else -1)
        if lado == "a":
            ganha, perde = up < dn, dn <= up
        else:
            ganha, perde = dn < up, up <= dn
        nada = (up >= 10 ** 6) & (dn >= 10 ** 6)
        res = np.where(ganha & ~nada, alvo, np.where(perde & ~nada, -stop, mov))
        ok = np.arange(N) < N - hor
        out[lado] = (ganha & ~nada, res, ok)
    return out


def main(qtd):
    t0 = time.time()
    ms = H.meses(4)
    dados, _ = H.baixar(qtd, ms)
    print(f"{len(dados)} gráficos em {time.time() - t0:.0f}s")
    cen = []
    md = ["## Estudo probabilístico vela a vela — 5m e 15m, criptos da WEEX (histórico da Binance)", ""]
    for tf in H.TFS:
        if ("BTCUSDT", tf) not in dados:
            continue
        b = dados[("BTCUSDT", tf)]
        btc = (b[:, 0], b[:, 4] / rot(b[:, 4]) - 1, b[:, 4] / rot(b[:, 4], 12) - 1)
        if tf == "15m":
            mm = pd.to_datetime(b[:, 0], unit="s").strftime("%Y-%m")
            for m in ms:
                cc = b[mm == m, 4]
                cen.append(f"{m}: BTC {(cc[-1] / cc[0] - 1) * 100:+.1f}%")
        hor = HOR[tf]
        blocos = []
        for (sym, tf2), arr in dados.items():
            if tf2 != tf:
                continue
            F = features(arr, btc)
            df = pd.DataFrame({k: np.asarray(x, dtype=np.float32) for k, x in F.items()})
            df["mes"] = pd.to_datetime(arr[:, 0], unit="s").strftime("%Y-%m")
            df["moeda"] = sym
            df["t"] = arr[:, 0]
            for alvo, stop in CONFIG:
                R = rotulos(arr, hor, alvo, stop)
                for lado in "ab":
                    g, r, ok = R[lado]
                    df[f"w_{lado}_{alvo}"] = g.astype(np.int8)
                    df[f"r_{lado}_{alvo}"] = r
                    df[f"ok_{lado}_{alvo}"] = ok
            df = df.iloc[250:]
            blocos.append(df)
        D = pd.concat(blocos, ignore_index=True)
        D["moeda"] = D["moeda"].astype("category")
        D["mes"] = D["mes"].astype("category")
        D = D.replace([np.inf, -np.inf], np.nan)
        feats = [k for k in F.keys()]
        print(f"{tf}: {len(D)} velas · {time.time() - t0:.0f}s")
        md += [f"### Gráfico de {tf} — {len(D):,} velas · janela de {hor} velas (3 horas)".replace(",", "."), ""]

        # 1) tabela volume x força da vela (alvo 1% / stop 1%)
        vb = pd.cut(D["vol20"], [0, 1, 2, 3, 5, np.inf], labels=["vol <1x", "1–2x", "2–3x", "3–5x", ">5x"])
        fb = pd.cut(D["forca_atr"], [-np.inf, -2, -1, 1, 2, np.inf], labels=["queda forte (< −2 ATR)", "queda (−2 a −1)", "normal", "alta (1 a 2)", "alta forte (> 2 ATR)"])
        md += ["**Volume x vela que acabou de fechar → chance de +1% antes de −1% em 3h (compra) / −1% antes de +1% (venda).** "
               "Cada célula: compra / venda, média dos 4 meses; entre parênteses o pior mês. Precisa passar de ~56% para pagar a taxa a mercado.", "",
               "| Vela \\ Volume | " + " | ".join(vb.cat.categories) + " |", "|---|" + "--:|" * len(vb.cat.categories)]
        for fc in fb.cat.categories:
            cel = []
            for vc in vb.cat.categories:
                m = (fb == fc) & (vb == vc) & D["ok_a_1.0"]
                if m.sum() < 400:
                    cel.append("–")
                    continue
                pa = D.loc[m].groupby("mes")["w_a_1.0"].mean() * 100
                pb = D.loc[m].groupby("mes")["w_b_1.0"].mean() * 100
                cel.append(f"{pa.mean():.0f}% ({pa.min():.0f}) / {pb.mean():.0f}% ({pb.min():.0f}) · n={m.sum() // 1000}k" if m.sum() >= 1000
                           else f"{pa.mean():.0f}% ({pa.min():.0f}) / {pb.mean():.0f}% ({pb.min():.0f}) · n={m.sum()}")
            md.append(f"| {fc} | " + " | ".join(cel) + " |")
        md.append("")

        # 2) modelo de probabilidade, cada mês testado com modelo treinado nos outros 3
        for alvo, stop in CONFIG:
            for lado, nl in (("a", "COMPRA"), ("b", "VENDA")):
                w, r, okc = f"w_{lado}_{alvo}", f"r_{lado}_{alvo}", f"ok_{lado}_{alvo}"
                base = D.loc[D[okc]].groupby("mes")[w].mean() * 100
                be = {k: (stop + tx) / (alvo + stop) * 100 for k, tx in TAXAS.items()}
                linhas = []
                for mt in ms:
                    tr = D[(D["mes"] != mt) & D[okc]]
                    te = D[(D["mes"] == mt) & D[okc]]
                    tr = tr.sample(min(len(tr), 700_000), random_state=1)
                    mdl = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=31,
                                                         min_samples_leaf=400, l2_regularization=1.0, random_state=1)
                    mdl.fit(tr[feats], tr[w])
                    p_tr = mdl.predict_proba(tr[feats])[:, 1]
                    p_te = mdl.predict_proba(te[feats])[:, 1]
                    for top in TOPS:
                        lim = np.quantile(p_tr, 1 - top)         # limite definido no treino, não no teste
                        sel = te.assign(p=p_te)[p_te >= lim].sort_values(["moeda", "t"])
                        # uma operação por moeda de cada vez (espera fechar antes de abrir outra)
                        pega, ult = [], {}
                        seg = 300 if tf == "5m" else 900
                        for idx, mo, tt in zip(sel.index, sel["moeda"], sel["t"]):
                            if tt >= ult.get(mo, -1e18):
                                pega.append(idx)
                                ult[mo] = tt + hor * seg
                        s = te.loc[pega]
                        n = len(s)
                        dias = (te["t"].max() - te["t"].min()) / 86400
                        linhas.append((mt, top, n, s[w].mean() * 100 if n else np.nan,
                                       s[r].mean() - TAXAS["mercado"] if n else np.nan, s[r].mean() - TAXAS["maker"] if n else np.nan,
                                       n / max(dias, 1)))
                md += [f"**{nl} · alvo {alvo:g}% / stop {stop:g}% ({tf})** — acerto se entrar em qualquer vela: "
                       + " / ".join(f"{base.get(m, np.nan):.0f}%" for m in ms)
                       + f" · acerto mínimo para não perder: {be['mercado']:.0f}% (mercado) / {be['maker']:.0f}% (maker)", "",
                       "| Mês testado | Opera o top | Operações | Acerto | Resultado médio por operação (mercado) | (maker) | Operações por dia |",
                       "|---|--:|--:|--:|--:|--:|--:|"]
                for mt, top, n, ac, rm, rk, pdia in linhas:
                    md.append(f"| {mt} | {top * 100:g}% | {n} | {ac:.0f}% | {rm:+.3f}% | {rk:+.3f}% | {pdia:.0f} |")
                tot = {}
                for top in TOPS:
                    xs = [x for x in linhas if x[1] == top and x[2] > 0]
                    tot[top] = (sum(x[2] for x in xs), min(x[4] for x in xs), min(x[5] for x in xs))
                md.append("")
                md.append("Pior mês (resultado médio por operação): " + " · ".join(
                    f"top {k * 100:g}%: {v[1]:+.3f}% mercado / {v[2]:+.3f}% maker" for k, v in tot.items()))
                md.append("")
                print(f"  {tf} {nl} {alvo}/{stop} ok ({time.time() - t0:.0f}s)")
    md = md[:2] + ["**Cenários:** " + " · ".join(cen), "",
                   "Resultado médio por operação é o % do preço, já sem a taxa. Com alavancagem 10x, multiplique por 10 para ver o efeito na margem — "
                   "vale para o ganho e para a perda.", ""] + md[2:]
    md += [f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
