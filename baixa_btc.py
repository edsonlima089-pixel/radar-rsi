"""Estratégias para quando o BTC está em BAIXA (abaixo da EMA 50 do diário) — 1h e 4h, 18 meses, criptos da WEEX.

Só conta entradas feitas com o BTC abaixo da EMA 50 do diário. Os 18 meses viram 3 semestres; uma estratégia só vale
se der lucro (taxa a mercado) nos 3. Controle do acaso: mesmas distâncias de stop/alvo e mesmas confluências, com
entradas em velas sorteadas TAMBÉM com o BTC em baixa (assim o acaso já leva o vento a favor da queda).
Famílias: furo e retomada · Fibonacci 61,8% · triângulos e cunhas (toque nas linhas e rompimento) ·
          cunhas com alvo na altura e stop na linha rompida.
Confluências (uma ou duas): moeda a favor da EMA 50 do diário · EMA 200 do gráfico a favor · RSI com força ·
          RSI esticado (contra) · volume > 1,5x · ADX > 25 · vela de força · MACD a favor.
Rodar:  python baixa_btc.py 110
"""
import os
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd

import cruzamento as C
import cunha_conf as K
import figuras as F
import historico as H
import pullback as PB

TFS = ("4h", "1h")
F.HZ = 48
F.ALVOS = (1.0, 1.5, 2.0, 3.0)
HZ = 48
MIN_N = 15
MESES = 18


def main(qtd):
    t0 = time.time()
    ms = H.meses(MESES)
    H.TFS = TFS
    dados, _ = H.baixar(qtd, ms)
    print(f"{len(dados)} gráficos em {time.time() - t0:.0f}s")
    sem = [ms[0:6], ms[6:12], ms[12:18]]
    btc, cen = {}, []
    for tf in TFS:
        if ("BTCUSDT", tf) in dados:
            b = dados[("BTCUSDT", tf)]
            e, _ = PB.diario(b[:, 0], b[:, 1], b[:, 4])
            with np.errstate(invalid="ignore"):
                btc[tf] = (b[:, 0], b[:, 4] < e)
    if ("BTCUSDT", "1h") in dados:
        b = dados[("BTCUSDT", "1h")]
        mm = pd.to_datetime(b[:, 0], unit="s").strftime("%Y-%m").to_numpy()
        _, bd = btc["1h"]
        for q in sem:
            m = np.isin(mm, q)
            cc = b[m, 4]
            cen.append(f"{q[0]} a {q[-1]}: BTC {(cc[-1] / cc[0] - 1) * 100:+.0f}%, em baixa {bd[m].mean() * 100:.0f}% do tempo")
    rng = np.random.default_rng(21)
    acc = {}
    for (sym, tf), arr in dados.items():
        t, o, h, l, c, v = arr.T
        N = len(c)
        if N < 1500 or tf not in btc:
            continue
        bt, bd = btc[tf]
        baixa = bd[np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)]
        pool = np.where(baixa[260:N - HZ - 2])[0] + 260
        if len(pool) < 200:
            continue
        a = C.atr(h, l, c)
        r14 = F.rsi(c)
        ad = K.adx(h, l, c)
        e50d, _ = PB.diario(t, o, c)
        e200 = C.ema(c, 200)
        macd = C.ema(c, 12) - C.ema(c, 26)
        mh = macd - C.ema(macd, 9)
        with np.errstate(invalid="ignore", divide="ignore"):
            vm = np.r_[np.nan, pd.Series(v).rolling(20).mean().to_numpy()[:-1]]
            pos = (c - l) / (h - l)
        mes = pd.to_datetime(t, unit="s").strftime("%Y-%m").to_numpy()
        qi = np.full(N, -1)
        for kq, q in enumerate(sem):
            qi[np.isin(mes, q)] = kq
        todas = []   # (lado, j, ent, stop, alvo, nome, stop_nome, mesmo)
        for s, lado in ((1, "a"), (-1, "b")):
            for (j, e, st, tg, nome, stn) in F.furo_retomada(h, l, c, a, s):
                todas.append((lado, j, e, st, np.nan, nome, "mínima/máxima do furo", False))
            for (j, e, st, tg, nome, stn, mesmo) in F.fibonacci(h, l, c, a, s):
                todas.append((lado, j, e, st, tg, nome, stn, mesmo))
        for (lado, j, e, st, tg, nome, stn, rz) in F.figuras(o, h, l, c, a, r14):
            if "Cunha" in nome and "rompimento" in nome:
                continue
            todas.append((lado, j, e, st, np.nan if tg is None else tg, nome, stn, False))
        for (lado, j, e, sf, lin, alt, dur, nome) in K.cunhas(h, l, c, a):
            s = 1 if lado == "a" else -1
            todas.append((lado, j, e, sf, e + s * alt, nome, "último fundo/topo do padrão", False))
            todas.append((lado, j, e, lin - s * 0.5 * a[j], e + s * alt, nome, "linha rompida − 0,5 ATR", False))
        todas = [x for x in todas if baixa[x[1]]]
        if not todas:
            continue
        df = pd.DataFrame(todas, columns=["lado", "j", "e", "st", "tg", "nome", "stn", "mesmo"])
        for (lado, nome, stn), g in df.groupby(["lado", "nome", "stn"]):
            s = 1 if lado == "a" else -1
            j = g["j"].to_numpy(int)
            ent, stp, tgt = g["e"].to_numpy(float), g["st"].to_numpy(float), g["tg"].to_numpy(float)
            mesmo = g["mesmo"].to_numpy(bool)
            jr = pool[rng.integers(0, len(pool), len(j))]
            jp = pool[rng.integers(0, len(pool), len(j))]
            d_st = s * (ent - stp) / a[j]
            d_tg = s * (tgt - ent) / a[j]
            er, ep = c[jr], c[jp]
            z = np.zeros(len(j), bool)
            for modo, (jj, ee, ss, tt, mm_) in (("real", (j, ent, stp, tgt, mesmo)),
                                               ("acaso", (jr, er, er - s * d_st * a[jr], er + s * d_tg * a[jr], z)),
                                               ("placebo", (jp, ep, ep - s * d_st * a[jp], ep + s * d_tg * a[jp], z))):
                out = F.avaliar(jj, ee, ss, tt, mm_, s, h, l, c, a)
                if out is None:
                    continue
                jv, res, custo, dpct = out
                dist = s * (ee - ss)
                keep = (dist > 0.2 * a[jj]) & (dist < 6 * a[jj])
                # ordem no nível entra no meio da vela: as confluências usam só a vela anterior (sem olhar o futuro)
                fi = jv - mm_[keep].astype(int)
                with np.errstate(invalid="ignore"):
                    fl = {
                        "moeda a favor da EMA 50 do diário": (c[fi] > e50d[fi]) if s == 1 else (c[fi] < e50d[fi]),
                        "EMA 200 do gráfico a favor": (c[fi] > e200[fi]) if s == 1 else (c[fi] < e200[fi]),
                        "RSI com força (>55/<45)": (r14[fi] > 55) if s == 1 else (r14[fi] < 45),
                        "RSI esticado contra (<40/>60)": (r14[fi] < 40) if s == 1 else (r14[fi] > 60),
                        "volume > 1,5x": v[fi] > 1.5 * vm[fi],
                        "ADX > 25": ad[fi] > 25,
                        "vela de força": (pos[fi] > 0.67) if s == 1 else (pos[fi] < 0.33),
                        "MACD a favor": (mh[fi] > 0) if s == 1 else (mh[fi] < 0),
                    }
                fl = {k: np.nan_to_num(x).astype(bool) for k, x in fl.items()}
                mascaras = {"sem confluência": np.ones(len(jv), bool)}
                mascaras.update(fl)
                for (k1, m1), (k2, m2) in combinations(fl.items(), 2):
                    mascaras[k1 + " + " + k2] = m1 & m2
                for nf, fm in mascaras.items():
                    for na, (val, gnh, r) in res.items():
                        key = (tf, nome, stn, lado, nf, na, modo)
                        x = acc.setdefault(key, np.zeros((3, 5)))
                        for p in range(3):
                            m = fm & val & (qi[jv] == p)
                            if m.any():
                                x[p] += [m.sum(), gnh[m].sum(), r[m].sum(), (r[m] - custo["mercado"][m]).sum(),
                                         (dpct[m] * 100).sum()]
        print(f"  {sym} {tf} {len(todas)} entradas com BTC em baixa ({time.time() - t0:.0f}s)")

    L_ = []
    for k, x in acc.items():
        n = x[:, 0]
        if n.min() < MIN_N:
            continue
        tf, nome, stn, lado, nf, na, modo = k
        L_.append({"tf": tf, "nome": nome, "stn": stn, "lado": "compra" if lado == "a" else "venda", "f": nf, "alvo": na,
                   "modo": modo, "n": n.astype(int).tolist(), "ac": (x[:, 1] / n * 100).tolist(), "rm": (x[:, 3] / n).tolist(),
                   "st": float(x[:, 4].sum() / n.sum()), "ntot": int(n.sum()), "rtot": float(x[:, 3].sum() / n.sum()),
                   "actot": float(x[:, 1].sum() / n.sum() * 100)})
    real = [x for x in L_ if x["modo"] == "real"]
    placebo = [x for x in L_ if x["modo"] == "placebo"]
    acaso = {(x["tf"], x["nome"], x["stn"], x["lado"], x["f"], x["alvo"]): x for x in L_ if x["modo"] == "acaso"}
    ac_of = lambda x: acaso.get((x["tf"], x["nome"], x["stn"], x["lado"], x["f"], x["alvo"]))  # noqa: E731
    bom = [x for x in real if min(x["rm"]) > 0]
    bom_ac = [x for x in acaso.values() if min(x["rm"]) > 0]
    # vale de verdade: lucra nos 3 semestres E ganha do acaso (acaso existe e fica pelo menos 0,10R e 5 pontos de acerto abaixo)
    def e_firme(x):
        y = ac_of(x)
        return min(x["rm"]) > 0 and y is not None and x["rtot"] - y["rtot"] >= 0.10 and x["actot"] - y["actot"] >= 5
    firme = [x for x in real if e_firme(x)]
    firme_pl = [x for x in placebo if e_firme(x)]
    pct = lambda xs: "/".join(f"{v:.0f}" for v in xs) + "%"  # noqa: E731
    rr = lambda xs: " / ".join(f"{v:+.2f}" for v in xs)  # noqa: E731

    def linha(x):
        y = ac_of(x)
        return (f"| {x['tf']} | {x['nome']} | {x['stn']} | {x['lado']} | {x['f']} | {x['alvo']} | {x['st']:.1f}% | "
                f"{'/'.join(map(str, x['n']))} | {pct(x['ac'])} | **{x['actot']:.0f}%** | {rr(x['rm'])} | {x['rtot']:+.2f} | "
                + (f"{y['actot']:.0f}% · {y['rtot']:+.2f} |" if y else "– |"))

    cab = ["| Gráfico | Padrão / entrada | Stop | Lado | Confluência | Alvo | Stop % | Operações por semestre | Acerto por semestre | "
           "Acerto total | R mercado por semestre | R total | Acaso com BTC em baixa (acerto · R) |",
           "|---|---|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    md = ["## Estratégias com o BTC em baixa (abaixo da EMA 50 do diário) — 1h e 4h, 18 meses", "",
          f"{len({s for s, t in dados})} criptos da WEEX · **3 semestres:** " + " · ".join(cen), "",
          f"Combinações com pelo menos {MIN_N} operações em cada semestre: {len(real)}. Lucro nos 3 semestres: "
          f"**{len(bom)} de verdade × {len(bom_ac)} no acaso**. Lucram e ganham do acaso por boa margem: **{len(firme)}** "
          f"(o sorteio, no lugar das entradas de verdade, conseguiria {len(firme_pl)} só por sorte).", "",
          "### As 30 de maior acerto entre as firmes (lucram nos 3 semestres e ganham do acaso)", ""] + cab
    for x in sorted(firme, key=lambda x: -min(x["ac"]))[:30]:
        md.append(linha(x))
    md += ["", "### As 30 mais lucrativas entre as firmes (pior semestre)", ""] + cab
    for x in sorted(firme, key=lambda x: -min(x["rm"]))[:30]:
        md.append(linha(x))
    md += ["", "### Melhor versão sem confluência de cada padrão (pior semestre)", ""] + cab
    base = [x for x in real if x["f"] == "sem confluência"]
    for nome in sorted({x["nome"] for x in base}):
        x = max([y for y in base if y["nome"] == nome], key=lambda y: min(y["rm"]))
        md.append(linha(x))
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 110)
