"""Rompimento de cunha + confluências — 1h e 4h, 12 meses (4 trimestres), criptos da WEEX (histórico da Binance).

Padrões (linhas pelos 2 últimos topos e 2 últimos fundos, convergindo, dentro de 80 velas):
  cunha de alta (subindo) e cunha de baixa (descendo), rompendo para cima (compra) ou para baixo (venda).
Stops: último fundo/topo do padrão (o atual) · 1,5 ATR da entrada · linha rompida − 0,5 ATR.
Alvos: 1R, 1,5R, 2R, 3R e altura da cunha projetada.
Confluências (uma ou duas juntas): BTC a favor no diário · moeda a favor da EMA 50 do diário · EMA 200 do gráfico a favor ·
  RSI 14 com força (>55 / <45) · RSI sem exagero (<70 / >30) · volume > 1,5x · volume acima da média · ADX > 20 ·
  ADX > 25 · vela de força (fecha no terço final) · MACD a favor · rompimento curto (< 0,5 ATR da linha) ·
  cunha longa (>= 30 velas) · stop curto (<= 2,5 ATR).
Controle do acaso: mesmas distâncias, mesmas confluências, entradas em velas sorteadas.
Rodar:  python cunha_conf.py 100
"""
import os
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd

import cruzamento as C
import figuras as F
import historico as H
import pullback as PB

TFS = ("4h", "1h")
F.HZ = 48
F.ALVOS = (1.0, 1.5, 2.0, 3.0)
HZ = 48
MIN_N = 15


def adx(h, l, c, n=14):
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))
    sm = lambda x: pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()  # noqa: E731
    atr_ = sm(tr)
    with np.errstate(invalid="ignore", divide="ignore"):
        pdi, mdi = 100 * sm(pdm) / atr_, 100 * sm(mdm) / atr_
        dx = 100 * abs(pdi - mdi) / (pdi + mdi)
    return sm(np.nan_to_num(dx))


def cunhas(h, l, c, a):
    """Rompimentos de cunha. Devolve (lado, i, ent, stop_fundo, linha, altura, duracao, nome)."""
    N = len(c)
    ph, pl = F.pivos(h, 3, True), F.pivos(l, 3, False)
    nh = np.searchsorted(ph + 3, np.arange(N), side="right")
    nl = np.searchsorted(pl + 3, np.arange(N), side="right")
    ops, feito = [], set()
    for i in range(260, N - HZ - 2):
        if nh[i] < 2 or nl[i] < 2 or not np.isfinite(a[i]):
            continue
        h1, h2 = ph[nh[i] - 2], ph[nh[i] - 1]
        l1, l2 = pl[nl[i] - 2], pl[nl[i] - 1]
        ini = min(h1, l1)
        if i - ini > 80 or h2 == h1 or l2 == l1:
            continue
        at = a[i]
        su = (h[h2] - h[h1]) / (h2 - h1)
        sl = (l[l2] - l[l1]) / (l2 - l1)
        up_i = h[h2] + su * (i - h2)
        lo_i = l[l2] + sl * (i - l2)
        larg_ini = (h[h1] + su * (ini - h1)) - (l[l1] + sl * (ini - l1))
        larg_i = up_i - lo_i
        if not (0 < larg_i < larg_ini) or larg_i < 1.0 * at:
            continue
        plano = 0.5 * at / 20
        if su > plano and sl > plano and sl > su:
            fig = "Cunha de alta (subindo)"
        elif su < -plano and sl < -plano and su < sl:
            fig = "Cunha de baixa (descendo)"
        else:
            continue
        if not (up_i - su > c[i - 1] > lo_i - sl):
            continue
        k = (h1, h2, l1, l2)
        if c[i] > up_i and k + ("a",) not in feito:
            ops.append(("a", i, c[i], l[l2] - 0.1 * at, up_i, larg_ini, i - ini, fig + " · rompe para cima"))
            feito.add(k + ("a",))
        if c[i] < lo_i and k + ("b",) not in feito:
            ops.append(("b", i, c[i], h[h2] + 0.1 * at, lo_i, larg_ini, i - ini, fig + " · rompe para baixo"))
            feito.add(k + ("b",))
    return ops


def main(qtd):
    t0 = time.time()
    ms = H.meses(12)
    H.TFS = TFS
    dados, _ = H.baixar(qtd, ms)
    print(f"{len(dados)} gráficos em {time.time() - t0:.0f}s")
    tri = [ms[0:3], ms[3:6], ms[6:9], ms[9:12]]
    btc, cen = {}, []
    for tf in TFS:
        if ("BTCUSDT", tf) in dados:
            b = dados[("BTCUSDT", tf)]
            e, _ = PB.diario(b[:, 0], b[:, 1], b[:, 4])
            btc[tf] = (b[:, 0], b[:, 4] > e)
    if ("BTCUSDT", "1h") in dados:
        b = dados[("BTCUSDT", "1h")]
        mm = pd.to_datetime(b[:, 0], unit="s").strftime("%Y-%m").to_numpy()
        for q in tri:
            cc = b[np.isin(mm, q), 4]
            cen.append(f"{q[0]} a {q[-1]}: BTC {(cc[-1] / cc[0] - 1) * 100:+.0f}%")
    rng = np.random.default_rng(11)
    acc = {}
    for (sym, tf), arr in dados.items():
        t, o, h, l, c, v = arr.T
        N = len(c)
        if N < 1500:
            continue
        a = C.atr(h, l, c)
        ops = cunhas(h, l, c, a)
        if not ops:
            continue
        r14 = F.rsi(c)
        ad = adx(h, l, c)
        e50d, _ = PB.diario(t, o, c)
        e200 = C.ema(c, 200)
        macd = C.ema(c, 12) - C.ema(c, 26)
        mh = macd - C.ema(macd, 9)
        with np.errstate(invalid="ignore", divide="ignore"):
            vm = np.r_[np.nan, pd.Series(v).rolling(20).mean().to_numpy()[:-1]]
            pos = (c - l) / (h - l)
        mes = pd.to_datetime(t, unit="s").strftime("%Y-%m").to_numpy()
        qi = np.full(N, -1)
        for kq, q in enumerate(tri):
            qi[np.isin(mes, q)] = kq
        if tf in btc:
            bt, bup = btc[tf]
            b_up = bup[np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)]
        else:
            b_up = np.zeros(N, bool)
        df = pd.DataFrame(ops, columns=["lado", "j", "e", "sf", "lin", "alt", "dur", "nome"])
        for (lado, nome), g in df.groupby(["lado", "nome"]):
            s = 1 if lado == "a" else -1
            j = g["j"].to_numpy(int)
            ent = g["e"].to_numpy(float)
            lin = g["lin"].to_numpy(float)
            alt = g["alt"].to_numpy(float)
            dur = g["dur"].to_numpy(float)
            stops = {"último fundo/topo do padrão": g["sf"].to_numpy(float),
                     "1,5 ATR da entrada": ent - s * 1.5 * a[j],
                     "linha rompida − 0,5 ATR": lin - s * 0.5 * a[j]}
            for stn, stp in stops.items():
                tgt = ent + s * alt
                jr = rng.integers(260, N - HZ - 2, len(j))
                d_st = s * (ent - stp) / a[j]
                d_tg = s * (tgt - ent) / a[j]
                er = c[jr]
                extra = {"real": (dur, s * (ent - lin) / a[j]), "acaso": (dur, s * (ent - lin) / a[j])}
                for modo, (jj, ee, ss, tt) in (("real", (j, ent, stp, tgt)),
                                               ("acaso", (jr, er, er - s * d_st * a[jr], er + s * d_tg * a[jr]))):
                    dist = s * (ee - ss)
                    keep = (dist > 0.2 * a[jj]) & (dist < 6 * a[jj])
                    out = F.avaliar(jj, ee, ss, tt, np.zeros(len(jj), bool), s, h, l, c, a)
                    if out is None:
                        continue
                    jv, res, custo, dpct = out
                    du, ext = extra[modo][0][keep], extra[modo][1][keep]
                    datr = (dist / a[jj])[keep]
                    with np.errstate(invalid="ignore"):
                        fl = {
                            "BTC a favor no diário": b_up[jv] if s == 1 else ~b_up[jv],
                            "moeda a favor da EMA 50 do diário": (c[jv] > e50d[jv]) if s == 1 else (c[jv] < e50d[jv]),
                            "EMA 200 do gráfico a favor": (c[jv] > e200[jv]) if s == 1 else (c[jv] < e200[jv]),
                            "RSI com força (>55/<45)": (r14[jv] > 55) if s == 1 else (r14[jv] < 45),
                            "RSI sem exagero (<70/>30)": (r14[jv] < 70) if s == 1 else (r14[jv] > 30),
                            "volume > 1,5x": v[jv] > 1.5 * vm[jv],
                            "volume acima da média": v[jv] > vm[jv],
                            "ADX > 20": ad[jv] > 20,
                            "ADX > 25": ad[jv] > 25,
                            "vela de força": (pos[jv] > 0.67) if s == 1 else (pos[jv] < 0.33),
                            "MACD a favor": (mh[jv] > 0) if s == 1 else (mh[jv] < 0),
                            "rompimento curto (< 0,5 ATR)": ext < 0.5 if modo == "real" else np.ones(len(jv), bool),
                            "cunha longa (>= 30 velas)": du >= 30 if modo == "real" else np.ones(len(jv), bool),
                            "stop curto (<= 2,5 ATR)": datr <= 2.5,
                        }
                    fl = {k: np.nan_to_num(x).astype(bool) for k, x in fl.items()}
                    mascaras = {"sem confluência": np.ones(len(jv), bool)}
                    mascaras.update(fl)
                    for (k1, m1), (k2, m2) in combinations(fl.items(), 2):
                        mascaras[k1 + " + " + k2] = m1 & m2
                    for nf, fm in mascaras.items():
                        for na, (val, gnh, r) in res.items():
                            key = (tf, nome, stn, nf, na, modo)
                            x = acc.setdefault(key, np.zeros((4, 5)))
                            for p in range(4):
                                m = fm & val & (qi[jv] == p)
                                if m.any():
                                    x[p] += [m.sum(), gnh[m].sum(), r[m].sum(), (r[m] - custo["mercado"][m]).sum(),
                                             (dpct[m] * 100).sum()]
        print(f"  {sym} {tf} {len(ops)} cunhas ({time.time() - t0:.0f}s)")

    L_ = []
    for k, x in acc.items():
        n = x[:, 0]
        if n.min() < MIN_N:
            continue
        tf, nome, stn, nf, na, modo = k
        L_.append({"tf": tf, "nome": nome, "stn": stn, "f": nf, "alvo": na, "modo": modo, "n": n.astype(int).tolist(),
                   "ac": (x[:, 1] / n * 100).tolist(), "rm": (x[:, 3] / n).tolist(), "st": float(x[:, 4].sum() / n.sum()),
                   "ntot": int(n.sum()), "rtot": float(x[:, 3].sum() / n.sum()), "actot": float(x[:, 1].sum() / n.sum() * 100)})
    real = [x for x in L_ if x["modo"] == "real"]
    acaso = {(x["tf"], x["nome"], x["stn"], x["f"], x["alvo"]): x for x in L_ if x["modo"] == "acaso"}
    pct = lambda xs: "/".join(f"{v:.0f}" for v in xs) + "%"  # noqa: E731
    rr = lambda xs: " / ".join(f"{v:+.2f}" for v in xs)  # noqa: E731
    bom = [x for x in real if min(x["rm"]) > 0]
    bom_acaso = [x for x in acaso.values() if min(x["rm"]) > 0]

    def linha(x):
        y = acaso.get((x["tf"], x["nome"], x["stn"], x["f"], x["alvo"]))
        return (f"| {x['tf']} | {x['nome']} | {x['stn']} | {x['f']} | {x['alvo']} | {x['st']:.1f}% | {'/'.join(map(str, x['n']))} | "
                f"{pct(x['ac'])} | **{x['actot']:.0f}%** | {rr(x['rm'])} | {x['rtot']:+.2f} | "
                + (f"{y['actot']:.0f}% · {y['rtot']:+.2f} |" if y else "– |"))

    cab = ["| Gráfico | Padrão | Stop | Confluência | Alvo | Stop % | Operações por trimestre | Acerto por trimestre | Acerto total | "
           "R mercado por trimestre | R total | Acaso (acerto · R) |", "|---|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    md = ["## Rompimento de cunha + confluências — 1h e 4h, 12 meses", "",
          f"{len({s for s, t in dados})} criptos da WEEX · **4 trimestres:** " + " · ".join(cen), "",
          f"Combinações com pelo menos {MIN_N} operações em cada trimestre: {len(real)}. "
          f"**Lucro (taxa a mercado) nos 4 trimestres: {len(bom)} de verdade × {len(bom_acaso)} no acaso.**", "",
          "### Base: o que já está no alerta (sem confluência extra)", ""] + cab
    for x in real:
        if x["f"] == "sem confluência" and x["stn"] == "último fundo/topo do padrão":
            md.append(linha(x))
    md += ["", "### As 30 mais lucrativas (pior trimestre, taxa a mercado)", ""] + cab
    for x in sorted(bom, key=lambda x: -min(x["rm"]))[:30]:
        md.append(linha(x))
    md += ["", "### As 30 com maior acerto entre as que lucram nos 4 trimestres", ""] + cab
    for x in sorted(bom, key=lambda x: -min(x["ac"]))[:30]:
        md.append(linha(x))
    md += ["", "### Quanto cada confluência sozinha muda as duas regras do alerta (alvo 2R, stop do padrão)", "",
           "| Regra | Confluência | Operações | Acerto total | R total | Pior trimestre |", "|---|---|--:|--:|--:|--:|"]
    for tf, nome in (("1h", "Cunha de alta (subindo) · rompe para cima"), ("4h", "Cunha de baixa (descendo) · rompe para baixo")):
        xs = [x for x in real if x["tf"] == tf and x["nome"] == nome and x["stn"] == "último fundo/topo do padrão"
              and x["alvo"] == "2R" and " + " not in x["f"]]
        for x in sorted(xs, key=lambda x: -x["rtot"]):
            md.append(f"| {tf} {nome} | {x['f']} | {x['ntot']} | {x['actot']:.0f}% | {x['rtot']:+.2f} | {min(x['rm']):+.2f} |")
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
