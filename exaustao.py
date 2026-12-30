"""Exaustão (clímax com pavio grande) e bandeira com Fibonacci 23,6% / 38,2% — 15m, 1h, 4h e 1d, criptos da WEEX.

A) EXAUSTÃO (contra a tendência curta). Venda (a compra é o espelho):
   - antes: o preço subiu pelo menos 2,5 ATR nas 12 velas anteriores;
   - vela do clímax: faz a máxima das últimas 12 velas e deixa pavio de cima grande
     (pavio >= metade da vela e >= 0,8 ATR);
   - confluências próprias: volume de clímax, maior volume em 20 velas, pavio enorme, pump forte (5+ ATR) e pump de 15%+;
   - vela seguinte: NÃO passa a máxima do pavio. Entradas testadas no fechamento dela:
       · "não passou o pavio" (qualquer cor) · "fechou vermelha" · "fechou abaixo do corpo do clímax";
   - stop 0,1 ATR acima do pavio; alvos 1R, 1,5R, 2R, 3R e alvo técnico = 38,2% de correção da subida.
B) BANDEIRA (a favor da tendência). Alta (a de baixa é o espelho):
   - mastro: subida de 4+ ATR em até 20 velas (de um fundo a um topo, pivôs);
   - bandeira: correção depois do topo, sem passar o topo, em até 25 velas;
   - entradas: toque no 23,6% e vela fecha acima · toque no 38,2% e vela fecha acima ·
     rompimento da bandeira (fecha acima da máxima da correção, tendo corrigido entre 23,6% e 38,2%);
   - stops: abaixo do 38,2% / 50% / 61,8% conforme a entrada, ou abaixo do fundo da bandeira;
   - alvo técnico: topo do mastro (entradas no Fibonacci) ou altura do mastro projetada (rompimento).
Cada gráfico é dividido em 3 períodos iguais; vale o que lucra (taxa a mercado 0,12%) nos 3.
Controle: "acaso" (mesmas distâncias e confluências em velas sorteadas) e "placebo" (outro sorteio,
para medir quantas combinações passariam só por sorte).
Rodar:  python exaustao.py 100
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

F.HZ = 48
F.ALVOS = (1.0, 1.5, 2.0, 3.0)
HZ = 48
MIN_N = 15
GRUPOS = ((("15m",), 12), (("1h", "4h"), 18), (("1d",), 48))
MIN_BARRAS = {"15m": 1500, "1h": 1500, "4h": 1500, "1d": 500}


def exaustao(o, h, l, c, v, a, vm, s):
    """s=-1: venda depois de subida (pavio de cima); s=1: compra depois de queda (pavio de baixo)."""
    N = len(c)
    k = 12
    out = []
    ext = h if s == -1 else l
    for i in range(max(260, k + 2), N - HZ - 3):
        at = a[i]
        if not np.isfinite(at) or h[i] <= l[i]:
            continue
        mov = -s * (c[i - 1] - c[i - 1 - k])            # subida (s=-1) ou queda (s=1) antes do clímax
        if mov < 2.5 * at:
            continue
        janela = ext[i - k:i + 1]
        if (s == -1 and h[i] < janela.max()) or (s == 1 and l[i] > janela.min()):
            continue
        pav = (h[i] - max(o[i], c[i])) if s == -1 else (min(o[i], c[i]) - l[i])
        if pav < 0.5 * (h[i] - l[i]) or pav < 0.8 * at:
            continue
        j = i + 1
        if (s == -1 and h[j] >= h[i]) or (s == 1 and l[j] <= l[i]):
            continue
        stop = ext[i] - s * 0.1 * at
        ini = (l if s == -1 else h)[i - k:i + 1]
        inicio = ini.min() if s == -1 else ini.max()
        tgt = ext[i] + s * 0.382 * abs(ext[i] - inicio)
        base = c[i - 1 - k]
        pump = -s * (ext[i] - base) / base if base > 0 else 0          # quanto andou até a ponta do pavio, em %
        extra = {"volume de clímax (> 2x)": v[i] > 2 * vm[i], "pavio enorme (>= 1,5 ATR)": pav >= 1.5 * at,
                 "maior volume das últimas 20 velas": v[i] >= np.nanmax(v[max(0, i - 19):i + 1]),
                 "pump forte (>= 5 ATR)": mov >= 5 * at, "pump de 15%+": pump >= 0.15}
        out.append((j, c[j], stop, tgt, "Exaustão · não passou o pavio", extra))
        if s * (c[j] - o[j]) > 0:
            out.append((j, c[j], stop, tgt, "Exaustão · vela seguinte fechou " + ("vermelha" if s == -1 else "verde"), extra))
        corpo = min(o[i], c[i]) if s == -1 else max(o[i], c[i])
        if s * (c[j] - corpo) > 0:
            out.append((j, c[j], stop, tgt, "Exaustão · fechou além do corpo do clímax", extra))
    return out


def bandeira(h, l, c, v, a, vm, s):
    """s=1: bandeira de alta; s=-1: bandeira de baixa."""
    N = len(c)
    pa = F.pivos(l, 3, False) if s == 1 else F.pivos(h, 3, True)    # início do mastro
    pb = F.pivos(h, 3, True) if s == 1 else F.pivos(l, 3, False)    # topo (fundo) do mastro
    A = l if s == 1 else h
    B = h if s == 1 else l
    out = []
    for tb in pb:
        if tb < 260 or tb + 4 >= N - HZ - 2:
            continue
        ant = pa[pa < tb]
        if not len(ant):
            continue
        ta = ant[-1]
        at = a[tb]
        pole = s * (B[tb] - A[ta])
        if not np.isfinite(at) or pole < 4 * at or tb - ta > 20:
            continue
        lv = {r: B[tb] - s * r * pole for r in (0.236, 0.382, 0.5, 0.618)}
        vol_mastro = np.nanmean(v[ta:tb + 1]) > 1.5 * vm[ta] if np.isfinite(vm[ta]) else False
        feito = set()
        fundo = B[tb]                     # extremo da correção (mínima na alta)
        teto = None                       # máxima da correção (para o rompimento)
        for j in range(tb + 1, min(N - HZ - 1, tb + 26)):
            if s * (B[j] - B[tb]) > 0:    # passou o topo do mastro: acabou a bandeira
                break
            pior = l[j] if s == 1 else h[j]
            if j >= tb + 3:               # pivô do topo só é conhecido 3 velas depois
                ret_antes = s * (B[tb] - fundo) / pole
                vol_band = np.nanmean(v[tb + 1:j + 1]) < np.nanmean(v[ta:tb + 1])
                extra = {"volume forte no mastro": vol_mastro, "volume caindo na bandeira": vol_band}
                # toque no 23,6% (sem ter passado do 38,2%) e fecha a favor
                if "236" not in feito and ret_antes < 0.382 and s * (pior - lv[0.236]) <= 0 \
                        and s * (pior - lv[0.382]) > 0 and s * (c[j] - lv[0.236]) > 0:
                    for nst, st in (("abaixo do 38,2%", lv[0.382]), ("abaixo do 50%", lv[0.5])):
                        out.append((j, c[j], st - s * 0.1 * a[j], B[tb], "Bandeira · toque no 23,6% e fecha a favor", nst, extra))
                    feito.add("236")
                # toque no 38,2% (sem ter passado do 50%) e fecha a favor
                if "382" not in feito and ret_antes < 0.5 and s * (pior - lv[0.382]) <= 0 \
                        and s * (pior - lv[0.5]) > 0 and s * (c[j] - lv[0.382]) > 0:
                    for nst, st in (("abaixo do 50%", lv[0.5]), ("abaixo do 61,8%", lv[0.618])):
                        out.append((j, c[j], st - s * 0.1 * a[j], B[tb], "Bandeira · toque no 38,2% e fecha a favor", nst, extra))
                    feito.add("382")
                # rompimento da bandeira: corrigiu entre 23,6% e 38,2% e fecha além da máxima da correção
                if "romp" not in feito and teto is not None and j >= tb + 4 and 0.236 <= ret_antes <= 0.382 \
                        and s * (pior - lv[0.382]) > 0 and s * (c[j] - teto) > 0:
                    out.append((j, c[j], fundo - s * 0.1 * a[j], c[j] + s * pole, "Bandeira · rompimento da bandeira",
                                "abaixo do fundo da bandeira", extra))
                    feito.add("romp")
            fundo = min(fundo, l[j]) if s == 1 else max(fundo, h[j])
            if s * (fundo - lv[0.5]) < 0:  # corrigiu mais da metade: não é bandeira
                break
            if j > tb:
                teto = (max(teto, h[j]) if s == 1 else min(teto, l[j])) if teto is not None else B[j]
    return out


def main(qtd):
    t0 = time.time()
    dados = {}
    for tfs, nm in GRUPOS:
        H.TFS = tfs
        d, _ = H.baixar(qtd, H.meses(nm))
        dados.update(d)
    print(f"{len(dados)} gráficos em {time.time() - t0:.0f}s")
    btc = {}
    for tf in ("15m", "1h", "4h", "1d"):
        if ("BTCUSDT", tf) in dados:
            b = dados[("BTCUSDT", tf)]
            e, _ = PB.diario(b[:, 0], b[:, 1], b[:, 4])
            with np.errstate(invalid="ignore"):
                btc[tf] = (b[:, 0], b[:, 4] > e)
    rng = np.random.default_rng(31)
    acc = {}
    for (sym, tf), arr in dados.items():
        t, o, h, l, c, v = arr.T
        N = len(c)
        if N < MIN_BARRAS[tf]:
            continue
        a = C.atr(h, l, c)
        r14 = F.rsi(c)
        ad = K.adx(h, l, c)
        e50d, _ = PB.diario(t, o, c)
        macd = C.ema(c, 12) - C.ema(c, 26)
        mh = macd - C.ema(macd, 9)
        with np.errstate(invalid="ignore", divide="ignore"):
            vm = np.r_[np.nan, pd.Series(v).rolling(20).mean().to_numpy()[:-1]]
            pos = (c - l) / (h - l)
        terco = np.minimum((np.arange(N) * 3) // N, 2)
        if tf in btc:
            bt, bup = btc[tf]
            b_up = bup[np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)]
        else:
            b_up = np.zeros(N, bool)
        todas = []   # (lado, j, ent, stop, alvo, nome, stop_nome, extra)
        for s, lado in ((-1, "b"), (1, "a")):
            for (j, e, st, tg, nome, ex) in exaustao(o, h, l, c, v, a, vm, s):
                todas.append((lado, j, e, st, tg, nome, "além do pavio", ex))
            for (j, e, st, tg, nome, stn, ex) in bandeira(h, l, c, v, a, vm, s):
                todas.append((lado, j, e, st, tg, nome.replace("Bandeira", "Bandeira de " + ("alta" if s == 1 else "baixa")), stn, ex))
        if not todas:
            continue
        df = pd.DataFrame(todas, columns=["lado", "j", "e", "st", "tg", "nome", "stn", "ex"])
        for (lado, nome, stn), g in df.groupby(["lado", "nome", "stn"]):
            s = 1 if lado == "a" else -1
            j = g["j"].to_numpy(int)
            ent, stp, tgt = g["e"].to_numpy(float), g["st"].to_numpy(float), g["tg"].to_numpy(float)
            exs = list(g["ex"])
            chaves = list(exs[0].keys())
            exm = {k: np.array([bool(x[k]) for x in exs]) for k in chaves}
            jr = rng.integers(260, N - HZ - 2, len(j))
            jp = rng.integers(260, N - HZ - 2, len(j))
            d_st = s * (ent - stp) / a[j]
            d_tg = s * (tgt - ent) / a[j]
            z = np.zeros(len(j), bool)
            for modo, (jj, ee) in (("real", (j, ent)), ("acaso", (jr, c[jr])), ("placebo", (jp, c[jp]))):
                ss = stp if modo == "real" else ee - s * d_st * a[jj]
                tt = tgt if modo == "real" else ee + s * d_tg * a[jj]
                out = F.avaliar(jj, ee, ss, tt, z, s, h, l, c, a)
                if out is None:
                    continue
                jv, res, custo, dpct = out
                dist = s * (ee - ss)
                keep = (dist > 0.2 * a[jj]) & (dist < 6 * a[jj])
                with np.errstate(invalid="ignore"):
                    fl = {
                        "BTC a favor": b_up[jv] if s == 1 else ~b_up[jv],
                        "BTC contra": ~b_up[jv] if s == 1 else b_up[jv],
                        "moeda a favor da EMA 50 do diário": (c[jv] > e50d[jv]) if s == 1 else (c[jv] < e50d[jv]),
                        "RSI esticado contra (<30/>70)": (r14[jv] < 30) if s == 1 else (r14[jv] > 70),
                        "RSI com força (>55/<45)": (r14[jv] > 55) if s == 1 else (r14[jv] < 45),
                        "volume > 1,5x": v[jv] > 1.5 * vm[jv],
                        "ADX > 25": ad[jv] > 25,
                        "vela de força": (pos[jv] > 0.67) if s == 1 else (pos[jv] < 0.33),
                        "MACD a favor": (mh[jv] > 0) if s == 1 else (mh[jv] < 0),
                    }
                    for k_, m_ in exm.items():       # confluências do próprio padrão (no acaso: as do sinal sorteado)
                        fl[k_] = m_[keep]
                fl = {k_: np.nan_to_num(x).astype(bool) for k_, x in fl.items()}
                mascaras = {"sem confluência": np.ones(len(jv), bool)}
                mascaras.update(fl)
                for (k1, m1), (k2, m2) in combinations(fl.items(), 2):
                    mascaras[k1 + " + " + k2] = m1 & m2
                for nf, fm in mascaras.items():
                    for na, (val, gnh, r) in res.items():
                        key = (tf, nome, stn, lado, nf, na, modo)
                        x = acc.setdefault(key, np.zeros((3, 5)))
                        for p in range(3):
                            m = fm & val & (terco[jv] == p)
                            if m.any():
                                x[p] += [m.sum(), gnh[m].sum(), r[m].sum(), (r[m] - custo["mercado"][m]).sum(),
                                         (dpct[m] * 100).sum()]
        print(f"  {sym} {tf} {len(todas)} entradas ({time.time() - t0:.0f}s)")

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

    cab = ["| Gráfico | Padrão / entrada | Stop | Lado | Confluência | Alvo | Stop % | Operações por período | Acerto por período | "
           "Acerto total | R mercado por período | R total | Acaso (acerto · R) |",
           "|---|---|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    fam = lambda x: x["nome"].split(" · ")[0]  # noqa: E731
    md = ["## Exaustão (pavio grande) e bandeira com Fibonacci 23,6% / 38,2% — 15m, 1h, 4h e 1d", "",
          f"{len({s for s, t in dados})} criptos da WEEX · 15m: 12 meses · 1h e 4h: 18 meses · 1d: 48 meses · cada gráfico em 3 períodos iguais", "",
          f"Combinações com pelo menos {MIN_N} operações em cada período: {len(real)}. "
          f"Lucram nos 3 períodos e ganham do acaso por boa margem: **{len(firme)}** "
          f"(o sorteio no lugar das entradas de verdade conseguiria **{len(firme_pl)}** só por sorte).", ""]
    md += ["### Resumo por família e gráfico (firmes de verdade × por sorte)", "",
           "| Família | Gráfico | Lado | Firmes | Por sorte (placebo) |", "|---|---|---|--:|--:|"]
    for f_ in sorted({fam(x) for x in real}):
        for tf in ("15m", "1h", "4h", "1d"):
            for ld in ("compra", "venda"):
                a1 = sum(1 for x in firme if fam(x) == f_ and x["tf"] == tf and x["lado"] == ld)
                a2 = sum(1 for x in firme_pl if fam(x) == f_ and x["tf"] == tf and x["lado"] == ld)
                if a1 or a2:
                    md.append(f"| {f_} | {tf} | {ld} | {a1} | {a2} |")
    md += ["", "### Sem confluência: melhor versão de cada entrada em cada gráfico (pior período)", ""] + cab
    base = [x for x in real if x["f"] == "sem confluência"]
    for key in sorted({(x["nome"], x["tf"], x["lado"]) for x in base}):
        x = max([y for y in base if (y["nome"], y["tf"], y["lado"]) == key], key=lambda y: min(y["rm"]))
        md.append(linha(x))
    md += ["", "### As 30 de maior acerto entre as firmes", ""] + cab
    for x in sorted(firme, key=lambda x: -min(x["ac"]))[:30]:
        md.append(linha(x))
    md += ["", "### As 25 mais lucrativas entre as firmes (pior período)", ""] + cab
    for x in sorted(firme, key=lambda x: -min(x["rm"]))[:25]:
        md.append(linha(x))
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
