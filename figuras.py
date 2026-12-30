"""Retração, furo-e-retomada, triângulos e cunhas — 15m, 1h e 4h, 12 meses (4 trimestres).

Famílias (compra; venda é o espelho):
 A) Rompimento + furo + retomada: fecha acima do último topo (nível L); depois volta, FURA L (mínima < L − 0,1 ATR)
    e fecha de novo acima de L -> entra no fechamento. Stop: mínima do furo − 0,1 ATR.
 B) Retração de Fibonacci: impulso fundo->topo de pelo menos 3 ATR; o preço volta até 61,8%.
    Entrada: ordem no 61,8% ou vela que encosta e fecha acima do 61,8%. Stop: abaixo do 78,6% ou abaixo do fundo (100%).
    Alvo: R (1, 1,5, 2) ou o topo do impulso.
 C) Triângulos e cunhas (linhas pelos 2 últimos topos e 2 últimos fundos, convergindo, dentro de 80 velas):
    simétrico, ascendente, descendente, cunha de alta, cunha de baixa.
    - Toque: preço encosta na linha de baixo e fecha acima -> compra (na de cima, venda). Stop 0,5 ATR além da linha.
      Alvo: R ou a linha oposta.
    - Rompimento: fecha fora do padrão -> a favor. Stop: último fundo (topo) dentro do padrão.
Confluências: nenhuma · tendência do diário (EMA 50) · RSI 14 em zona (< 40 compra / > 60 venda) ·
              volume > 1,5x · BTC a favor no diário.
Saída em até 48 velas. Taxa 0,12% (mercado) e 0,04% (maker) em R. Controle do acaso: mesmas distâncias de stop
e alvo (em ATR) com entradas em datas sorteadas.

Rodar:  python figuras.py 50
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import historico as H
import cruzamento as C
import pullback as PB

TFS = ("4h", "1h", "15m")
HZ = 48
ALVOS = (1.0, 1.5, 2.0)
TX = {"mercado": 0.0012, "maker": 0.0004}


def pivos(x, k, alto):
    w = pd.Series(x).rolling(2 * k + 1, center=True)
    m = (w.max() if alto else w.min()).to_numpy()
    p = np.where(x == m)[0]
    if len(p):
        p = p[np.r_[True, np.diff(p) > 1]]
    return p


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()


# ------------------------------------------------------------------ famílias
def furo_retomada(h, l, c, a, s):
    N = len(c)
    piv = C.ultimos_pivos(h if s == 1 else l, 3, s == 1, quantos=1)[0]
    out = []
    i = 260
    while i < N - HZ - 2:
        L = piv[i - 1]
        if np.isfinite(L) and np.isfinite(a[i]) and s * (c[i] - L) > 0 and s * (c[i - 1] - L) <= 0:
            at = a[i]
            furou, ext, ok = False, None, False
            for j in range(i + 1, min(N - HZ - 1, i + 25)):
                lj = l[j] if s == 1 else h[j]
                if s * (lj - (L - s * 0.1 * at)) < 0:
                    furou = True
                    ext = lj if ext is None else (min(ext, lj) if s == 1 else max(ext, lj))
                if furou and s * (c[j] - L) > 0:
                    out.append((j, c[j], ext - s * 0.1 * at, None, "furo e retomada", "-"))
                    ok = True
                    break
                if s * (c[j] - (L - s * 1.5 * at)) < 0:
                    break
            i = j + 1 if ok else i + 1
        else:
            i += 1
    return out


def fibonacci(h, l, c, a, s):
    """Impulso: compra = fundo (pivô) -> topo (pivô) >= 3 ATR; espera retração até 61,8%."""
    N = len(c)
    pa, pb = (pivos(l, 3, False), pivos(h, 3, True)) if s == 1 else (pivos(h, 3, True), pivos(l, 3, False))
    ext_a = l if s == 1 else h
    ext_b = h if s == 1 else l
    out = []
    for tb in pb:
        if tb < 260 or tb + 3 >= N - HZ - 2:
            continue
        ant = pa[pa < tb]
        if not len(ant):
            continue
        ta = ant[-1]
        A_, B_ = ext_a[ta], ext_b[tb]
        imp = s * (B_ - A_)
        if not np.isfinite(a[tb]) or imp < 3 * a[tb] or tb - ta > 60:
            continue
        n618 = B_ - s * 0.618 * imp
        n786 = B_ - s * 0.786 * imp
        for j in range(tb + 3, min(N - HZ - 1, tb + 40)):   # pivô só é conhecido 3 velas depois
            if s * ((h[j] if s == 1 else l[j]) - B_) > 0:    # fez novo topo antes: sem retração
                break
            toca = (l[j] <= n618) if s == 1 else (h[j] >= n618)
            if toca:
                for nome_st, st in (("abaixo do 78,6%", n786 - s * 0.1 * a[j]), ("abaixo do fundo do impulso", A_ - s * 0.1 * a[j])):
                    out.append((j, n618, st, B_, "Fibonacci 61,8% · ordem no nível", nome_st, True))
                    if s * (c[j] - n618) > 0:
                        out.append((j, c[j], st, B_, "Fibonacci 61,8% · vela fecha a favor", nome_st, False))
                break
    return out


def figuras(o, h, l, c, a, r14):
    """Triângulos e cunhas por vela. Devolve lista de operações (toque e rompimento) dos dois lados."""
    N = len(c)
    ph, pl = pivos(h, 3, True), pivos(l, 3, False)
    conf_h, conf_l = ph + 3, pl + 3
    nh = np.searchsorted(conf_h, np.arange(N), side="right")
    nl = np.searchsorted(conf_l, np.arange(N), side="right")
    ops = []
    ultimo = {}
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
        if not (0 < larg_i < larg_ini) or larg_i < 1.0 * at:      # precisa convergir e ter espaço
            continue
        plano = 0.5 * at / 20
        if su < -plano and sl > plano:
            fig = "Triângulo simétrico"
        elif abs(su) <= plano and sl > plano:
            fig = "Triângulo ascendente"
        elif su < -plano and abs(sl) <= plano:
            fig = "Triângulo descendente"
        elif su > plano and sl > plano and sl > su:
            fig = "Cunha de alta (subindo)"
        elif su < -plano and sl < -plano and su < sl:
            fig = "Cunha de baixa (descendo)"
        else:
            continue
        up_p, lo_p = up_i - su, lo_i - sl
        dentro_antes = lo_p < c[i - 1] < up_p
        if not dentro_antes:
            continue
        chave = (fig, h1, h2, l1, l2)
        # toque na linha de baixo -> compra; na de cima -> venda
        if l[i] <= lo_i + 0.1 * at and c[i] > lo_i and ultimo.get(chave + ("ta",), -99) < i - 5:
            ops.append(("a", i, c[i], lo_i - 0.5 * at, up_i, f"{fig} · toque na linha", "0,5 ATR além da linha", r14[i] < 40))
            ultimo[chave + ("ta",)] = i
        if h[i] >= up_i - 0.1 * at and c[i] < up_i and ultimo.get(chave + ("tb",), -99) < i - 5:
            ops.append(("b", i, c[i], up_i + 0.5 * at, lo_i, f"{fig} · toque na linha", "0,5 ATR além da linha", r14[i] > 60))
            ultimo[chave + ("tb",)] = i
        # rompimento
        if c[i] > up_i and ultimo.get(chave + ("ra",), -99) < 0:
            ops.append(("a", i, c[i], l[l2] - 0.1 * at, None, f"{fig} · rompimento", "último fundo do padrão", True))
            ultimo[chave + ("ra",)] = i
        if c[i] < lo_i and ultimo.get(chave + ("rb",), -99) < 0:
            ops.append(("b", i, c[i], h[h2] + 0.1 * at, None, f"{fig} · rompimento", "último topo do padrão", True))
            ultimo[chave + ("rb",)] = i
    return ops


# ------------------------------------------------------------------ avaliação
def avaliar(j, ent, stp, tgt, mesmo, s, h, l, c, a):
    dist = s * (ent - stp)
    ok = (dist > 0.2 * a[j]) & (dist < 6 * a[j])
    j, ent, stp, tgt, mesmo, dist = j[ok], ent[ok], stp[ok], tgt[ok], mesmo[ok], dist[ok]
    if not len(j):
        return None
    jan = j[:, None] + 1 + np.arange(HZ)[None, :]
    HH, LL = h[jan], l[jan]
    fim = c[j + HZ]
    contra = (LL <= stp[:, None]) if s == 1 else (HH >= stp[:, None])
    i_stop = np.where(contra.any(1), contra.argmax(1), HZ)
    na_vela = mesmo & ((l[j] <= stp) if s == 1 else (h[j] >= stp))
    res = {}
    alvos = {f"{R:g}R": ent + s * R * dist for R in ALVOS}
    tec = np.isfinite(tgt) & (s * (tgt - ent) > 0.5 * dist)
    if tec.any():
        alvos["alvo técnico"] = np.where(tec, tgt, np.nan)
    for nome, alvo in alvos.items():
        val = np.isfinite(alvo)
        fav = (HH >= alvo[:, None]) if s == 1 else (LL <= alvo[:, None])
        i_alvo = np.where(fav.any(1), fav.argmax(1), HZ)
        ganhou = (i_alvo < i_stop) & ~na_vela
        perdeu = ((i_stop <= i_alvo) & (i_stop < HZ)) | na_vela
        Rg = np.where(val, s * (alvo - ent) / dist, 0)
        r = np.where(ganhou, Rg, np.where(perdeu, -1.0, s * (fim - ent) / dist))
        res[nome] = (val, ganhou, r)
    custo = {k: v * ent / dist for k, v in TX.items()}
    return j, res, custo, dist / ent


def main(qtd):
    t0 = time.time()
    ms = H.meses(12)
    H.TFS = TFS
    dados, _ = H.baixar(qtd, ms)
    print(f"{len(dados)} gráficos em {time.time() - t0:.0f}s")
    tri = [ms[0:3], ms[3:6], ms[6:9], ms[9:12]]
    btc = {}
    for tf in TFS:
        if ("BTCUSDT", tf) in dados:
            b = dados[("BTCUSDT", tf)]
            e, _ = PB.diario(b[:, 0], b[:, 1], b[:, 4])
            btc[tf] = (b[:, 0], b[:, 4] > e)
    cen = []
    if ("BTCUSDT", "1h") in dados:
        b = dados[("BTCUSDT", "1h")]
        mm = pd.to_datetime(b[:, 0], unit="s").strftime("%Y-%m").to_numpy()
        for q in tri:
            cc = b[np.isin(mm, q), 4]
            cen.append(f"{q[0]} a {q[-1]}: BTC {(cc[-1] / cc[0] - 1) * 100:+.0f}%")
    rng = np.random.default_rng(9)
    acc = {}
    for (sym, tf), arr in dados.items():
        t, o, h, l, c, v = arr.T
        N = len(c)
        if N < 1500:
            continue
        a = C.atr(h, l, c)
        r14 = rsi(c)
        e50d, _ = PB.diario(t, o, c)
        with np.errstate(invalid="ignore", divide="ignore"):
            volx = v / np.r_[np.nan, pd.Series(v).rolling(20).mean().to_numpy()[:-1]] > 1.5
        mes = pd.to_datetime(t, unit="s").strftime("%Y-%m").to_numpy()
        qi = np.full(N, -1)
        for k, q in enumerate(tri):
            qi[np.isin(mes, q)] = k
        if tf in btc:
            bt, bup = btc[tf]
            b_up = bup[np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)]
        else:
            b_up = np.zeros(N, bool)
        todas = []   # (lado, j, ent, stop, alvo_tec, nome, stop_nome, mesmo, rsi_ok)
        for s, lado in ((1, "a"), (-1, "b")):
            for (j, e, st, tg, nome, stn) in furo_retomada(h, l, c, a, s):
                todas.append((lado, j, e, st, np.nan if tg is None else tg, nome, "mínima/máxima do furo", False, None))
            for (j, e, st, tg, nome, stn, mesmo) in fibonacci(h, l, c, a, s):
                todas.append((lado, j, e, st, tg, nome, stn, mesmo, None))
        for (lado, j, e, st, tg, nome, stn, rz) in figuras(o, h, l, c, a, r14):
            todas.append((lado, j, e, st, np.nan if tg is None else tg, nome, stn, False, rz))
        if not todas:
            continue
        df = pd.DataFrame(todas, columns=["lado", "j", "e", "st", "tg", "nome", "stn", "mesmo", "rz"])
        for (lado, nome, stn), g in df.groupby(["lado", "nome", "stn"]):
            s = 1 if lado == "a" else -1
            j = g["j"].to_numpy(int)
            ent, stp, tgt = g["e"].to_numpy(float), g["st"].to_numpy(float), g["tg"].to_numpy(float)
            mesmo = g["mesmo"].to_numpy(bool)
            # acaso: mesmas distâncias em ATR, entrada no fechamento de velas sorteadas
            jr = rng.integers(260, N - HZ - 2, len(j))
            d_st = s * (ent - stp) / a[j]
            d_tg = s * (tgt - ent) / a[j]
            ent_r = c[jr]
            for modo, (jj, ee, ss, tt, mm_) in (("real", (j, ent, stp, tgt, mesmo)),
                                               ("acaso", (jr, ent_r, ent_r - s * d_st * a[jr], ent_r + s * d_tg * a[jr], np.zeros(len(j), bool)))):
                out = avaliar(jj, ee, ss, tt, mm_, s, h, l, c, a)
                if out is None:
                    continue
                jv, res, custo, dpct = out
                with np.errstate(invalid="ignore"):
                    filtros = {"sem confluência": np.ones(len(jv), bool),
                               "tendência do diário a favor": (c[jv] > e50d[jv]) if s == 1 else (c[jv] < e50d[jv]),
                               "RSI 14 em zona": (r14[jv] < 40) if s == 1 else (r14[jv] > 60),
                               "volume > 1,5x": volx[jv],
                               "BTC a favor no diário": b_up[jv] if s == 1 else ~b_up[jv]}
                for nf, fm in filtros.items():
                    fm = np.nan_to_num(fm).astype(bool)
                    for na, (val, gnh, r) in res.items():
                        k = (tf, nome, stn, lado, nf, na, modo)
                        x = acc.setdefault(k, np.zeros((4, 6)))
                        for p in range(4):
                            m = fm & val & (qi[jv] == p)
                            if m.any():
                                x[p] += [m.sum(), gnh[m].sum(), r[m].sum(), (r[m] - custo["mercado"][m]).sum(),
                                         (r[m] - custo["maker"][m]).sum(), (dpct[m] * 100).sum()]
        print(f"  {sym} {tf} ({time.time() - t0:.0f}s)")
    print(f"cálculo em {time.time() - t0:.0f}s")

    L_ = []
    for k, x in acc.items():
        tf, nome, stn, lado, nf, na, modo = k
        n = x[:, 0]
        if n.min() < 25:
            continue
        L_.append({"tf": tf, "nome": nome, "stn": stn, "lado": "compra" if lado == "a" else "venda", "f": nf, "alvo": na, "modo": modo,
                   "n": n.astype(int).tolist(), "ac": (x[:, 1] / n * 100).tolist(), "r0": (x[:, 2] / n).tolist(),
                   "rm": (x[:, 3] / n).tolist(), "rk": (x[:, 4] / n).tolist(), "st": float(x[:, 5].sum() / n.sum())})
    real = [x for x in L_ if x["modo"] == "real"]
    acaso = [x for x in L_ if x["modo"] == "acaso"]
    pct = lambda xs: " / ".join(f"{v:.0f}%" for v in xs)  # noqa: E731
    rr = lambda xs: " / ".join(f"{v:+.2f}" for v in xs)  # noqa: E731
    familia = lambda x: x["nome"].split(" · ")[0].replace("Fibonacci 61,8%", "Fibonacci 61,8%")  # noqa: E731
    md = ["## Retração, furo-e-retomada, triângulos e cunhas — 15m, 1h e 4h, 12 meses", "",
          f"{len({s for s, t in dados})} moedas da WEEX · **4 trimestres:** " + " · ".join(cen), "",
          "Valores na ordem dos 4 trimestres. R = resultado médio por operação em múltiplos do risco; R bruto = sem taxa; "
          "R mercado = com 0,12%; R maker = com 0,04%. Stop % = distância média do stop.", "",
          "### Quantas combinações deram lucro nos 4 trimestres (de verdade × acaso)", "",
          "| Família | Combinações | Bruto > 0 | (acaso) | Mercado > 0 | (acaso) | Maker > 0 | (acaso) | Melhor: pior trimestre (mercado) |",
          "|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    fams = sorted({familia(x) for x in real})
    for f in fams:
        R_ = [x for x in real if familia(x) == f]
        A_ = [x for x in acaso if familia(x) == f]
        best = max(R_, key=lambda x: min(x["rm"]))
        md.append(f"| {f} | {len(R_)} | {sum(min(x['r0']) > 0 for x in R_)} | {sum(min(x['r0']) > 0 for x in A_)} | "
                  f"{sum(min(x['rm']) > 0 for x in R_)} | {sum(min(x['rm']) > 0 for x in A_)} | {sum(min(x['rk']) > 0 for x in R_)} | "
                  f"{sum(min(x['rk']) > 0 for x in A_)} | {min(best['rm']):+.2f}R |")
    md += ["", "### As 30 melhores (pior trimestre, taxa a mercado)", "",
           "| Gráfico | Padrão / entrada | Stop | Lado | Confluência | Alvo | Stop % | Operações por trimestre | Acerto | R bruto | R mercado | R maker |",
           "|---|---|---|---|---|---|--:|--:|--:|--:|--:|--:|"]
    for x in sorted(real, key=lambda x: -min(x["rm"]))[:30]:
        md.append(f"| {x['tf']} | {x['nome']} | {x['stn']} | {x['lado']} | {x['f']} | {x['alvo']} | {x['st']:.2f}% | {'/'.join(map(str, x['n']))} | "
                  f"{pct(x['ac'])} | {rr(x['r0'])} | {rr(x['rm'])} | {rr(x['rk'])} |")
    md += ["", "### Mesmo ranking no acaso", ""]
    for x in sorted(acaso, key=lambda x: -min(x["rm"]))[:8]:
        md.append(f"- {x['tf']} · {x['nome']} · {x['stn']} · {x['lado']} · {x['f']} · {x['alvo']} · acerto {pct(x['ac'])} · R mercado {rr(x['rm'])}")
    md += ["", "### Melhor versão de cada padrão (pior trimestre, mercado), comparada ao acaso", "",
           "| Padrão / entrada | Gráfico | Lado | Confluência | Alvo | Acerto | R mercado | Acerto acaso | R mercado acaso |", "|---|---|---|---|---|--:|--:|--:|--:|"]
    ac_idx = {(x["tf"], x["nome"], x["stn"], x["lado"], x["f"], x["alvo"]): x for x in acaso}
    for nome in sorted({x["nome"] for x in real}):
        cand = [x for x in real if x["nome"] == nome]
        x = max(cand, key=lambda x: min(x["rm"]))
        y = ac_idx.get((x["tf"], x["nome"], x["stn"], x["lado"], x["f"], x["alvo"]))
        md.append(f"| {nome} | {x['tf']} | {x['lado']} | {x['f']} | {x['alvo']} | {pct(x['ac'])} | {rr(x['rm'])} | "
                  + (f"{pct(y['ac'])} | {rr(y['rm'])} |" if y else "– | – |"))
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
