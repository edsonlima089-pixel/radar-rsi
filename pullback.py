"""Rompimento de topo/fundo + pullback (reteste), a favor da tendência do diário — gráficos de 1h e 15m.

Compra (venda é o espelho):
  1) Rompimento: o preço FECHA acima do último topo confirmado (pivô de 3 velas de cada lado) -> nível L.
  2) Pullback: nas 20 velas seguintes o preço volta até L (mínima encosta em L + 0,1 ATR) sem antes fechar
     abaixo de L − stop. Se fechar abaixo antes de encostar, o rompimento é descartado.
  3) Entrada (duas formas):
     - "ordem no nível": ordem limitada em L + 0,1 ATR (entra quando o preço encosta);
     - "confirmação": espera a vela que encostou fechar de volta acima de L e entra no fechamento.
  4) Stop: um pouco abaixo de L (antigo topo que virou suporte): L − 0,25 ATR ou L − 0,5 ATR.
  5) Alvo: 1R, 1,5R, 2R ou 3R (R = distância entrada–stop); até 48 velas, depois sai no preço.
Tendência do dia (só opera a favor): nenhuma · preço acima/abaixo da EMA 50 do diário da moeda ·
  dia em alta/baixa (preço x abertura do dia) · BTC acima/abaixo da EMA 50 do diário · moeda e BTC juntos.
Dados: 12 meses de 60 criptos da WEEX (arquivo público da Binance), em 4 trimestres = 4 cenários.
Controle do acaso: entradas em datas sorteadas com o mesmo tamanho de stop.

Rodar:  python pullback.py 60
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import historico as H
import cruzamento as C

TFS = ("1h", "15m")
JANELA = 20
HZ = 48
ALVOS = (1.0, 1.5, 2.0, 3.0)
STOPS = (0.25, 0.5)
TX = {"mercado": 0.0012, "maker": 0.0004}


def diario(t, o, c):
    """Para cada vela: (preço > EMA50 do diário até ontem), (preço > abertura do dia)."""
    idx = pd.to_datetime(t, unit="s")
    s = pd.DataFrame({"o": o, "c": c}, index=idx)
    d = s.resample("1D").agg({"o": "first", "c": "last"}).dropna()
    e50 = d["c"].ewm(span=50, adjust=False).mean().shift(1)       # só dias já fechados
    abre = d["o"]
    dia = idx.floor("1D")
    e = e50.reindex(dia).to_numpy()
    ab = abre.reindex(dia).to_numpy()
    return e, ab


def operacoes(o, h, l, c, a, lado, ent_tipo, buf):
    """Lista de entradas: (vela da entrada, preço de entrada, stop)."""
    N = len(c)
    s = 1 if lado == "a" else -1
    piv = C.ultimos_pivos(h if s == 1 else l, 3, s == 1, quantos=1)[0]
    out = []
    i = 260
    while i < N - HZ - 2:
        L = piv[i - 1]
        if np.isfinite(L) and np.isfinite(a[i]) and s * (c[i] - L) > 0 and s * (c[i - 1] - L) <= 0:
            at = a[i]
            stop = L - s * buf * at
            toque = L + s * 0.1 * at
            entrou = False
            for j in range(i + 1, min(N - HZ - 1, i + 1 + JANELA)):
                encostou = (l[j] <= toque) if s == 1 else (h[j] >= toque)
                if encostou:
                    if ent_tipo == "ordem no nível":      # a ordem é executada ao encostar, mesmo que a vela feche contra
                        out.append((j, toque, stop, True))
                        entrou = True
                        break
                    if s * (c[j] - L) > 0:               # confirmação: fechou de volta a favor
                        out.append((j, c[j], stop, False))
                        entrou = True
                        break
                    if s * (c[j] - stop) < 0:            # encostou e fechou além do stop: sem confirmação, descarta
                        break
            i = j + 1 if entrou else i + 1
        else:
            i += 1
    return out


def resultado(ops, lado, h, l, c):
    s = 1 if lado == "a" else -1
    if not ops:
        return None
    j = np.array([x[0] for x in ops])
    ent = np.array([x[1] for x in ops], float)
    stp = np.array([x[2] for x in ops], float)
    mesmo = np.array([x[3] for x in ops])              # ordem no nível: a própria vela pode bater o stop
    dist = s * (ent - stp)
    ok = dist > 0
    j, ent, stp, mesmo, dist = j[ok], ent[ok], stp[ok], mesmo[ok], dist[ok]
    jan = j[:, None] + 1 + np.arange(HZ)[None, :]
    HH, LL = h[jan], l[jan]
    fim = c[j + HZ]
    contra = (LL <= stp[:, None]) if s == 1 else (HH >= stp[:, None])
    i_stop = np.where(contra.any(1), contra.argmax(1), HZ)
    na_vela = mesmo & (((l[j] <= stp) if s == 1 else (h[j] >= stp)))
    res = {}
    for R in ALVOS:
        alvo = ent + s * R * dist
        fav = (HH >= alvo[:, None]) if s == 1 else (LL <= alvo[:, None])
        i_alvo = np.where(fav.any(1), fav.argmax(1), HZ)
        ganhou = (i_alvo < i_stop) & ~na_vela
        perdeu = ((i_stop <= i_alvo) & (i_stop < HZ)) | na_vela
        r = np.where(ganhou, R, np.where(perdeu, -1.0, s * (fim - ent) / dist))
        res[R] = (ganhou, r)
    custo = {k: v * ent / dist for k, v in TX.items()}
    return j, res, custo, dist / ent


def main(qtd):
    t0 = time.time()
    ms = H.meses(12)
    H.TFS = TFS
    dados, _ = H.baixar(qtd, ms)
    print(f"{len(dados)} gráficos em {time.time() - t0:.0f}s · {ms[0]} a {ms[-1]}")
    tri = [ms[0:3], ms[3:6], ms[6:9], ms[9:12]]
    btc = {}
    for tf in TFS:
        if ("BTCUSDT", tf) in dados:
            b = dados[("BTCUSDT", tf)]
            e, _ = diario(b[:, 0], b[:, 1], b[:, 4])
            btc[tf] = (b[:, 0], b[:, 4] > e)
    cen = []
    if ("BTCUSDT", "1h") in dados:
        b = dados[("BTCUSDT", "1h")]
        mm = pd.to_datetime(b[:, 0], unit="s").strftime("%Y-%m").to_numpy()
        for q in tri:
            cc = b[np.isin(mm, q), 4]
            ch = (cc[-1] / cc[0] - 1) * 100
            cen.append(f"{q[0]} a {q[-1]}: BTC {ch:+.0f}%")
    rng = np.random.default_rng(3)
    acc = {}
    for (sym, tf), arr in dados.items():
        t, o, h, l, c, v = arr.T
        N = len(c)
        if N < 2000:
            continue
        a = C.atr(h, l, c)
        e50d, abre = diario(t, o, c)
        mes = pd.to_datetime(t, unit="s").strftime("%Y-%m").to_numpy()
        qi = np.full(N, -1)
        for k, q in enumerate(tri):
            qi[np.isin(mes, q)] = k
        if tf in btc:
            bt, bup = btc[tf]
            pos = np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)
            b_up = bup[pos]
        else:
            b_up = np.zeros(N, bool)
        with np.errstate(invalid="ignore"):
            filtros = {
                "sem filtro": (np.ones(N, bool), np.ones(N, bool)),
                "acima/abaixo da EMA 50 do diário": (c > e50d, c < e50d),
                "dia em alta/baixa (preço x abertura do dia)": (c > abre, c < abre),
                "BTC acima/abaixo da EMA 50 do diário": (b_up, ~b_up),
                "moeda e BTC a favor no diário": ((c > e50d) & b_up, (c < e50d) & ~b_up),
            }
        for ent_tipo in ("ordem no nível", "confirmação"):
            for buf in STOPS:
                for lado in "ab":
                    ops = operacoes(o, h, l, c, a, lado, ent_tipo, buf)
                    if not ops:
                        continue
                    jj = np.array([x[0] for x in ops])
                    # acaso: mesmas distâncias de stop (em ATR), entrada no fechamento de velas sorteadas
                    s = 1 if lado == "a" else -1
                    dist_atr = np.array([s * (x[1] - x[2]) for x in ops]) / a[jj]
                    jr = rng.integers(260, N - HZ - 2, len(ops))
                    ops_r = [(int(j_), c[j_], c[j_] - s * d_ * a[j_], False) for j_, d_ in zip(jr, dist_atr)]
                    for modo, oo in (("real", ops), ("acaso", ops_r)):
                        out = resultado(oo, lado, h, l, c)
                        if out is None:
                            continue
                        j, res, custo, dpct = out
                        for nf, (fa, fb) in filtros.items():
                            fm = np.nan_to_num((fa if lado == "a" else fb)[j]).astype(bool)
                            for R, (g, r) in res.items():
                                k = (tf, ent_tipo, buf, lado, nf, R, modo)
                                x = acc.setdefault(k, np.zeros((4, 6)))
                                for p in range(4):
                                    mm_ = fm & (qi[j] == p)
                                    if mm_.any():
                                        x[p] += [mm_.sum(), g[mm_].sum(), r[mm_].sum(), (r[mm_] - custo["mercado"][mm_]).sum(),
                                                 (r[mm_] - custo["maker"][mm_]).sum(), (dpct[mm_] * 100).sum()]
        print(f"  {sym} {tf} ({time.time() - t0:.0f}s)")
    print(f"cálculo em {time.time() - t0:.0f}s")

    L_ = []
    for k, x in acc.items():
        tf, et, buf, lado, nf, R, modo = k
        n = x[:, 0]
        if n.min() < 30:
            continue
        L_.append({"tf": tf, "et": et, "buf": buf, "lado": "compra" if lado == "a" else "venda", "f": nf, "R": R, "modo": modo,
                   "n": n.astype(int).tolist(), "ac": (x[:, 1] / n * 100).tolist(), "r0": (x[:, 2] / n).tolist(),
                   "rm": (x[:, 3] / n).tolist(), "rk": (x[:, 4] / n).tolist(), "st": float(x[:, 5].sum() / n.sum())})
    real = [x for x in L_ if x["modo"] == "real"]
    acaso = [x for x in L_ if x["modo"] == "acaso"]
    pct = lambda xs: " / ".join(f"{v:.0f}%" for v in xs)  # noqa: E731
    rr = lambda xs: " / ".join(f"{v:+.2f}" for v in xs)  # noqa: E731
    md = ["## Rompimento + pullback a favor da tendência do diário — 1h e 15m, 12 meses", "",
          f"{len({s for s, t in dados})} moedas da WEEX · **4 trimestres (cenários):** " + " · ".join(cen), "",
          "Valores na ordem dos 4 trimestres. R = resultado médio por operação em múltiplos do risco. "
          "R bruto = sem taxa; R mercado = com 0,12%; R maker = com 0,04%. Stop % = distância média do stop.", "",
          "### Quantas combinações deram lucro nos 4 trimestres", "",
          "| Critério | De verdade | Acaso (mesmo stop, datas sorteadas) |", "|---|--:|--:|"]
    for nm, f in [("R bruto > 0 nos 4", lambda x: min(x["r0"]) > 0), ("R mercado > 0 nos 4", lambda x: min(x["rm"]) > 0),
                  ("R maker > 0 nos 4", lambda x: min(x["rk"]) > 0), ("R mercado > +0,10 nos 4", lambda x: min(x["rm"]) > 0.10)]:
        md.append(f"| {nm} | {sum(1 for x in real if f(x))} de {len(real)} | {sum(1 for x in acaso if f(x))} de {len(acaso)} |")
    md += ["", "### As 25 melhores (pior trimestre, taxa a mercado)", "",
           "| Gráfico | Entrada | Stop | Lado | Tendência do dia | Alvo | Stop % | Operações por trimestre | Acerto | R bruto | R mercado | R maker |",
           "|---|---|--:|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    for x in sorted(real, key=lambda x: -min(x["rm"]))[:25]:
        md.append(f"| {x['tf']} | {x['et']} | {x['buf']:g} ATR | {x['lado']} | {x['f']} | {x['R']:g}R | {x['st']:.2f}% | {'/'.join(map(str, x['n']))} | "
                  f"{pct(x['ac'])} | {rr(x['r0'])} | {rr(x['rm'])} | {rr(x['rk'])} |")
    md += ["", "### Mesmo ranking no acaso", ""]
    for x in sorted(acaso, key=lambda x: -min(x["rm"]))[:6]:
        md.append(f"- {x['tf']} · {x['et']} · {x['buf']:g} ATR · {x['lado']} · {x['f']} · {x['R']:g}R · acerto {pct(x['ac'])} · R mercado {rr(x['rm'])}")
    md += ["", "### A sua regra (stop 0,25 ATR além do nível, a favor da EMA 50 do diário), real x acaso", "",
           "| Gráfico | Entrada | Lado | Alvo | Operações | Acerto (real) | R mercado (real) | Acerto (acaso) | R mercado (acaso) |",
           "|---|---|---|--:|--:|--:|--:|--:|--:|"]
    ac_idx = {(x["tf"], x["et"], x["buf"], x["lado"], x["f"], x["R"]): x for x in acaso}
    for x in real:
        if x["buf"] == 0.25 and x["f"] == "acima/abaixo da EMA 50 do diário":
            y = ac_idx.get((x["tf"], x["et"], x["buf"], x["lado"], x["f"], x["R"]))
            md.append(f"| {x['tf']} | {x['et']} | {x['lado']} | {x['R']:g}R | {'/'.join(map(str, x['n']))} | {pct(x['ac'])} | {rr(x['rm'])} | "
                      + (f"{pct(y['ac'])} | {rr(y['rm'])} |" if y else "– | – |"))
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
