"""Varredura de indicadores: testa ~30 indicadores técnicos em todas as criptos da WEEX
(15m, 1h, 4h e diário) e mede a taxa de acerto de forma honesta.

Medidas para cada sinal (entrada no fechamento da vela do sinal, taxa de 0,12% ida e volta):
  1:1  -> stop a 1,5 ATR e alvo a 1,5 ATR: acertou se bateu o alvo antes do stop (50% = moeda)
  1:2  -> stop a 1,5 ATR e alvo a 3 ATR
  dir5 -> o preço 5 velas depois estava a favor (acerto de direção)
  alvo curto -> alvo a 0,3 ATR e stop a 1,5 ATR: mostra como se "fabrica" acerto alto que perde dinheiro
Cada medida é dada nos primeiros 65% das velas e nos 35% finais, para ver se o acerto se mantém.

Rodar:  python varredura.py 300
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

W = "https://api-contract.weex.com/capi/v3/market/"
TFS = ("15m", "1h", "4h", "1d")
HORIZ = 48
TAXA = 0.0012


# ---------------------------------------------------------------- ferramentas
def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up, dn = rma(np.where(d > 0, d, 0.0), n), rma(np.where(d < 0, -d, 0.0), n)
    return np.where(dn == 0, 100.0, 100 - 100 / (1 + up / np.where(dn == 0, 1, dn)))


def prev(x, k=1):
    return np.concatenate([np.full(k, np.nan), x[:-k]])


def cross_up(a, b):
    with np.errstate(invalid="ignore"):
        return (prev(a) <= prev(b)) & (a > b)


def cross_dn(a, b):
    with np.errstate(invalid="ignore"):
        return (prev(a) >= prev(b)) & (a < b)


def atr_f(h, l, c, n=14):
    pc = prev(c)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return rma(tr, n), tr


def trailing_flip(c, h, l, mult, n):
    """Linha de stop móvel por ATR (UT Bot / Chandelier simplificado): devolve direção +1/-1."""
    a, _ = atr_f(h, l, c, n)
    st = np.zeros(len(c))
    d = np.ones(len(c))
    for i in range(1, len(c)):
        loss = mult * a[i]
        if c[i] > st[i - 1] and c[i - 1] > st[i - 1]:
            st[i] = max(st[i - 1], c[i] - loss)
        elif c[i] < st[i - 1] and c[i - 1] < st[i - 1]:
            st[i] = min(st[i - 1], c[i] + loss)
        else:
            st[i] = c[i] - loss if c[i] > st[i - 1] else c[i] + loss
        d[i] = 1 if c[i] > st[i] else -1
    return d


def supertrend(h, l, c, n=10, m=3.0):
    a = rma(np.maximum(h - l, np.maximum(abs(h - prev(c)), abs(l - prev(c)))), n)
    hl2 = (h + l) / 2
    ub, lb = hl2 + m * a, hl2 - m * a
    fu, fl = ub.copy(), lb.copy()
    d = np.ones(len(c))
    for i in range(1, len(c)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        d[i] = (-1 if c[i] < fl[i] else 1) if d[i - 1] == 1 else (1 if c[i] > fu[i] else -1)
    return d


def psar(h, l, af0=0.02, step=0.02, mx=0.2):
    n = len(h)
    d = np.ones(n)
    sar = l[0]
    ep, af, up = h[0], af0, True
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], af0
            elif h[i] > ep:
                ep, af = h[i], min(af + step, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], af0
            elif l[i] < ep:
                ep, af = l[i], min(af + step, mx)
        d[i] = 1 if up else -1
    return d


def flip(d):
    p = prev(d)
    return (p == -1) & (d == 1), (p == 1) & (d == -1)


# ---------------------------------------------------------------- indicadores (sinal de compra, sinal de venda)
def sinais(o, h, l, c, v):
    S = {}
    s200, s5 = sma(c, 200), sma(c, 5)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = rsi(c, 2)
        S["RSI 2 (Connors) + média 200"] = ((c > s200) & (r2 < 10), (c < s200) & (r2 > 90))
        r14 = rsi(c, 14)
        S["RSI 14 cruzando 30/70"] = (cross_up(r14, np.full(len(c), 30.0)), cross_dn(r14, np.full(len(c), 70.0)))
        ll, hh = pd.Series(l).rolling(14).min().to_numpy(), pd.Series(h).rolling(14).max().to_numpy()
        k = sma(100 * (c - ll) / np.where(hh - ll > 0, hh - ll, np.nan), 3)
        dd = sma(k, 3)
        S["Estocástico 14,3 (cruza abaixo de 20 / acima de 80)"] = (cross_up(k, dd) & (k < 20), cross_dn(k, dd) & (k > 80))
        rl, rh = pd.Series(r14).rolling(14).min().to_numpy(), pd.Series(r14).rolling(14).max().to_numpy()
        srsi = sma(100 * (r14 - rl) / np.where(rh - rl > 0, rh - rl, np.nan), 3)
        sd_ = sma(srsi, 3)
        S["Stoch RSI (cruza abaixo de 20 / acima de 80)"] = (cross_up(srsi, sd_) & (srsi < 20), cross_dn(srsi, sd_) & (srsi > 80))
        wr = -100 * (hh - c) / np.where(hh - ll > 0, hh - ll, np.nan)
        S["Williams %R saindo de -80/-20"] = (cross_up(wr, np.full(len(c), -80.0)), cross_dn(wr, np.full(len(c), -20.0)))
        tp = (h + l + c) / 3
        md = pd.Series(tp).rolling(20).apply(lambda x: np.mean(abs(x - x.mean())), raw=True).to_numpy()
        cci = (tp - sma(tp, 20)) / (0.015 * np.where(md > 0, md, np.nan))
        S["CCI 20 saindo de -100/+100"] = (cross_up(cci, np.full(len(c), -100.0)), cross_dn(cci, np.full(len(c), 100.0)))
        mf = tp * v
        pos = pd.Series(np.where(tp > prev(tp), mf, 0)).rolling(14).sum().to_numpy()
        neg = pd.Series(np.where(tp < prev(tp), mf, 0)).rolling(14).sum().to_numpy()
        mfi = 100 - 100 / (1 + pos / np.where(neg > 0, neg, np.nan))
        S["MFI 14 saindo de 20/80"] = (cross_up(mfi, np.full(len(c), 20.0)), cross_dn(mfi, np.full(len(c), 80.0)))
        mid = sma(c, 20)
        sd = pd.Series(c).rolling(20).std(ddof=0).to_numpy()
        bu, bl = mid + 2 * sd, mid - 2 * sd
        S["Bollinger: volta para dentro da banda"] = ((prev(c) < prev(bl)) & (c > bl), (prev(c) > prev(bu)) & (c < bu))
        S["Bollinger: rompe a banda"] = (cross_up(c, bu), cross_dn(c, bl))
        a20, _ = atr_f(h, l, c, 20)
        e20 = ema(c, 20)
        ku, kl = e20 + 2 * a20, e20 - 2 * a20
        S["Keltner: rompe o canal"] = (cross_up(c, ku), cross_dn(c, kl))
        dh, dl = prev(pd.Series(h).rolling(20).max().to_numpy()), prev(pd.Series(l).rolling(20).min().to_numpy())
        S["Donchian 20: rompimento"] = ((c > dh) & (prev(c) <= prev(dh)), (c < dl) & (prev(c) >= prev(dl)))
        e9, e21, e50, e200 = ema(c, 9), ema(c, 21), ema(c, 50), ema(c, 200)
        S["Cruzamento EMA 9 x 21"] = (cross_up(e9, e21), cross_dn(e9, e21))
        S["Cruzamento EMA 9 x 21 a favor da EMA 200"] = (cross_up(e9, e21) & (c > e200), cross_dn(e9, e21) & (c < e200))
        S["Cruzamento EMA 50 x 200"] = (cross_up(e50, e200), cross_dn(e50, e200))
        macd = ema(c, 12) - ema(c, 26)
        ms = ema(macd, 9)
        S["MACD cruzando a linha de sinal"] = (cross_up(macd, ms), cross_dn(macd, ms))
        S["MACD cruzando o zero"] = (cross_up(macd, np.zeros(len(c))), cross_dn(macd, np.zeros(len(c))))
        S["Supertrend 10,3 virando"] = flip(supertrend(h, l, c))
        S["Parabolic SAR virando"] = flip(psar(h, l))
        tk = (pd.Series(h).rolling(9).max() + pd.Series(l).rolling(9).min()).to_numpy() / 2
        kj = (pd.Series(h).rolling(26).max() + pd.Series(l).rolling(26).min()).to_numpy() / 2
        sa = prev((tk + kj) / 2, 26)
        sb = prev((pd.Series(h).rolling(52).max() + pd.Series(l).rolling(52).min()).to_numpy() / 2, 26)
        top, bot = np.fmax(sa, sb), np.fmin(sa, sb)
        S["Ichimoku: Tenkan x Kijun fora da nuvem"] = (cross_up(tk, kj) & (c > top), cross_dn(tk, kj) & (c < bot))
        a14, tr = atr_f(h, l, c, 14)
        um, dm = h - prev(h), prev(l) - l
        pdm, ndm = np.where((um > dm) & (um > 0), um, 0.0), np.where((dm > um) & (dm > 0), dm, 0.0)
        pdi, ndi = 100 * rma(pdm, 14) / a14, 100 * rma(ndm, 14) / a14
        adx = rma(100 * abs(pdi - ndi) / np.where(pdi + ndi > 0, pdi + ndi, np.nan), 14)
        S["DMI: +DI x -DI com ADX > 25"] = (cross_up(pdi, ndi) & (adx > 25), cross_dn(pdi, ndi) & (adx > 25))
        hc = (o + h + l + c) / 4
        ho = np.zeros(len(c))
        ho[0] = (o[0] + c[0]) / 2
        for i in range(1, len(c)):
            ho[i] = (ho[i - 1] + hc[i - 1]) / 2
        vd = (hc > ho).astype(float)
        p1, p2 = prev(vd), prev(vd, 2)
        S["Heikin Ashi: 2 velas virando de cor"] = ((vd == 1) & (p1 == 1) & (p2 == 0), (vd == 0) & (p1 == 0) & (p2 == 1))
        wma = lambda x, n: pd.Series(x).rolling(n).apply(lambda y: np.dot(y, np.arange(1, n + 1)) / (n * (n + 1) / 2), raw=True).to_numpy()  # noqa: E731
        hma = wma(2 * wma(c, 27) - wma(c, 55), 7)
        sl = np.sign(hma - prev(hma))
        S["Hull MA 55 virando"] = ((prev(sl) < 0) & (sl > 0), (prev(sl) > 0) & (sl < 0))
        S["UT Bot (ATR 10, sensibilidade 1)"] = flip(trailing_flip(c, h, l, 1.0, 10))
        S["Chandelier Exit (22, 3)"] = flip(trailing_flip(c, h, l, 3.0, 22))
        sh, sll = sma(h, 10), sma(l, 10)
        hlv = np.where(c > sh, 1, np.where(c < sll, -1, np.nan))
        hlv = pd.Series(hlv).ffill().to_numpy()
        S["SSL Channel 10 virando"] = flip(hlv)
        ap = (h + l + c) / 3
        esa = ema(ap, 10)
        dw = ema(abs(ap - esa), 10)
        ci = (ap - esa) / (0.015 * np.where(dw > 0, dw, np.nan))
        wt1 = ema(ci, 21)
        wt2 = sma(wt1, 4)
        S["WaveTrend (LazyBear) cruzando em -60/+60"] = (cross_up(wt1, wt2) & (wt1 < -60), cross_dn(wt1, wt2) & (wt1 > 60))
        kc_u, kc_l = sma(c, 20) + 1.5 * sma(tr, 20), sma(c, 20) - 1.5 * sma(tr, 20)
        sq_on = (bl > kc_l) & (bu < kc_u)
        mom = c - (pd.Series(h).rolling(20).max().to_numpy() + pd.Series(l).rolling(20).min().to_numpy()) / 4 - sma(c, 20) / 2
        solta = (prev(sq_on.astype(float)) == 1) & ~sq_on
        S["Squeeze Momentum (LazyBear) soltando"] = (solta & (mom > 0), solta & (mom < 0))
        rs = ema(r14, 5)
        dar = ema(ema(abs(rs - prev(rs)), 27), 27) * 4.236
        qq = np.zeros(len(c))
        for i in range(1, len(c)):
            if np.isnan(dar[i]):
                qq[i] = rs[i]
                continue
            nl, ns = rs[i] - dar[i], rs[i] + dar[i]
            if rs[i - 1] > qq[i - 1] and rs[i] > qq[i - 1]:
                qq[i] = max(qq[i - 1], nl)
            elif rs[i - 1] < qq[i - 1] and rs[i] < qq[i - 1]:
                qq[i] = min(qq[i - 1], ns)
            else:
                qq[i] = nl if rs[i] > qq[i - 1] else ns
        S["QQE (RSI 14, 5, 4,236) cruzando"] = (cross_up(rs, qq), cross_dn(rs, qq))
        hl = (h + l) / 2
        mx, mn = pd.Series(hl).rolling(9).max().to_numpy(), pd.Series(hl).rolling(9).min().to_numpy()
        val = np.zeros(len(c))
        fish = np.zeros(len(c))
        for i in range(1, len(c)):
            rng = mx[i] - mn[i]
            x = 0.66 * ((hl[i] - mn[i]) / rng - 0.5) + 0.67 * val[i - 1] if rng and rng == rng else 0.0
            val[i] = min(max(x, -0.999), 0.999)
            fish[i] = 0.5 * np.log((1 + val[i]) / (1 - val[i])) + 0.5 * fish[i - 1]
        S["Fisher Transform 9 cruzando"] = (cross_up(fish, prev(fish)) & (fish < -1.5), cross_dn(fish, prev(fish)) & (fish > 1.5))
        aup = 100 * pd.Series(h).rolling(26).apply(np.argmax, raw=True).to_numpy() / 25
        adn = 100 * pd.Series(l).rolling(26).apply(np.argmin, raw=True).to_numpy() / 25
        S["Aroon 25 cruzando"] = (cross_up(aup, adn), cross_dn(aup, adn))
        trix = 100 * (lambda x: (x - prev(x)) / prev(x))(ema(ema(ema(c, 15), 15), 15))
        S["TRIX 15 cruzando o zero"] = (cross_up(trix, np.zeros(len(c))), cross_dn(trix, np.zeros(len(c))))
        ao = sma(hl, 5) - sma(hl, 34)
        S["Awesome Oscillator cruzando o zero"] = (cross_up(ao, np.zeros(len(c))), cross_dn(ao, np.zeros(len(c))))
        low20, high20 = pd.Series(l).rolling(20).min().to_numpy(), pd.Series(h).rolling(20).max().to_numpy()
        eng_a = (c > o) & (prev(c) < prev(o)) & (c >= prev(o)) & (o <= prev(c)) & (np.fmin(l, prev(l)) <= low20)
        eng_b = (c < o) & (prev(c) > prev(o)) & (c <= prev(o)) & (o >= prev(c)) & (np.fmax(h, prev(h)) >= high20)
        S["Engolfo no fundo/topo de 20 velas"] = (eng_a, eng_b)
        vx = v / prev(sma(v, 20))
        S["Pico de volume (3x) com vela forte"] = ((vx > 3) & (c > o) & ((c - o) > 0.6 * (h - l)),
                                                     (vx > 3) & (c < o) & ((o - c) > 0.6 * (h - l)))
    return S, s5


# ---------------------------------------------------------------- resultado de cada vela como possível entrada
def primeiro_toque(h, l, nivel_alto, nivel_baixo, n):
    """Para cada vela i: em quantas velas (1..HORIZ) a máxima chega em nivel_alto[i] / a mínima em nivel_baixo[i]."""
    N = len(h)
    up = np.full(N, 10 ** 6)
    dn = np.full(N, 10 ** 6)
    for k in range(n, 0, -1):
        hk = np.concatenate([h[k:], np.full(k, np.nan)])
        lk = np.concatenate([l[k:], np.full(k, np.nan)])
        with np.errstate(invalid="ignore"):
            up = np.where(hk >= nivel_alto, k, up)
            dn = np.where(lk <= nivel_baixo, k, dn)
    return up, dn


def tabela_saidas(h, l, c, a):
    """Para compra e venda: resultado em R para alvos 1:1, 1:2 e alvo curto (0,3 ATR) com stop 1,5 ATR."""
    out = {}
    N = len(c)
    fut = np.concatenate([c[HORIZ:], np.full(HORIZ, np.nan)])
    sl = 1.5 * a
    taxa_r = TAXA * c / sl
    for nome, alvo in (("1:1", 1.5 * a), ("1:2", 3.0 * a), ("curto", 0.3 * a)):
        u_t, d_s = primeiro_toque(h, l, c + alvo, c - sl, HORIZ)      # compra
        u_s, d_t = primeiro_toque(h, l, c + sl, c - alvo, HORIZ)      # venda
        rr = alvo / sl
        for lado, tp_k, sl_k, sgn in (("a", u_t, d_s, 1), ("b", d_t, u_s, -1)):
            ganha = tp_k < sl_k
            perde = sl_k <= tp_k
            nada = (tp_k >= 10 ** 6) & (sl_k >= 10 ** 6)
            r = np.where(ganha, rr, -1.0)
            r = np.where(nada, sgn * (fut - c) / sl, r)
            r = r - taxa_r
            ok = np.isfinite(r) & (np.arange(N) < N - HORIZ)
            out[(nome, lado)] = (np.where(nada, (sgn * (fut - c) > 0), ganha), r, ok)
    f5 = np.concatenate([c[5:], np.full(5, np.nan)])
    for lado, sgn in (("a", 1), ("b", -1)):
        with np.errstate(invalid="ignore"):
            out[("dir5", lado)] = (sgn * (f5 - c) > c * TAXA, sgn * (f5 - c) / c * 100 - TAXA * 100,
                                   np.arange(N) < N - 5)
    return out


def connors_saida(c, s5, i, lado, a):
    """Saída clássica do RSI 2: fecha quando o preço cruza a média de 5 (máx. 48 velas), stop 3 ATR."""
    sgn = 1 if lado == "a" else -1
    stop = c[i] - sgn * 3 * a[i]
    for j in range(i + 1, min(len(c), i + 1 + HORIZ)):
        if sgn * (c[j] - stop) <= 0:
            return sgn * (stop - c[i]) / c[i] * 100 - TAXA * 100
        if (lado == "a" and c[j] > s5[j]) or (lado == "b" and c[j] < s5[j]):
            return sgn * (c[j] - c[i]) / c[i] * 100 - TAXA * 100
    return None


# ---------------------------------------------------------------- execução
def baixar(qtd):
    S = requests.Session()
    info = S.get(W + "exchangeInfo", timeout=30).json()
    perp = {s["symbol"] for s in info.get("symbols", []) if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT"}
    tick = [t for t in S.get(W + "ticker/24hr", timeout=30).json() if t["symbol"] in perp]
    tick.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)
    dados = {}
    for t in tick[:qtd]:
        for tf in TFS:
            for _ in range(3):
                try:
                    r = S.get(W + "klines", params={"symbol": t["symbol"], "interval": tf, "limit": 1000}, timeout=30)
                    if r.status_code == 429:
                        time.sleep(10)
                        continue
                    ks = r.json()
                    c = [v for _, v in sorted({int(k[0]) // 1000: [float(x) for x in k[1:6]] for k in ks}.items())]
                    if len(c) >= 300:
                        dados[(t["symbol"], tf)] = np.asarray(c[:-1])  # tira a vela ainda aberta
                    break
                except Exception as e:  # noqa: BLE001
                    print(t["symbol"], tf, e)
                    time.sleep(1)
            time.sleep(0.04)
    return dados


def main(qtd):
    t0 = time.time()
    dados = baixar(qtd)
    print(f"{len(dados)} gráficos baixados em {time.time() - t0:.0f}s")
    acc = {}  # (indicador, tf, lado, medida, parte) -> [acertos, total, soma_r]
    con = {}
    for (sym, tf), a in dados.items():
        o, h, l, c, v = a.T
        at, _ = atr_f(h, l, c, 14)
        S, s5 = sinais(o, h, l, c, v)
        tab = tabela_saidas(h, l, c, at)
        N = len(c)
        corte = int(N * 0.65)
        for nome, (ma, mb) in S.items():
            for lado, m in (("a", ma), ("b", mb)):
                idx = np.flatnonzero(np.nan_to_num(m).astype(bool))
                idx = idx[idx >= 200]
                if not len(idx):
                    continue
                keep = [idx[0]]
                for i in idx[1:]:
                    if i - keep[-1] >= 3:
                        keep.append(i)
                idx = np.asarray(keep)
                for medida in ("1:1", "1:2", "curto", "dir5"):
                    win, r, ok = tab[(medida, lado)]
                    for parte, sel in (("ini", idx[(idx < corte) & ok[idx]]), ("fim", idx[(idx >= corte) & ok[idx]])):
                        if not len(sel):
                            continue
                        k = (nome, tf, lado, medida, parte)
                        x = acc.setdefault(k, [0, 0, 0.0])
                        x[0] += int(np.sum(win[sel]))
                        x[1] += len(sel)
                        x[2] += float(np.nansum(r[sel]))
                if nome.startswith("RSI 2"):
                    for i in idx:
                        res = connors_saida(c, s5, i, lado, at)
                        if res is not None:
                            k = (tf, lado, "ini" if i < corte else "fim")
                            x = con.setdefault(k, [0, 0, 0.0])
                            x[0] += res > 0
                            x[1] += 1
                            x[2] += res
    # ---- relatório
    def g(k):
        x = acc.get(k, [0, 0, 0.0])
        return x[0] / x[1] * 100 if x[1] else float("nan"), x[1], x[2] / x[1] if x[1] else float("nan")

    linhas = []
    nomes = sorted({k[0] for k in acc})
    for nome in nomes:
        for tf in TFS:
            for lado in ("a", "b"):
                w1i, n1i, e1i = g((nome, tf, lado, "1:1", "ini"))
                w1f, n1f, e1f = g((nome, tf, lado, "1:1", "fim"))
                if n1f < 60 or n1i < 60:
                    continue
                w2f, _, e2f = g((nome, tf, lado, "1:2", "fim"))
                wdf, _, _ = g((nome, tf, lado, "dir5", "fim"))
                wcf, _, ecf = g((nome, tf, lado, "curto", "fim"))
                linhas.append((nome, tf, lado, n1i + n1f, w1i, w1f, e1f, w2f, e2f, wdf, wcf, ecf))
    linhas.sort(key=lambda x: -min(x[4], x[5]))  # o acerto tem que se manter nos dois períodos
    md = ["## Varredura de indicadores — criptos da WEEX", "",
          f"{qtd} moedas de maior volume · {len(dados)} gráficos (15m, 1h, 4h, diário) · até 1.000 velas cada · taxa 0,12% ida e volta", "",
          "Acerto 1:1 = bateu alvo de 1,5 ATR antes do stop de 1,5 ATR (50% é cara ou coroa). "
          "'Início' = primeiros 65% das velas, 'Final' = 35% finais (teste de que o acerto se mantém). "
          "Resultado em R = ganho médio por operação em múltiplos do risco, já com taxa.", "",
          "### Top 40 por acerto 1:1 (ordenado pelo PIOR dos dois períodos, para não premiar sorte)", "",
          "| # | Indicador | Gráfico | Lado | Sinais | Acerto 1:1 início | Acerto 1:1 final | Resultado 1:1 (R) | Acerto 1:2 | Resultado 1:2 (R) | Direção após 5 velas | Acerto alvo curto | Resultado alvo curto (R) |",
          "|--:|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for i, x in enumerate(linhas[:40], 1):
        md.append(f"| {i} | {x[0]} | {x[1]} | {'compra' if x[2] == 'a' else 'venda'} | {x[3]} | {x[4]:.0f}% | **{x[5]:.0f}%** | "
                  f"{x[6]:+.2f} | {x[7]:.0f}% | {x[8]:+.2f} | {x[9]:.0f}% | {x[10]:.0f}% | {x[11]:+.2f} |")
    melhores_lucro = sorted(linhas, key=lambda x: -min(x[6], x[8]))[:15]
    md += ["", "### Os 15 com melhor resultado em dinheiro no período final (pior entre 1:1 e 1:2)", "",
           "| Indicador | Gráfico | Lado | Sinais | Acerto 1:1 final | Resultado 1:1 (R) | Acerto 1:2 final | Resultado 1:2 (R) |",
           "|---|---|---|--:|--:|--:|--:|--:|"]
    for x in melhores_lucro:
        md.append(f"| {x[0]} | {x[1]} | {'compra' if x[2] == 'a' else 'venda'} | {x[3]} | {x[5]:.0f}% | {x[6]:+.2f} | {x[7]:.0f}% | {x[8]:+.2f} |")
    acima80 = [x for x in linhas if x[5] >= 80]
    md += ["", f"### Combinações com acerto 1:1 ≥ 80% no período final: {len(acima80)}", ""]
    md += [f"- {x[0]} · {x[1]} · {'compra' if x[2] == 'a' else 'venda'}: {x[5]:.0f}% ({x[3]} sinais)" for x in acima80] or ["- nenhuma"]
    curtos80 = sum(1 for x in linhas if x[10] >= 80)
    md += ["", f"Com o 'alvo curto' (alvo de 0,3 ATR e stop de 1,5 ATR), {curtos80} de {len(linhas)} combinações passam de 80% de acerto — "
           "mas veja a coluna de resultado: acerto alto assim vem com perda média."]
    md += ["", "### RSI 2 de Connors com a saída original (fecha ao cruzar a média de 5)", "",
           "| Gráfico | Lado | Sinais início | Acerto início | Sinais final | Acerto final | Ganho médio final (%) |",
           "|---|---|--:|--:|--:|--:|--:|"]
    for tf in TFS:
        for lado in ("a", "b"):
            i_, f_ = con.get((tf, lado, "ini"), [0, 0, 0]), con.get((tf, lado, "fim"), [0, 0, 0])
            if f_[1]:
                md.append(f"| {tf} | {'compra' if lado == 'a' else 'venda'} | {i_[1]} | {i_[0] / max(i_[1], 1) * 100:.0f}% | "
                          f"{f_[1]} | {f_[0] / f_[1] * 100:.0f}% | {f_[2] / f_[1]:+.2f}% |")
    md += ["", f"Tempo total: {time.time() - t0:.0f}s"]
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
