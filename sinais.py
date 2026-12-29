"""Sinais de entrada no gráfico de 1h para as criptos da WEEX.

Para cada moeda, testa 6 estratégias técnicas conhecidas nos últimos ~40 dias de velas de 1h
(backtest), com stop e 4 alvos (1R, 2R, 3R, 4R), saídas parciais de 25% em cada alvo,
stop indo para a entrada depois do alvo 1 e taxas da corretora. Só gera sinal ao vivo
quando a estratégia funcionou nessa moeda E na média de todas as moedas, e quando há
confluência de indicadores. O tamanho da posição sai de um risco fixo da banca.

Rodar sozinho para testar com dados reais:  python sinais.py teste 150
"""
import datetime as dt
import math
import os
import sys

import numpy as np
import pandas as pd

NOMES = {
    "pullback": "Pullback na EMA 20 a favor da tendência",
    "rompimento": "Rompimento de 20 velas com volume",
    "squeeze": "Squeeze de Bollinger rompendo com volume",
    "rsi": "RSI saindo da zona extrema a favor da tendência",
    "macd": "Cruzamento do MACD a favor da tendência",
    "supertrend": "Virada do Supertrend com volume",
}
CONFL_NOMES = ("tendência (EMA 200)", "EMA 20 x 50", "volume acima da média", "RSI saudável",
               "MACD", "Supertrend")


def _cfg(C, k, d):
    try:
        return C(k, d)
    except Exception:  # noqa: BLE001
        return d


# ---------------------------------------------------------------- indicadores
def indicadores(c):
    """c = [[t, o, h, l, c, v], ...] em ordem. Devolve dict de arrays numpy."""
    a = np.asarray(c, dtype=float)
    t, o, h, l, cl, v = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
    s = pd.Series(cl)
    ema = lambda n: s.ewm(span=n, adjust=False).mean().to_numpy()  # noqa: E731
    pc = np.concatenate([[cl[0]], cl[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    d = np.diff(cl, prepend=cl[0])
    up = pd.Series(np.where(d > 0, d, 0.0)).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    dn = pd.Series(np.where(d < 0, -d, 0.0)).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    rsi = np.where(dn == 0, 100.0, 100 - 100 / (1 + up / np.where(dn == 0, 1, dn)))
    m12, m26 = ema(12), ema(26)
    macd = m12 - m26
    macd_sig = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    mid = s.rolling(20).mean().to_numpy()
    sd = s.rolling(20).std(ddof=0).to_numpy()
    bb_up, bb_dn = mid + 2 * sd, mid - 2 * sd
    bbw = (bb_up - bb_dn) / mid
    bbw_q = pd.Series(bbw).rolling(100, min_periods=50).quantile(0.2).to_numpy()
    vma = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    volx = np.where(vma > 0, v / np.where(vma > 0, vma, 1), 0.0)
    dc_hi = pd.Series(h).rolling(20).max().shift(1).to_numpy()
    dc_lo = pd.Series(l).rolling(20).min().shift(1).to_numpy()
    # ADX 14
    upm, dnm = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    pdm = np.where((upm > dnm) & (upm > 0), upm, 0.0)
    ndm = np.where((dnm > upm) & (dnm > 0), dnm, 0.0)
    w = lambda x: pd.Series(x).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()  # noqa: E731
    atr_w = np.where(atr > 0, atr, 1)
    pdi, ndi = 100 * w(pdm) / atr_w, 100 * w(ndm) / atr_w
    dx = 100 * abs(pdi - ndi) / np.where(pdi + ndi > 0, pdi + ndi, 1)
    adx = w(dx)
    # Supertrend (ATR 10, multiplicador 3)
    atr10 = pd.Series(tr).ewm(alpha=1 / 10, adjust=False).mean().to_numpy()
    hl2 = (h + l) / 2
    ub, lb = hl2 + 3 * atr10, hl2 - 3 * atr10
    st_dir = np.ones(len(cl))
    st_line = np.zeros(len(cl))
    fu, fl = ub.copy(), lb.copy()
    for i in range(1, len(cl)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cl[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cl[i - 1] < fl[i - 1]) else fl[i - 1]
        if st_dir[i - 1] == 1:
            st_dir[i] = -1 if cl[i] < fl[i] else 1
        else:
            st_dir[i] = 1 if cl[i] > fu[i] else -1
        st_line[i] = fl[i] if st_dir[i] == 1 else fu[i]
    return {"t": t, "o": o, "h": h, "l": l, "c": cl, "v": v, "e20": ema(20), "e50": ema(50), "e200": ema(200),
            "atr": atr, "rsi": rsi, "macd": macd, "macd_sig": macd_sig, "bb_mid": mid, "bb_up": bb_up,
            "bb_dn": bb_dn, "bbw": bbw, "bbw_q": bbw_q, "volx": volx, "dc_hi": dc_hi, "dc_lo": dc_lo,
            "adx": adx, "st_dir": st_dir, "st_line": st_line}


def _prev(x):
    return np.concatenate([[np.nan], x[:-1]])


def _min_ant(x, n=5):
    return pd.Series(x).rolling(n).min().to_numpy()


def _max_ant(x, n=5):
    return pd.Series(x).rolling(n).max().to_numpy()


def estrategias(I):
    """Para cada estratégia: (máscara de compra, stop da compra, máscara de venda, stop da venda)."""
    c, o, h, l, atr = I["c"], I["o"], I["h"], I["l"], I["atr"]
    e20, e50, e200, rsi = I["e20"], I["e50"], I["e200"], I["rsi"]
    up = (c > e200) & (e50 > e200)
    dn = (c < e200) & (e50 < e200)
    lo5, hi5 = _min_ant(l) - 0.2 * atr, _max_ant(h) + 0.2 * atr
    rp, mp, sp = _prev(rsi), _prev(I["macd"]), _prev(I["macd_sig"])
    stp = _prev(I["st_dir"])
    with np.errstate(invalid="ignore"):
        E = {
            "pullback": (up & (e20 > e50) & (l <= e20 * 1.002) & (c > e20) & (c > o) & (rsi >= 40) & (rsi <= 65), lo5,
                         dn & (e20 < e50) & (h >= e20 * 0.998) & (c < e20) & (c < o) & (rsi >= 35) & (rsi <= 60), hi5),
            "rompimento": ((c > I["dc_hi"]) & (I["volx"] >= 1.8) & (I["adx"] >= 20) & (c > e200), c - 1.5 * atr,
                           (c < I["dc_lo"]) & (I["volx"] >= 1.8) & (I["adx"] >= 20) & (c < e200), c + 1.5 * atr),
            "squeeze": ((_prev(I["bbw"]) <= _prev(I["bbw_q"])) & (c > I["bb_up"]) & (I["volx"] >= 1.5),
                        np.minimum(I["bb_mid"], c - 0.8 * atr),
                        (_prev(I["bbw"]) <= _prev(I["bbw_q"])) & (c < I["bb_dn"]) & (I["volx"] >= 1.5),
                        np.maximum(I["bb_mid"], c + 0.8 * atr)),
            "rsi": (up & (rp < 35) & (rsi >= 35) & (c > o), lo5,
                    dn & (rp > 65) & (rsi <= 65) & (c < o), hi5),
            "macd": (up & (mp <= sp) & (I["macd"] > I["macd_sig"]) & (I["macd"] < 0), lo5,
                     dn & (mp >= sp) & (I["macd"] < I["macd_sig"]) & (I["macd"] > 0), hi5),
            "supertrend": ((stp == -1) & (I["st_dir"] == 1) & (I["volx"] >= 1.3) & (c > e200), I["st_line"],
                           (stp == 1) & (I["st_dir"] == -1) & (I["volx"] >= 1.3) & (c < e200), I["st_line"]),
        }
    return E


def confluencia(I, i, d):
    c = I["c"][i]
    if d == "a":
        f = [c > I["e200"][i], I["e20"][i] > I["e50"][i], I["volx"][i] >= 1.2, 45 <= I["rsi"][i] <= 70,
             I["macd"][i] > I["macd_sig"][i], I["st_dir"][i] == 1]
    else:
        f = [c < I["e200"][i], I["e20"][i] < I["e50"][i], I["volx"][i] >= 1.2, 30 <= I["rsi"][i] <= 55,
             I["macd"][i] < I["macd_sig"][i], I["st_dir"][i] == -1]
    return sum(bool(x) for x in f), [n for n, x in zip(CONFL_NOMES, f) if x]


def _stop_ok(entry, stop, atr, d):
    """Distância do stop entre 0,8 e 3 ATR (e no mínimo 0,4% do preço)."""
    dist = entry - stop if d == "a" else stop - entry
    lo, hi = max(0.8 * atr, entry * 0.004), 3 * atr
    if not (dist == dist) or dist <= 0:
        dist = 1.5 * atr
    dist = min(max(dist, lo), max(hi, lo))
    return entry - dist if d == "a" else entry + dist


# ---------------------------------------------------------------- simulação de uma operação
def simular(I, i, d, entry, stop, max_velas=72, taxa=0.0012):
    """Entrada no fechamento da vela i. 25% em cada alvo (1R..4R); stop vai para a entrada após o
    alvo 1, para o alvo 1 após o alvo 2, para o alvo 2 após o alvo 3. Se a vela toca stop e alvo,
    considera o stop primeiro (conservador). Devolve None se a operação ainda não terminou."""
    R = abs(entry - stop)
    if R <= 0:
        return None
    sgn = 1 if d == "a" else -1
    tps = [entry + sgn * k * R for k in (1, 2, 3, 4)]
    stop_cur, k, res, resto = stop, 0, 0.0, 1.0
    n = len(I["c"])
    fim = min(n - 1, i + max_velas)
    if i + 1 > fim:
        return None
    for j in range(i + 1, fim + 1):
        hi, lo = I["h"][j], I["l"][j]
        if (lo <= stop_cur) if d == "a" else (hi >= stop_cur):
            res += resto * (stop_cur - entry) * sgn / R
            resto = 0
            break
        while k < 4 and ((hi >= tps[k]) if d == "a" else (lo <= tps[k])):
            res += 0.25 * (k + 1)
            resto -= 0.25
            k += 1
            stop_cur = entry if k == 1 else tps[k - 2]
        if resto <= 1e-9:
            break
    else:
        if i + max_velas > n - 1:
            return None  # ainda aberta
        res += resto * (I["c"][fim] - entry) * sgn / R
    res -= taxa * entry / R
    return {"r": res, "k": k}


# ---------------------------------------------------------------- análise de uma moeda
def analisar(c, ultima_fechada=True):
    """Backtest de todas as estratégias nesta moeda + sinal na última vela fechada."""
    if len(c) < 300:
        return None
    I = indicadores(c)
    n = len(I["c"])
    fim = n - 1 if ultima_fechada else n  # a última vela ainda está aberta
    E = estrategias(I)
    trades, vivos = {}, []
    for nome, (ml, sl, ms, ss) in E.items():
        for d, mask, stops in (("a", ml, sl), ("b", ms, ss)):
            res, ult = [], -99
            for i in np.flatnonzero(np.nan_to_num(mask[:fim]).astype(bool)):
                if i < 210:
                    continue
                entry = I["c"][i]
                stop = _stop_ok(entry, stops[i], I["atr"][i], d)
                if i == fim - 1:
                    vivos.append({"e": nome, "d": d, "i": i, "entry": entry, "stop": stop})
                if i - ult < 6:
                    continue  # evita contar o mesmo movimento várias vezes
                ult = i
                r = simular(I, i, d, entry, stop)
                if r:
                    res.append(r)
            trades[(nome, d)] = res
    return {"trades": trades, "vivos": vivos, "I": I}


def resumo(res):
    n = len(res)
    if not n:
        return {"n": 0, "p1": 0, "p2": 0, "p3": 0, "p4": 0, "exp": 0, "soma": 0, "h1": 0}
    k = [x["k"] for x in res]
    return {"n": n, "h1": sum(1 for x in k if x >= 1), "p1": sum(1 for x in k if x >= 1) / n,
            "p2": sum(1 for x in k if x >= 2) / n, "p3": sum(1 for x in k if x >= 3) / n,
            "p4": sum(1 for x in k if x >= 4) / n, "soma": sum(x["r"] for x in res),
            "exp": sum(x["r"] for x in res) / n}


def nota(loc, pool, confl, C):
    """Mistura o histórico da moeda com a média de todas as moedas (para não confiar em
    amostra pequena) e dá nota A, B ou nada."""
    k0 = float(_cfg(C, "sinais_peso_media_geral", 8))
    p1 = (loc["h1"] + k0 * pool["p1"]) / (loc["n"] + k0)
    exp = (loc["soma"] + k0 * pool["exp"]) / (loc["n"] + k0)
    if pool["exp"] <= 0 or pool["n"] < 30:
        return None, p1, exp
    if (exp >= float(_cfg(C, "sinais_nota_a_resultado_medio", 0.35)) and p1 >= float(_cfg(C, "sinais_nota_a_alvo1", 0.6))
            and loc["n"] >= 4 and confl >= 4 and loc["exp"] > 0):
        return "A", p1, exp
    if (exp >= float(_cfg(C, "sinais_nota_b_resultado_medio", 0.15)) and p1 >= float(_cfg(C, "sinais_nota_b_alvo1", 0.5))
            and loc["n"] >= 3 and confl >= 3 and loc["exp"] > 0):
        return "B", p1, exp
    return None, p1, exp


def gerenciamento(entry, stop, nota_, C):
    banca = float(_cfg(C, "sinais_banca_usd", 1000))
    risco = float(_cfg(C, "sinais_risco_nota_a_pct" if nota_ == "A" else "sinais_risco_nota_b_pct",
                       2 if nota_ == "A" else 1)) / 100
    margem_pad = banca * float(_cfg(C, "sinais_margem_por_operacao_pct", 10)) / 100
    lev_max = float(_cfg(C, "sinais_alavancagem_max", 10))
    stop_pct = abs(entry - stop) / entry
    risco_usd = banca * risco
    posicao = risco_usd / stop_pct
    lev = max(1, min(lev_max, math.ceil(posicao / margem_pad)))
    margem = posicao / lev
    if margem > banca * 0.5:  # nunca usa mais da metade da banca numa operação
        margem = banca * 0.5
        posicao = margem * lev
        risco_usd = posicao * stop_pct
    return {"banca": banca, "risco_usd": risco_usd, "risco_pct": risco_usd / banca * 100, "posicao": posicao,
            "margem": margem, "lev": int(lev), "stop_pct": stop_pct * 100}


# ---------------------------------------------------------------- gráfico
def grafico(c, sinal, arquivo):
    """Desenha as últimas 80 velas de 1h com EMAs, entrada, stop e alvos. Devolve o caminho ou None."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print("matplotlib indisponível:", e)
        return None
    I = indicadores(c)
    n = len(I["c"])
    ini = max(0, n - 80)
    x = np.arange(n - ini)
    o, h, l, cl = (I[k][ini:] for k in ("o", "h", "l", "c"))
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=110)
    fig.patch.set_facecolor("white")
    cor = np.where(cl >= o, "#16a34a", "#dc2626")
    ax.vlines(x, l, h, color=cor, linewidth=0.8)
    ax.bar(x, np.where(abs(cl - o) > 0, cl - o, (h - l) * 0.02), bottom=o, color=cor, width=0.65)
    for k, cr, nm in (("e20", "#2563eb", "EMA 20"), ("e50", "#f59e0b", "EMA 50"), ("e200", "#7c3aed", "EMA 200")):
        ax.plot(x, I[k][ini:], color=cr, linewidth=1.1, label=nm)
    ultimo = x[-1] + 0.5
    xi = sinal["i"] - ini
    linhas = [(sinal["entry"], "#111827", "Entrada"), (sinal["stop"], "#dc2626", "Stop")] + \
             [(tp, "#16a34a", f"Alvo {k}") for k, tp in enumerate(sinal["tps"], 1)]
    for y, cr, nm in linhas:
        ax.hlines(y, xi, ultimo + 6, colors=cr, linestyles="--" if nm != "Entrada" else "-", linewidth=1.2)
        ax.text(ultimo + 6.3, y, f"{nm} {fmt(y)}", va="center", fontsize=8, color=cr)
    lado = sinal["d"] == "a"
    ax.annotate("COMPRA" if lado else "VENDA", xy=(xi, sinal["entry"]),
                xytext=(xi - 6, sinal["entry"] + (-1 if lado else 1) * 2.2 * abs(sinal["entry"] - sinal["stop"])),
                arrowprops=dict(arrowstyle="->", color="#111827"), fontsize=9, fontweight="bold")
    ax.fill_between([xi, ultimo + 6], sinal["entry"], sinal["stop"], color="#fee2e2", alpha=0.6)
    ax.fill_between([xi, ultimo + 6], sinal["entry"], sinal["tps"][-1], color="#dcfce7", alpha=0.6)
    ax.set_xlim(-1, ultimo + 16)
    ys = np.concatenate([l, h, [sinal["stop"], sinal["tps"][-1]]])
    pad = (ys.max() - ys.min()) * 0.05
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ts = I["t"][ini:]
    marcas = list(range(0, len(x), 12))
    ax.set_xticks(marcas)
    ax.set_xticklabels([(dt.datetime.fromtimestamp(ts[m], dt.timezone.utc) - dt.timedelta(hours=3)).strftime("%d/%m %Hh")
                        for m in marcas], fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"{sinal['nome']} · {'LONG (compra)' if lado else 'SHORT (venda)'} · 1h · {NOMES[sinal['e']]} · Nota {sinal['nota']}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(arquivo)
    plt.close(fig)
    return arquivo


def fmt(p):
    if p >= 1000:
        return f"{p:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if p >= 1:
        return f"{p:.4g}".replace(".", ",") if p < 10 else f"{p:.2f}".replace(".", ",")
    return f"{p:.5g}".replace(".", ",")


def pct(a, b):
    return (b / a - 1) * 100


def pf(x, casas=1):
    return f"{x:+.{casas}f}".replace(".", ",")


def usd(x):
    return "$" + f"{x:,.0f}".replace(",", ".")


def texto_sinal(s, C):
    g = s["g"]
    lado = s["d"] == "a"
    passos = [" → tire 25%, stop na entrada", " → tire 25%, stop no alvo 1",
              " → tire 25%, stop no alvo 2", " → saia do resto"]
    linhas = [f"{'🟢 LONG (compra)' if lado else '🔴 SHORT (venda)'} · {s['nome']} · Nota {s['nota']}",
              f"{NOMES[s['e']]} (1h)",
              f"Confluência {s['confl']}/6: {', '.join(s['confl_nomes'])}",
              "",
              f"Entrada: {fmt(s['entry'])} (vale até {fmt(s['limite'])})",
              f"Stop: {fmt(s['stop'])} ({pf(pct(s['entry'], s['stop']))}%)"]
    for k, tp in enumerate(s["tps"], 1):
        linhas.append(f"Alvo {k}: {fmt(tp)} ({pf(pct(s['entry'], tp))}%) 1:{k}{passos[k - 1]}")
    loc, pool = s["loc"], s["pool"]
    linhas += ["",
               f"Histórico nesta moeda (~40 dias): {loc['n']} sinais · alvo 1 em {loc['p1']*100:.0f}% · "
               f"alvo 4 em {loc['p4']*100:.0f}% · resultado médio {pf(loc['exp'], 2)}R",
               f"Em todas as criptos: {pool['n']} sinais · alvo 1 em {pool['p1']*100:.0f}% · "
               f"resultado médio {pf(pool['exp'], 2)}R",
               "",
               f"Gerenciamento (banca {usd(g['banca'])}, risco {pf(g['risco_pct'])[1:]}%):",
               f"Posição {usd(g['posicao'])} · margem {usd(g['margem'])} · alavancagem {g['lev']}x",
               f"Perda se bater o stop: {usd(g['risco_usd'])} · cada 25% vendido no alvo N rende N × {usd(g['risco_usd'] * 0.25)}"]
    if s.get("link"):
        linhas.append(s["link"])
    return "\n".join(linhas)


# ---------------------------------------------------------------- execução horária
def gerar_sinais(moedas, C):
    """moedas: lista de dicts com nome, id, preco, vol, link, c1h (velas com volume, a última aberta).
    Devolve (sinais_ordenados, estatística_geral)."""
    analises = {}
    pool = {}
    for m in moedas:
        try:
            a = analisar(m["c1h"])
        except Exception as e:  # noqa: BLE001
            print("análise falhou", m["nome"], e)
            continue
        if not a:
            continue
        analises[m["id"]] = a
        for k, v in a["trades"].items():
            pool.setdefault(k, []).extend(v)
    pool_res = {k: resumo(v) for k, v in pool.items()}
    vol_min = float(_cfg(C, "sinais_volume_min_usd", 3_000_000))
    tol = float(_cfg(C, "sinais_tolerancia_entrada_r", 0.3))
    sinais = []
    for m in moedas:
        a = analises.get(m["id"])
        if not a or (m.get("vol") or 0) < vol_min:
            continue
        I = a["I"]
        for v in a["vivos"]:
            k = (v["e"], v["d"])
            loc, pl = resumo(a["trades"].get(k, [])), pool_res.get(k, resumo([]))
            confl, confl_nomes = confluencia(I, v["i"], v["d"])
            nt, p1, exp = nota(loc, pl, confl, C)
            if not nt:
                continue
            R = abs(v["entry"] - v["stop"])
            sgn = 1 if v["d"] == "a" else -1
            limite = v["entry"] + sgn * tol * R
            preco = m["preco"]
            # o preço já andou demais ou já passou do stop: não manda entrada atrasada
            if (preco - limite) * sgn > 0 or (preco - v["stop"]) * sgn <= 0:
                continue
            s = dict(v, nome=m["nome"], id=m["id"], link=m.get("link"), nota=nt, p1=p1, exp=exp,
                     confl=confl, confl_nomes=confl_nomes, loc=loc, pool=pl, limite=limite,
                     tps=[v["entry"] + sgn * kk * R for kk in (1, 2, 3, 4)],
                     t_sinal=int(I["t"][v["i"]]) + 3600, c1h=m["c1h"])
            s["g"] = gerenciamento(s["entry"], s["stop"], nt, C)
            sinais.append(s)
    # uma estratégia por moeda/direção: a de melhor resultado esperado
    ordem = lambda s: (0 if s["nota"] == "A" else 1, -s["exp"])  # noqa: E731
    melhor = {}
    for s in sinais:
        k = (s["id"], s["d"])
        if k not in melhor or ordem(s) < ordem(melhor[k]):
            melhor[k] = s
    sinais = sorted(melhor.values(), key=ordem)
    return sinais, pool_res


def acompanhar(aberto, velas, agora_ts):
    """Repassa as velas de 1h desde o sinal e diz até onde a operação chegou."""
    d, e, s0, tps = aberto["d"], aberto["entry"], aberto["stop"], aberto["tps"]
    sgn = 1 if d == "a" else -1
    stop_cur, k, fim, motivo = s0, 0, False, ""
    for v in velas:
        if v[0] + 3600 <= aberto["t_sinal"]:
            continue
        hi, lo = v[2], v[3]
        if (lo <= stop_cur) if d == "a" else (hi >= stop_cur):
            fim, motivo = True, "stop" if k == 0 else f"stop ajustado após o alvo {k}"
            break
        while k < 4 and ((hi >= tps[k]) if d == "a" else (lo <= tps[k])):
            k += 1
            stop_cur = e if k == 1 else tps[k - 2]
        if k == 4:
            fim, motivo = True, "alvo 4"
            break
    if not fim and agora_ts - aberto["t_sinal"] > 72 * 3600:
        fim, motivo = True, "tempo esgotado (72h)"
    R = abs(e - s0)
    res = sum(0.25 * (j + 1) for j in range(k))
    if fim and motivo.startswith("stop"):
        res += (1 - 0.25 * k) * (stop_cur - e) * sgn / R
    return {"k": k, "fim": fim, "motivo": motivo, "r": res, "stop_cur": stop_cur}


# ---------------------------------------------------------------- validação fora da amostra
def fora_da_amostra(moedas, C, parte=0.65):
    """Dá as notas usando só os primeiros 65% das velas e mede como os sinais A/B se saíram
    nos 35% finais (dados que o filtro não viu). É o teste honesto da assertividade."""
    treino, pool = {}, {}
    for m in moedas:
        c = m["c1h"]
        cut = int(len(c) * parte)
        a = analisar(c[:cut], ultima_fechada=False)
        if not a:
            continue
        treino[m["id"]] = (a, cut)
        for k, v in a["trades"].items():
            pool.setdefault(k, []).extend(v)
    pool_res = {k: resumo(v) for k, v in pool.items()}
    out = {"A": [], "B": [], "todos": []}
    for m in moedas:
        if m["id"] not in treino:
            continue
        a, cut = treino[m["id"]]
        I = indicadores(m["c1h"])
        n = len(I["c"])
        for nome, (ml, sl, ms, ss) in estrategias(I).items():
            for d, mask, stops in (("a", ml, sl), ("b", ms, ss)):
                ult = -99
                for i in np.flatnonzero(np.nan_to_num(mask[:n - 1]).astype(bool)):
                    if i < cut or i - ult < 6:
                        continue
                    ult = i
                    entry = I["c"][i]
                    stop = _stop_ok(entry, stops[i], I["atr"][i], d)
                    r = simular(I, i, d, entry, stop)
                    if not r:
                        continue
                    out["todos"].append(r)
                    confl, _ = confluencia(I, i, d)
                    nt, _, _ = nota(resumo(a["trades"].get((nome, d), [])), pool_res.get((nome, d), resumo([])), confl, C)
                    if nt:
                        out[nt].append(r)
    return {k: resumo(v) for k, v in out.items()}


# ---------------------------------------------------------------- teste com dados reais
def _teste(qtd):
    import requests
    W = "https://api-contract.weex.com/capi/v3/market/"
    S = requests.Session()
    info = S.get(W + "exchangeInfo", timeout=30).json()
    perp = {s["symbol"]: s.get("baseAsset") for s in info.get("symbols", [])
            if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT"}
    tick = [t for t in S.get(W + "ticker/24hr", timeout=30).json() if t["symbol"] in perp]
    tick.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)
    moedas = []
    import time
    for t in tick[:qtd]:
        try:
            r = S.get(W + "klines", params={"symbol": t["symbol"], "interval": "1h", "limit": 1000}, timeout=30)
            ks = r.json()
            c = sorted({int(k[0]) // 1000: [int(k[0]) // 1000] + [float(x) for x in k[1:6]] for k in ks}.values())
            moedas.append({"nome": perp[t["symbol"]], "id": t["symbol"], "preco": float(t["lastPrice"]),
                           "vol": float(t["quoteVolume"]), "c1h": c, "link": ""})
        except Exception as e:  # noqa: BLE001
            print(t["symbol"], e)
        time.sleep(0.05)
    print(f"{len(moedas)} moedas, {len(moedas[0]['c1h']) if moedas else 0} velas de 1h cada")
    cfg = {}
    sinais, pool = gerar_sinais(moedas, lambda k, d: cfg.get(k, d))
    md = ["## Teste das estratégias com dados reais da WEEX", "",
          f"{len(moedas)} moedas · ~{len(moedas[0]['c1h']) // 24 if moedas else 0} dias de velas de 1h", "",
          "| Estratégia | Lado | Sinais | Alvo 1 | Alvo 2 | Alvo 3 | Alvo 4 | Resultado médio (R) |",
          "|---|---|--:|--:|--:|--:|--:|--:|"]
    for (e, d), r in sorted(pool.items(), key=lambda kv: -kv[1]["exp"]):
        md.append(f"| {NOMES[e]} | {'long' if d == 'a' else 'short'} | {r['n']} | {r['p1']*100:.0f}% | "
                  f"{r['p2']*100:.0f}% | {r['p3']*100:.0f}% | {r['p4']*100:.0f}% | {r['exp']:+.2f} |")
    oos = fora_da_amostra(moedas, lambda k, d: cfg.get(k, d))
    md += ["", "### Validação fora da amostra (notas dadas com 65% dos dias, resultado medido nos 35% finais)", "",
           "| Grupo | Sinais | Alvo 1 | Alvo 2 | Alvo 3 | Alvo 4 | Resultado médio (R) | Soma (R) |",
           "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for k, nm in (("A", "Nota A"), ("B", "Nota B"), ("todos", "Todos os sinais, sem filtro")):
        r = oos[k]
        md.append(f"| {nm} | {r['n']} | {r['p1']*100:.0f}% | {r['p2']*100:.0f}% | {r['p3']*100:.0f}% | "
                  f"{r['p4']*100:.0f}% | {r['exp']:+.2f} | {r['soma']:+.1f} |")
    md += ["", f"### Sinais que sairiam agora: {len(sinais)}", ""]
    for s in sinais[:15]:
        md += ["```", texto_sinal(s, lambda k, d: d), "```"]
    os.makedirs("teste_graficos", exist_ok=True)
    for s in sinais[:3]:
        grafico(s["c1h"], s, f"teste_graficos/{s['nome']}.png")
    txt = "\n".join(md)
    print(txt)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "teste":
        _teste(int(sys.argv[2]) if len(sys.argv) > 2 else 150)
