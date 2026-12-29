"""Alertas de entrada por confluência de indicadores (criptos perpétuas da WEEX).

Usa as combinações de combos.json (acerto 1:1 >= 65% nos dois períodos do teste).
Quando uma vela de 15m/1h/4h/1d fecha, confere todas as criptos; se alguma combinação
disparar na vela que acabou de fechar, manda no Telegram:

    APE/USDT LONG💸
    Entry: 0.0480
    Take: 0.0485 0.0492 0.0516
    Stop: 0.0455

Stop = 1,5 ATR (o mesmo do teste). Takes = resistências/suportes prováveis (topos e fundos
anteriores do gráfico); se não houver, 1,5 / 3 / 4,5 ATR.
A cada rodada (5 min) acompanha os sinais abertos com velas de 5m e avisa Take 1/2/3 e Stop.
Depois do Take 1 o stop vai para a entrada.
"""
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import varredura as V

ROOT = os.path.dirname(os.path.abspath(__file__))
SEG = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
JANELA = 5
ATRASO_MAX = 20 * 60      # só avisa se a vela fechou há menos de 20 min
MAX_ALERTAS = 8           # alertas com Entry/Take/Stop por rodada; o resto só aparece pelo nome
FILTROS = ["Tendência a favor (EMA 200)", "ADX > 25", "Volume > 1,5x a média", "BTC a favor (EMA 200 do BTC)"]
STABLES = {"USDC", "FDUSD", "TUSD", "DAI", "USDP", "BUSD", "USD1", "PYUSD", "USDE", "USDS", "RLUSD", "PAXG", "XAUT", "WBTC"}


def carregar_combos():
    try:
        with open(os.path.join(ROOT, "combos.json"), encoding="utf-8") as f:
            return json.load(f).get("combos", [])
    except (OSError, ValueError):
        return []


def velas(wx, sym, tf, limit=1000):
    ks = wx("klines", {"symbol": sym, "interval": tf, "limit": limit})
    d = {int(k[0]) // 1000: [float(x) for x in k[1:6]] for k in ks}
    return np.asarray([[t] + v for t, v in sorted(d.items())]) if d else np.zeros((0, 6))


def so_fechadas(a, tf, agora):
    if not len(a):
        return a
    return a[a[:, 0] + SEG[tf] <= agora]


def recente(m, n=JANELA):
    return pd.Series(np.nan_to_num(m).astype(float)).rolling(n, min_periods=1).max().to_numpy() > 0


def componentes(a, btc_up_ult):
    """Valores na última vela fechada: gatilhos (1ª vela do sinal), 'recentes' e filtros, por lado."""
    t, o, h, l, c, v = a.T
    S, _ = V.sinais(o, h, l, c, v)
    at, _ = V.atr_f(h, l, c, 14)
    e200 = V.ema(c, 200)
    um, dm = h - V.prev(h), V.prev(l) - l
    pdm, ndm = np.where((um > dm) & (um > 0), um, 0.0), np.where((dm > um) & (dm > 0), dm, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pdi, ndi = 100 * V.rma(pdm, 14) / at, 100 * V.rma(ndm, 14) / at
        adx = V.rma(100 * abs(pdi - ndi) / np.where(pdi + ndi > 0, pdi + ndi, np.nan), 14)[-1] > 25
        volx = (v / V.prev(V.sma(v, 20)))[-1] > 1.5
    out = {}
    for lado, i in (("a", 0), ("b", 1)):
        gat, comp = {}, {}
        for n, m in S.items():
            m = np.nan_to_num(m[i]).astype(bool)
            gat[n] = bool(m[-1] and not m[-2])
            comp[n] = bool(recente(m)[-1])
        tend = c[-1] > e200[-1] if lado == "a" else c[-1] < e200[-1]
        comp.update({FILTROS[0]: bool(tend), FILTROS[1]: bool(adx), FILTROS[2]: bool(volx),
                     FILTROS[3]: bool(btc_up_ult) if lado == "a" else (not btc_up_ult)})
        out[lado] = (gat, comp)
    return out, float(at[-1]), float(c[-1])


def niveis(a, lado, entrada, atr):
    """Stop 1,5 ATR; takes nos topos (compra) ou fundos (venda) anteriores mais próximos."""
    h, l = a[-300:, 2], a[-300:, 3]
    k = 3
    piv = []
    for i in range(k, len(h) - k):
        if lado == "a" and h[i] == h[i - k:i + k + 1].max():
            piv.append(h[i])
        if lado == "b" and l[i] == l[i - k:i + k + 1].min():
            piv.append(l[i])
    s = 1 if lado == "a" else -1
    dist = sorted({round(s * (p - entrada) / atr, 3) for p in piv if s * (p - entrada) > 0})
    folga = 0.1  # sai um pouco antes da resistência/suporte
    alvos = []
    faixas = [(1.0, 2.0, 1.5), (None, 4.0, 3.0), (None, 8.0, 4.5)]
    ult = 0.0
    for lo, hi, padrao in faixas:
        lo = lo if lo is not None else ult + 0.75
        cand = [d - folga for d in dist if lo <= d - folga <= hi]
        d = cand[0] if cand else max(padrao, lo)
        alvos.append(d)
        ult = d
    takes = [float(entrada + s * d * atr) for d in alvos]
    stop = float(entrada - s * 1.5 * atr)
    return takes, stop, alvos


def casas(p):
    if p <= 0:
        return 4
    return max(0, min(10, 4 - int(math.floor(math.log10(p)))))


def fmt(p, d):
    return f"{p:.{d}f}"


def texto_sinal(x):
    d = x["casas"]
    lado = "LONG💸" if x["lado"] == "a" else "SHORT🔻"
    takes = " ".join(fmt(p, d) for p in x["takes"])
    return (f"{x['nome']}/USDT {lado}\n\nEntry: {fmt(x['entrada'], d)}\n\nTake: {takes}\n\nStop: {fmt(x['stop'], d)}\n\n"
            f"Gráfico {x['tf']} · acerto no teste {x['acerto']:.0f}%" + (f" · {x['n']} combinações confirmaram" if x['n'] > 1 else "") + "\n"
            f"{x['combo']}\nhttps://www.weex.com/pt/futures/{x['nome']}-USDT")


def resultado_r(x, saida=None):
    """R da operação: 1/3 em cada take; stop na entrada depois do Take 1."""
    risco = abs(x["entrada"] - x["stop0"])
    s = 1 if x["lado"] == "a" else -1
    r = sum((s * (p - x["entrada"]) / risco) / 3 for p in x["takes"][:x["tp"]])
    resto = (3 - x["tp"]) / 3
    if saida is not None:
        r += resto * s * (saida - x["entrada"]) / risco
    return round(r - 0.0012 * x["entrada"] / risco, 2)


def acompanhar(wx, cf, send, agora, novos_eventos):
    abertas = cf.get("abertas", [])
    if not abertas:
        return
    def um(x):
        ult = x.get("visto", x["t"])
        lim = min(300, int((agora - ult) / 300) + 2)
        return x, so_fechadas(velas(wx, x["sym"], "5m", lim), "5m", agora)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda x: _seguro(um, x), abertas))
    ficam = []
    for item in res:
        if item is None:
            continue
        x, a = item
        if x is None:
            continue
        s = 1 if x["lado"] == "a" else -1
        fim = None
        for t, o, h, l, c, v in a:
            if t < x.get("visto", x["t"] - x["t"] % 300):
                continue
            pior, melhor = (l, h) if s == 1 else (h, l)
            if s * (pior - x["stop"]) <= 0:  # stop primeiro (conservador)
                fim = ("Stop" if x["tp"] == 0 else f"Stop na entrada depois do Take {x['tp']}", x["stop"])
                break
            while x["tp"] < 3 and s * (melhor - x["takes"][x["tp"]]) >= 0:
                x["tp"] += 1
                if x["tp"] == 1:
                    x["stop"] = x["entrada"]
                if x["tp"] < 3 and not x.get("mudo"):
                    novos_eventos.append(f"✅ {x['nome']}/USDT {'LONG' if s == 1 else 'SHORT'} ({x['tf']}) bateu o Take {x['tp']} "
                                         f"({fmt(x['takes'][x['tp'] - 1], x['casas'])})"
                                         + (" · stop para a entrada" if x["tp"] == 1 else ""))
            if x["tp"] == 3:
                fim = ("Take 3", x["takes"][2])
                break
        if len(a):
            x["visto"] = int(a[-1][0]) + 300
        if fim is None and agora - x["t"] > 48 * SEG[x["tf"]]:
            fim = ("Encerrado por tempo (48 velas)", float(a[-1][4]) if len(a) else x["entrada"])
        if fim:
            x["fim"], x["saida"], x["r"], x["tf_fim"] = fim[0], fim[1], resultado_r(x, fim[1]), agora
            emo = "🏆" if fim[0] == "Take 3" else ("❌" if fim[0] == "Stop" else "⏹")
            if not x.get("mudo"):
                novos_eventos.append(f"{emo} {x['nome']}/USDT {'LONG' if s == 1 else 'SHORT'} ({x['tf']}) encerrado: {fim[0]} · resultado {x['r']:+.2f}R")
            cf.setdefault("fechadas", []).insert(0, x)
        else:
            ficam.append(x)
    cf["abertas"] = ficam
    cf["fechadas"] = cf.get("fechadas", [])[:500]


def _seguro(f, x):
    try:
        return f(x)
    except Exception as e:  # noqa: BLE001
        print("acompanhamento", x.get("sym"), e)
        return (x, np.zeros((0, 6)))


def rodar(st, wx, send, md):
    """Chamado pelo radar.py a cada rodada. Usa st['conf'] para guardar o andamento."""
    combos = carregar_combos()
    cf = st.setdefault("conf", {})
    agora = int(time.time())
    eventos = []
    acompanhar(wx, cf, send, agora, eventos)
    if not combos:
        md.append("\n### Confluência\n\nSem combos.json: rode o teste de confluência primeiro.")
        return
    tfs = sorted({x["tf"] for x in combos}, key=lambda t: SEG[t])
    btc = {}
    vez = []
    for tf in tfs:
        a = so_fechadas(velas(wx, "BTCUSDT", tf), tf, agora)
        if len(a) < 250:
            continue
        ult = int(a[-1][0])
        if ult > cf.setdefault("ult", {}).get(tf, 0):
            fresca = agora - (ult + SEG[tf]) < ATRASO_MAX
            cf["ult"][tf] = ult
            if fresca:
                btc[tf] = (a[:, 0], a[:, 4] > V.ema(a[:, 4], 200))
                vez.append(tf)
    if not vez:
        _eventos(eventos, send)
        md.append(f"\n### Confluência\n\n{len(cf.get('abertas', []))} sinais em andamento · nenhuma vela nova fechada agora.")
        return

    info = wx("exchangeInfo", {})
    syms = [s["symbol"] for s in info.get("symbols", []) if s.get("contractType") == "PERPETUAL"
            and s.get("quoteAsset") == "USDT" and (s.get("baseAsset") or s["symbol"][:-4]) not in STABLES]
    nome = {s["symbol"]: s.get("baseAsset") or s["symbol"][:-4] for s in info.get("symbols", [])}
    tick = wx("ticker/24hr", {})
    if isinstance(tick, dict):
        tick = tick.get("data") or []
    preco = {t["symbol"]: float(t["lastPrice"]) for t in tick if t.get("symbol") in set(syms)}
    syms = [s for s in syms if preco.get(s, 0) > 0]
    abertos = {x["sym"] for x in cf.get("abertas", [])}
    por_tf = {tf: [x for x in combos if x["tf"] == tf] for tf in vez}

    def analisa(arg):
        sym, tf = arg
        a = so_fechadas(velas(wx, sym, tf), tf, agora)
        if len(a) < 300 or int(a[-1][0]) != cf["ult"][tf]:
            return None
        bt, bup = btc[tf]
        j = np.searchsorted(bt, a[-1][0], side="right") - 1
        comp, atr, fech = componentes(a, bool(bup[j]) if j >= 0 else False)
        if not (atr > 0):
            return None
        achou = {"a": [], "b": []}
        for cb in por_tf[tf]:
            gat, cm = comp[cb["lado"]]
            if gat.get(cb["g"]) and all(cm.get(k) for k in cb["k"]):
                achou[cb["lado"]].append(cb)
        if bool(achou["a"]) == bool(achou["b"]):  # nada, ou sinais opostos ao mesmo tempo
            return None
        lado = "a" if achou["a"] else "b"
        lista = sorted(achou[lado], key=lambda x: -min(x["a1i"], x["a1f"]))
        entrada = preco[sym]
        s = 1 if lado == "a" else -1
        if s * (entrada - fech) > 0.5 * atr or s * (entrada - fech) < -1.0 * atr:  # preço já andou demais
            return None
        takes, stop, alvos = niveis(a, lado, entrada, atr)
        return {"sym": sym, "nome": nome.get(sym, sym[:-4]), "tf": tf, "lado": lado, "t": agora, "entrada": entrada,
                "takes": takes, "stop": stop, "stop0": stop, "tp": 0, "casas": casas(entrada), "n": len(lista),
                "acerto": min(lista[0]["a1i"], lista[0]["a1f"]), "combo": lista[0]["c"], "atr": atr,
                "visto": agora - agora % 300}

    tarefas = [(s, tf) for tf in vez for s in syms]
    with ThreadPoolExecutor(12) as ex:
        sinais = [r for r in ex.map(lambda x: _seguro2(analisa, x), tarefas) if r]
    # um sinal por moeda (o de gráfico maior primeiro), e não repete moeda com sinal em andamento
    sinais.sort(key=lambda x: (-x["n"], -x["acerto"], -SEG[x["tf"]]))
    vistos, novos = set(abertos), []
    for x in sinais:
        if x["sym"] not in vistos:
            vistos.add(x["sym"])
            novos.append(x)
    enviados = []
    for x in novos[:MAX_ALERTAS]:
        if send(texto_sinal(x), True):
            enviados.append(x)
    resto = novos[MAX_ALERTAS:]
    if resto:
        grupos = {}
        for x in resto:
            grupos.setdefault((x["lado"], x["tf"]), []).append(x["nome"])
        txt = (f"Outras {len(resto)} moedas deram o mesmo tipo de sinal agora. Quando muitas dão sinal juntas é o mercado "
               "inteiro andando, então entrar em todas é repetir a mesma aposta. Mandei Entry/Take/Stop só das "
               f"{len(enviados)} com mais confirmações; estas ficam só no placar:\n")
        txt += "\n".join(f"{'LONG' if l == 'a' else 'SHORT'} {tf}: " + ", ".join(n) for (l, tf), n in grupos.items())
        send(txt, True)
        for x in resto:
            x["mudo"] = True
        enviados += resto
    cf.setdefault("abertas", []).extend(enviados)
    _eventos(eventos, send)
    md.append(f"\n### Confluência · velas fechadas: {', '.join(vez)}\n\n{len(syms)} criptos conferidas · "
              f"{len(enviados)} sinais novos · {len(cf['abertas'])} em andamento\n")
    for x in enviados:
        md.append(f"- {x['nome']} {'LONG' if x['lado'] == 'a' else 'SHORT'} {x['tf']} · entrada {fmt(x['entrada'], x['casas'])} · "
                  f"{x['n']} combinações · {x['combo']}")


def _seguro2(f, x):
    try:
        return f(x)
    except Exception as e:  # noqa: BLE001
        print("confluência", x, e)
        return None


def _eventos(eventos, send):
    for i in range(0, len(eventos), 30):
        send("\n".join(eventos[i:i + 30]))


def resumo(st):
    """Placar dos sinais de confluência, para o resumo diário."""
    cf = st.get("conf", {})
    f = cf.get("fechadas", [])
    ab = cf.get("abertas", [])
    if not f and not ab:
        return ""
    txt = f"\nSinais de confluência: {len(f)} encerrados, {len(ab)} em andamento (contando os que foram só pelo nome)."
    if f:
        t1 = sum(1 for x in f if x["tp"] >= 1)
        st_ = sum(1 for x in f if x["fim"] == "Stop")
        r = sum(x["r"] for x in f)
        txt += (f"\nBateram o Take 1: {t1} de {len(f)} ({100 * t1 / len(f):.0f}%) · stops cheios: {st_}"
                f"\nResultado somado: {r:+.1f}R (média {r / len(f):+.2f}R por sinal)")
        for tf in ("15m", "1h", "4h", "1d"):
            g = [x for x in f if x["tf"] == tf]
            if g:
                txt += f"\n  {tf}: {len(g)} sinais · Take 1 em {100 * sum(1 for x in g if x['tp'] >= 1) / len(g):.0f}% · {sum(x['r'] for x in g):+.1f}R"
    return txt
