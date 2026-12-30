"""Alertas de ROMPIMENTO DE CUNHA (criptos perpétuas da WEEX) — os únicos alertas de entrada ligados.

Regras originais (v1) — a v2 está em REGRAS abaixo:
  1) Cunha de ALTA (linhas subindo e convergindo) no gráfico de 1h: preço FECHA acima da linha de cima
     -> COMPRA, só com o BTC acima da média de 50 dias (EMA 50 do diário).
     Stop: abaixo do último fundo da cunha. No teste: acerto 26–42% no alvo 2R, +0,13 a +0,40R por operação.
  2) Cunha de BAIXA (linhas descendo e convergindo) no gráfico de 4h: preço FECHA abaixo da linha de baixo
     -> VENDA, só com o BTC abaixo da EMA 50 do diário. Stop: acima do último topo da cunha.
     No teste: acerto 17–35% no alvo 2R, +0,03 a +0,56R por operação (poucas operações, stop largo).
Takes: 1R, 1,5R e 2R (R = distância até o stop). Acompanhamento a cada 5 min (Take 1/2/3 e Stop).
"""
import time

import numpy as np

import alerta_confluencia as AC
import cruzamento as C
import cunha_conf as K
import figuras as F

# Versão 2 (teste com 110 moedas): a venda na cunha de baixa do 4h perdeu em 2 de 4 trimestres -> desligada.
# A compra na cunha de alta do 1h ganhou confluência: vela de força (fecha no terço de cima) no rompimento.
REGRAS = [
    {"tf": "1h", "fig": "Cunha de alta (subindo) · rompe para cima", "lado": "a", "btc_up": True,
     "titulo": "ROMPIMENTO DE CUNHA DE ALTA · 1h",
     "teste": "No teste (12 meses, 110 moedas): altura da cunha 56% · 2R 30% · 3R 19% de acerto"},
]
MAX_ALERTAS = 8


def btc_acima_media(wx, agora):
    d = AC.so_fechadas(AC.velas(wx, "BTCUSDT", "1d", 120), "1d", agora) if "1d" in AC.SEG else None
    if d is None or len(d) < 60:
        d = AC.velas(wx, "BTCUSDT", "1d", 120)
        d = d[d[:, 0] + 86400 <= agora]
    e50 = C.ema(d[:, 4], 50)[-1]
    return float(d[-1, 4]) > e50, float(e50)


def texto(x):
    d = x["casas"]
    lado = "LONG💸" if x["lado"] == "a" else "SHORT🔻"
    takes = " ".join(AC.fmt(p, d) for p in x["takes"])
    nomes = " · ".join(x.get("nomes_takes", []))
    stop_pct = abs(x["entrada"] - x["stop"]) / x["entrada"] * 100
    alav = int(max(1, min(20, 0.8 / (stop_pct / 100))))
    return (f"{'🔺' if x['lado'] == 'a' else '🔻'} {x['titulo']}\n{x['nome']}/USDT {lado}\n\n"
            f"Entry: {AC.fmt(x['entrada'], d)}\n\nTake: {takes}\n" + (f"({nomes})\n" if nomes else "") + f"\nStop: {AC.fmt(x['stop'], d)}\n\n"
            f"Stop a {stop_pct:.1f}% da entrada · com alavancagem acima de {alav}x a liquidação vem antes do stop\n"
            f"BTC {'acima' if x['lado'] == 'a' else 'abaixo'} da média de 50 dias · vela de força no rompimento\n{x['teste']}\n"
            f"https://www.weex.com/pt/futures/{x['nome']}-USDT")


def resumo(st):
    t = AC.resumo({"conf": st.get("cunha", {})})
    return t.replace("Sinais de confluência", "Alertas de cunha") if t else ""


def rodar(st, wx, send, md):
    cf = st.setdefault("cunha", {})
    agora = int(time.time())
    if not cf.get("avisado"):
        if send("Alertas de entrada trocados: agora só ROMPIMENTO DE CUNHA.\n"
                "• Cunha de alta no 1h, rompendo para cima → compra (só com BTC acima da média de 50 dias)\n"
                "• Cunha de baixa no 4h, rompendo para baixo → venda (só com BTC abaixo da média de 50 dias)\n"
                "Takes em 1R, 1,5R e 2R; stop no último fundo/topo da cunha. Acerto esperado baixo (≈25–40%) "
                "e ganho de 2R quando acerta — haverá sequências de stops. Teste sem dinheiro primeiro.", True):
            cf["avisado"] = True
    if not cf.get("avisado2"):
        if send("Alertas de cunha ajustados depois do teste com 110 moedas (12 meses):\n"
                "• Fica só a COMPRA no rompimento para cima da cunha de alta no 1h, com BTC acima da média de 50 dias "
                "e vela de força (fecha no terço de cima).\n"
                "• A VENDA na cunha de baixa do 4h foi desligada: perdeu em 2 dos 4 trimestres.\n"
                "• Takes: altura da cunha (acerto 56% no teste), 2R (30%) e 3R (19%).\n"
                "Com o BTC abaixo da média de 50 dias, não sai alerta — é de propósito.", True):
            cf["avisado2"] = True
    eventos = []
    AC.acompanhar(wx, cf, send, agora, eventos)
    vez = []
    for tf in sorted({r["tf"] for r in REGRAS}):
        b = AC.so_fechadas(AC.velas(wx, "BTCUSDT", tf, 50), tf, agora)
        if not len(b):
            continue
        ult = int(b[-1][0])
        if ult > cf.setdefault("ult", {}).get(tf, 0):
            cf["ult"][tf] = ult
            if agora - (ult + AC.SEG[tf]) < AC.ATRASO_MAX:
                vez.append(tf)
    if not vez:
        AC._eventos(eventos, send)
        md.append(f"\n### Cunhas\n\n{len(cf.get('abertas', []))} sinais em andamento · nenhuma vela nova de 1h/4h agora.")
        return
    up, e50 = btc_acima_media(wx, agora)
    regras = [r for r in REGRAS if r["tf"] in vez and r["btc_up"] == up]
    if not regras:
        AC._eventos(eventos, send)
        md.append(f"\n### Cunhas\n\nVela nova em {', '.join(vez)}, mas o filtro do BTC ({'acima' if up else 'abaixo'} da média de 50 dias) "
                  f"não libera a regra desse gráfico.")
        return
    info = wx("exchangeInfo", {})
    syms = [s["symbol"] for s in info.get("symbols", []) if s.get("contractType") == "PERPETUAL"
            and s.get("quoteAsset") == "USDT" and (s.get("baseAsset") or s["symbol"][:-4]) not in AC.STABLES]
    nome = {s["symbol"]: s.get("baseAsset") or s["symbol"][:-4] for s in info.get("symbols", [])}
    tick = wx("ticker/24hr", {})
    if isinstance(tick, dict):
        tick = tick.get("data") or []
    preco = {t["symbol"]: float(t["lastPrice"]) for t in tick}
    syms = [s for s in syms if preco.get(s, 0) > 0]
    abertos = {x["sym"] for x in cf.get("abertas", [])}
    K.HZ = -2          # no ao vivo, a última vela fechada também conta

    def analisa(arg):
        sym, r = arg
        a_ = AC.so_fechadas(AC.velas(wx, sym, r["tf"], 600), r["tf"], agora)
        if len(a_) < 320 or int(a_[-1][0]) != cf["ult"][r["tf"]]:
            return None
        t, o, h, l, c, v = a_.T
        atr = C.atr(h, l, c)
        ult = len(c) - 1
        if h[ult] <= l[ult]:
            return None
        forca = (c[ult] - l[ult]) / (h[ult] - l[ult])
        if (forca <= 0.67) if r["lado"] == "a" else (forca >= 0.33):     # vela de força
            return None
        ops = K.cunhas(h, l, c, atr)
        for (lado, i, ent, stp, lin, alt, dur, nm) in ops:
            if i == ult and lado == r["lado"] and nm == r["fig"]:
                s = 1 if lado == "a" else -1
                entrada = preco[sym]
                if s * (entrada - c[ult]) > 0.5 * atr[ult] or s * (entrada - stp) <= 0:
                    return None
                dist = s * (entrada - stp)
                if not (0.2 * atr[ult] <= dist <= 6 * atr[ult]):
                    return None
                alvo_alt = float(c[ult] + s * alt)
                cand = [(float(entrada + s * 2 * dist), "2R"), (float(entrada + s * 3 * dist), "3R")]
                if s * (alvo_alt - entrada) > 0.5 * dist:
                    cand.append((alvo_alt, "altura da cunha"))
                else:
                    cand.append((float(entrada + s * dist), "1R"))
                cand.sort(key=lambda z: s * z[0])
                takes = [z[0] for z in cand]
                return {"sym": sym, "nome": nome.get(sym, sym[:-4]), "tf": r["tf"], "lado": lado, "t": agora,
                        "entrada": entrada, "takes": takes, "stop": float(stp), "stop0": float(stp), "tp": 0,
                        "casas": AC.casas(entrada), "titulo": r["titulo"], "teste": r["teste"], "nomes_takes": [z[1] for z in cand],
                        "visto": agora - agora % 300, "n": 1, "acerto": 0, "combo": r["fig"]}
        return None

    from concurrent.futures import ThreadPoolExecutor
    tarefas = [(s, r) for r in regras for s in syms if s not in abertos]
    with ThreadPoolExecutor(12) as ex:
        sinais = [x for x in ex.map(lambda q: AC._seguro2(analisa, q), tarefas) if x]
    sinais.sort(key=lambda x: abs(x["entrada"] - x["stop"]) / x["entrada"])   # stop mais curto primeiro
    vistos, novos = set(), []
    for x in sinais:
        if x["sym"] not in vistos:
            vistos.add(x["sym"])
            novos.append(x)
    enviados = []
    for x in novos[:MAX_ALERTAS]:
        if send(texto(x), True):
            enviados.append(x)
    resto = novos[MAX_ALERTAS:]
    if resto:
        send(f"Mais {len(resto)} rompimentos de cunha agora (mercado andando junto, ficam só no placar): "
             + ", ".join(f"{x['nome']} {'LONG' if x['lado'] == 'a' else 'SHORT'}" for x in resto), True)
        for x in resto:
            x["mudo"] = True
        enviados += resto
    cf.setdefault("abertas", []).extend(enviados)
    AC._eventos(eventos, send)
    md.append(f"\n### Cunhas · velas fechadas: {', '.join(vez)} · BTC {'acima' if up else 'abaixo'} da EMA 50 do diário ({e50:.0f})\n\n"
              f"{len(syms)} criptos conferidas · {len(enviados)} sinais novos · {len(cf['abertas'])} em andamento\n")
    for x in enviados:
        md.append(f"- {x['nome']} {'LONG' if x['lado'] == 'a' else 'SHORT'} {x['tf']} · entrada {AC.fmt(x['entrada'], x['casas'])} · "
                  f"stop {AC.fmt(x['stop'], x['casas'])}")
