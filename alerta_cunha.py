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
import pullback as PB

# Versão 3:
# - Mercado em ALTA (BTC acima da EMA 50 do diário): compra no rompimento para cima da cunha de alta no 1h + vela de força.
# - Mercado em BAIXA (BTC abaixo da EMA 50 do diário): as 2 vendas mais certeiras do teste de 18 meses com BTC em baixa:
#     A) Triângulo simétrico no 4h: preço encosta na linha de cima e fecha abaixo dela, com ADX > 25 -> venda.
#        Stop 0,5 ATR acima da linha. Take 1 (1R) acertou 64% (61/68/64% nos 3 semestres) · acaso 56%.
#     B) Repique até 61,8% de Fibonacci no 4h: depois de uma queda de 3+ ATR o preço sobe até 61,8% e a vela fecha
#        abaixo dele, com preço abaixo da EMA 200 do 4h e MACD negativo -> venda. Stop acima do topo onde a queda começou.
#        Take 1 (1R) 58% · 2R 35% · 3R 20% · acaso 50% / 29% / 14%.
REGRAS = [
    {"id": "cunha", "tf": "1h", "fam": "cunha", "fig": "Cunha de alta (subindo) · rompe para cima", "lado": "a", "btc_up": True,
     "titulo": "ROMPIMENTO DE CUNHA DE ALTA · 1h", "conf": "BTC acima da média de 50 dias · vela de força no rompimento",
     "teste": "No teste (12 meses, 110 moedas): altura da cunha 56% · 2R 30% · 3R 19% de acerto"},
    {"id": "triangulo", "tf": "4h", "fam": "figuras", "fig": "Triângulo simétrico · toque na linha", "lado": "b", "btc_up": False,
     "titulo": "VENDA NO TOPO DO TRIÂNGULO SIMÉTRICO · 4h", "conf": "BTC abaixo da média de 50 dias · ADX acima de 25",
     "teste": "No teste (18 meses, BTC em baixa): Take 1 acertou 64% (61–68% por semestre)", "rs": (1.0, 1.5, 2.0)},
    {"id": "fibo", "tf": "4h", "fam": "fib", "fig": "Fibonacci 61,8% · vela fecha a favor", "stn": "abaixo do fundo do impulso",
     "lado": "b", "btc_up": False,
     "titulo": "VENDA NO REPIQUE DE 61,8% (FIBONACCI) · 4h", "conf": "BTC abaixo da média de 50 dias · abaixo da EMA 200 do 4h · MACD negativo",
     "teste": "No teste (18 meses, BTC em baixa): Take 1 58% · Take 2 35% · Take 3 20%", "rs": (1.0, 2.0, 3.0)},
]
# Mais 2 vendas para o BTC em baixa (teste de 18 meses com BTC abaixo da EMA 50 do diário):
REGRAS += [
    {"id": "cunha_baixo", "tf": "4h", "fam": "cunha_baixo", "fig": "Cunha de alta (subindo) · rompe para baixo", "lado": "b",
     "btc_up": False, "titulo": "CUNHA DE ALTA ROMPENDO PARA BAIXO · 4h",
     "conf": "BTC abaixo da média de 50 dias · moeda abaixo da média de 50 dias · MACD negativo",
     "teste": "No teste (18 meses, BTC em baixa): Take 1 acertou 65% (58–73% por semestre)", "rs": (1.0, 1.5, 2.0)},
    {"id": "bandeira_baixa", "tf": "4h", "fam": "bandeira", "fig": "Bandeira de baixa · toque no 38,2% e fecha a favor", "lado": "b",
     "btc_up": False, "titulo": "BANDEIRA DE BAIXA · REPIQUE NO 38,2% · 4h",
     "conf": "BTC abaixo da média de 50 dias · moeda abaixo da média de 50 dias · MACD negativo",
     "teste": "No teste (18 meses, BTC em baixa): Take 1 57% (56–57% por período) · Take 3 29%", "rs": (1.0, 2.0, 3.0)},
]
# 2 compras para o BTC em ALTA (teste de 18 meses só com BTC acima da EMA 50 do diário; 163 firmes × 90 por sorte):
REGRAS += [
    {"id": "tri_asc_compra", "tf": "1h", "fam": "figuras", "fig": "Triângulo ascendente · toque na linha", "lado": "a",
     "btc_up": True, "filtros": ("rsi55", "forca"), "alvo_tec": "linha de cima", "rs": (1.5, 2.0),
     "titulo": "COMPRA NO SUPORTE DO TRIÂNGULO ASCENDENTE · 1h",
     "conf": "BTC acima da média de 50 dias · RSI acima de 55 · vela de força no toque",
     "teste": "No teste (18 meses, BTC em alta): linha de cima 61% (sorteio 33%) · 2R 42% (sorteio 29%)"},
    {"id": "tri_desc_romp", "tf": "4h", "fam": "figuras", "fig": "Triângulo descendente · rompimento", "lado": "a",
     "btc_up": True, "filtros": ("adx25",), "rs": (1.0, 1.5, 2.0),
     "titulo": "TRIÂNGULO DESCENDENTE ROMPENDO PARA CIMA · 4h",
     "conf": "BTC acima da média de 50 dias · ADX acima de 25",
     "teste": "No teste (18 meses, BTC em alta): Take 1 62% (53–71% por semestre; sorteio 47%) · poucas operações"},
]
# Experimentais (pedido do Edson; no teste geral a exaustão empatou com o acaso — estas são as 2 melhores versões):
REGRAS += [
    {"id": "exaustao_venda", "tf": "1h", "fam": "exaustao", "fig": "Exaustão · venda depois do pavio (1h)", "lado": "b",
     "btc_up": None, "titulo": "EXAUSTÃO NO TOPO · 1h · EXPERIMENTAL",
     "conf": "Pavio grande no topo depois de subida forte · vela seguinte não passou o pavio e fechou vermelha, perto da mínima",
     "teste": "No teste (18 meses): correção de 38,2% em 67% das vezes (sorteio 60%) · ganho médio pequeno"},
    {"id": "exaustao_compra", "tf": "4h", "fam": "exaustao", "fig": "Exaustão · compra depois do pavio (4h)", "lado": "a",
     "btc_up": None, "titulo": "EXAUSTÃO NO FUNDO (QUEDA DE 15%+) · 4h · EXPERIMENTAL",
     "conf": "Queda de 15%+ com pavio grande embaixo · vela seguinte não perdeu o pavio e fechou acima do corpo",
     "teste": "No teste (18 meses): 1,5R 43% · 2R 30% · 3R 16% (sorteio 26% / 21% / 10%)", "rs": (1.5, 2.0, 3.0)},
]
F.HZ = -2          # no ao vivo, a última vela fechada também conta (as séries ganham 2 velas de enchimento no fim)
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
            f"{x.get('conf', '')}\n{x['teste']}\n"
            f"https://www.weex.com/pt/futures/{x['nome']}-USDT")


def fib_ultima(h, l, c, a, s, ult):
    """Mesma regra de figuras.fibonacci ('vela fecha a favor', stop além do início do impulso), só para a última vela.
    Venda (s=-1): queda de 3+ ATR de um topo até um fundo (pivôs, até 60 velas); o preço volta até 61,8% sem fazer
    novo fundo e a vela fecha abaixo do 61,8% -> venda; stop 0,1 ATR acima do topo onde a queda começou."""
    pa, pb = (F.pivos(l, 3, False), F.pivos(h, 3, True)) if s == 1 else (F.pivos(h, 3, True), F.pivos(l, 3, False))
    ext_a = l if s == 1 else h
    ext_b = h if s == 1 else l
    for tb in pb[::-1]:
        if tb + 3 > ult:
            continue
        if ult - (tb + 3) >= 37:
            break
        ant = pa[pa < tb]
        if not len(ant):
            continue
        ta = ant[-1]
        A_, B_ = ext_a[ta], ext_b[tb]
        imp = s * (B_ - A_)
        if not np.isfinite(a[tb]) or imp < 3 * a[tb] or tb - ta > 60:
            continue
        n618 = B_ - s * 0.618 * imp
        for j in range(tb + 3, min(ult + 1, tb + 40)):
            if s * ((h[j] if s == 1 else l[j]) - B_) > 0:
                break
            if (l[j] <= n618) if s == 1 else (h[j] >= n618):
                if j == ult and s * (c[j] - n618) > 0:
                    return float(A_ - s * 0.1 * a[j])
                break
    return None


def bandeira_ultima(h, l, c, a, s, ult):
    """Mesma regra de exaustao.bandeira, entrada 'toque no 38,2% e fecha a favor', stop além do 50%, só na última vela.
    Venda (s=-1): queda de 4+ ATR em até 20 velas (pivôs); repique sem passar o fundo nem 50%; a vela encosta no 38,2%
    e fecha abaixo dele (primeiro toque) -> venda; stop 0,1 ATR além do 50%."""
    pa = F.pivos(l, 3, False) if s == 1 else F.pivos(h, 3, True)
    pb = F.pivos(h, 3, True) if s == 1 else F.pivos(l, 3, False)
    A = l if s == 1 else h
    B = h if s == 1 else l
    for tb in pb[::-1]:
        if tb + 3 > ult:
            continue
        if ult - tb > 25:
            break
        ant = pa[pa < tb]
        if not len(ant):
            continue
        ta = ant[-1]
        at = a[tb]
        pole = s * (B[tb] - A[ta])
        if not np.isfinite(at) or pole < 4 * at or tb - ta > 20:
            continue
        lv = {r: B[tb] - s * r * pole for r in (0.236, 0.382, 0.5, 0.618)}
        fundo = B[tb]
        for j in range(tb + 1, ult + 1):
            if s * (B[j] - B[tb]) > 0:
                break
            pior = l[j] if s == 1 else h[j]
            if j >= tb + 3:
                ret_antes = s * (B[tb] - fundo) / pole
                if ret_antes < 0.5 and s * (pior - lv[0.382]) <= 0 and s * (pior - lv[0.5]) > 0 \
                        and s * (c[j] - lv[0.382]) > 0:
                    if j == ult:
                        return float(lv[0.5] - s * 0.1 * a[j])
                    break                      # já houve o primeiro toque antes
            fundo = min(fundo, l[j]) if s == 1 else max(fundo, h[j])
            if s * (fundo - lv[0.5]) < 0:
                break
    return None


def exaustao_ultima(o, h, l, c, a, s, ult):
    """Mesma regra de exaustao.exaustao: vela do clímax = penúltima fechada (i), confirmação = última (j).
    Devolve (stop, alvo de 38,2%, posição do fechamento de j na vela, tamanho do movimento em %, corpo do clímax)."""
    k = 12
    i, j = ult - 1, ult
    if i - 1 - k < 0:
        return None
    at = a[i]
    if not np.isfinite(at) or h[i] <= l[i] or h[j] <= l[j]:
        return None
    ext = h if s == -1 else l
    mov = -s * (c[i - 1] - c[i - 1 - k])
    if mov < 2.5 * at:
        return None
    janela = ext[i - k:i + 1]
    if (s == -1 and h[i] < janela.max()) or (s == 1 and l[i] > janela.min()):
        return None
    pav = (h[i] - max(o[i], c[i])) if s == -1 else (min(o[i], c[i]) - l[i])
    if pav < 0.5 * (h[i] - l[i]) or pav < 0.8 * at:
        return None
    if (s == -1 and h[j] >= h[i]) or (s == 1 and l[j] <= l[i]):
        return None
    ini = (l if s == -1 else h)[i - k:i + 1]
    inicio = ini.min() if s == -1 else ini.max()
    base = c[i - 1 - k]
    pump = -s * (ext[i] - base) / base if base > 0 else 0
    corpo = min(o[i], c[i]) if s == -1 else max(o[i], c[i])
    forca = (c[j] - l[j]) / (h[j] - l[j])
    return (float(ext[i] - s * 0.1 * at), float(ext[i] + s * 0.382 * abs(ext[i] - inicio)), forca, pump, corpo)


def resumo(st):
    cf = st.get("cunha", {})
    f, ab = cf.get("fechadas", []), cf.get("abertas", [])
    if not f and not ab:
        return ""
    txt = f"\nAlertas de entrada: {len(f)} encerrados, {len(ab)} em andamento."
    for r in REGRAS:
        g = [x for x in f if x.get("combo") == r["fig"]]
        if g:
            t1 = sum(1 for x in g if x["tp"] >= 1)
            txt += (f"\n  {r['titulo'].title()}: {len(g)} sinais · Take 1 em {100 * t1 / len(g):.0f}% · "
                    f"{sum(x['r'] for x in g):+.1f}R")
    return txt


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
    if not cf.get("avisado3"):
        if send("Novos alertas para o MERCADO EM BAIXA (BTC abaixo da média de 50 dias), os 2 mais certeiros do teste de 18 meses:\n"
                "• Venda no topo do triângulo simétrico (4h), com ADX acima de 25 — Take 1 acertou 64%.\n"
                "• Venda no repique de 61,8% de Fibonacci (4h), abaixo da EMA 200 e com MACD negativo — Take 1 58%, Take 3 20%.\n"
                "Com o BTC acima da média de 50 dias continua valendo a compra na cunha de alta (1h). "
                "Os alertas de 4h saem quando a vela fecha: 21h, 01h, 05h, 09h, 13h e 17h.", True):
            cf["avisado3"] = True
    if not cf.get("avisado5"):
        if send("Mais 2 alertas de VENDA para o BTC em baixa (4h), do teste de 18 meses:\n"
                "• Cunha de alta rompendo para baixo, com a moeda abaixo da média de 50 dias e MACD negativo — Take 1 acertou 65%.\n"
                "• Bandeira de baixa: depois de uma queda forte, repique até 38,2% de Fibonacci e a vela fecha abaixo — "
                "Take 1 57% (bem estável), Take 3 29%.\n"
                "Agora são 4 vendas no 4h com o BTC em baixa. Se o mercado todo cair junto, chegam até 8 alertas por vez.", True):
            cf["avisado5"] = True
    if not cf.get("avisado6"):
        if send("Teste com o BTC em ALTA pronto (18 meses, 81 moedas): aqui as estratégias ganharam do sorteio com folga "
                "(163 combinações firmes contra 90 por sorte). Entram 2 COMPRAS, que só valem com o BTC acima da média de 50 dias:\n"
                "• Triângulo ascendente (1h): toque no suporte com RSI acima de 55 e vela de força — alvo na linha de cima acertou 61% (sorteio 33%).\n"
                "• Triângulo descendente (4h) rompendo para cima com ADX acima de 25 — Take 1 62% (sorteio 47%), poucas operações e stop largo.\n"
                "A compra na cunha de alta (1h) continua. Com o BTC em baixa, como hoje, essas compras ficam paradas.", True):
            cf["avisado6"] = True
    if not cf.get("avisado4"):
        if send("Alertas de EXAUSTÃO ligados em modo EXPERIMENTAL (valem com o BTC em alta ou em baixa):\n"
                "• Venda no 1h: pavio grande no topo depois de subida forte; a vela seguinte não passa o pavio e fecha vermelha "
                "perto da mínima. Alvo principal: correção de 38,2% (acertou 67% no teste, mas o sorteio acertou 60%).\n"
                "• Compra no 4h: queda de 15%+ com pavio grande embaixo; a vela seguinte fecha acima do corpo. "
                "Takes 1,5R / 2R / 3R (43% / 30% / 16% no teste).\n"
                "Atenção: no teste geral a exaustão empatou com o acaso. Use valor mínimo e acompanhe o placar no resumo das 9h.", True):
            cf["avisado4"] = True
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
    regras = [r for r in REGRAS if r["tf"] in vez and (r["btc_up"] is None or r["btc_up"] == up)]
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
        if h[ult] <= l[ult] or not np.isfinite(atr[ult]):
            return None
        s = 1 if r["lado"] == "a" else -1
        entrada = preco[sym]
        if s * (entrada - c[ult]) > 0.5 * atr[ult]:          # já andou demais desde o fechamento
            return None
        if r["fam"] in ("cunha_baixo", "bandeira"):
            e50d, _ = PB.diario(t, o, c)
            macd = C.ema(c, 12) - C.ema(c, 26)
            mh = macd - C.ema(macd, 9)
            if not (np.isfinite(e50d[ult]) and s * (c[ult] - e50d[ult]) > 0 and s * mh[ult] > 0):
                return None
            stp = None
            if r["fam"] == "cunha_baixo":
                for (lado, i, ent, sf, lin, alt, dur, nm) in K.cunhas(h, l, c, atr):
                    if i == ult and lado == r["lado"] and nm == r["fig"]:
                        stp = float(lin - s * 0.5 * atr[ult])
            else:
                stp = bandeira_ultima(h, l, c, atr, s, ult)
            if stp is None:
                return None
            alvo_alt = None
        elif r["fam"] == "exaustao":
            ach = exaustao_ultima(o, h, l, c, atr, s, ult)
            if ach is None:
                return None
            stp, alvo_alt, forca, pump, corpo = ach
            if s == -1 and not (c[ult] < o[ult] and forca < 0.33):           # vermelha e fechou perto da mínima
                return None
            if s == 1 and not (pump >= 0.15 and c[ult] > corpo):              # queda de 15%+ e fechou acima do corpo
                return None
        elif r["fam"] == "cunha":
            forca = (c[ult] - l[ult]) / (h[ult] - l[ult])
            if forca <= 0.67:                                 # vela de força
                return None
            achou = None
            for (lado, i, ent, stp, lin, alt, dur, nm) in K.cunhas(h, l, c, atr):
                if i == ult and lado == r["lado"] and nm == r["fig"]:
                    achou = (stp, float(c[ult] + s * alt))
            if not achou:
                return None
            stp, alvo_alt = achou
        else:
            # 2 velas de enchimento no fim, para o detector olhar até a última vela fechada
            o2, h2, l2, c2 = (np.r_[x, c[-1], c[-1]] for x in (o, h, l, c))
            a2 = np.r_[atr, atr[-1], atr[-1]]
            achou = alvo_fig = None
            if r["fam"] == "figuras":
                fs = r.get("filtros", ("adx25",))
                if "adx25" in fs and not K.adx(h, l, c)[ult] > 25:
                    return None
                if "rsi55" in fs and not s * (F.rsi(c)[ult] - 50) > 5:
                    return None
                forca_v = (c[ult] - l[ult]) / (h[ult] - l[ult])
                if "forca" in fs and not (forca_v > 0.67 if s == 1 else forca_v < 0.33):
                    return None
                for (lado, i, ent, stp, tg, nm, stn, rz) in F.figuras(o2, h2, l2, c2, a2, F.rsi(c2)):
                    if i == ult and lado == r["lado"] and nm == r["fig"]:
                        achou = stp
                        alvo_fig = tg
            else:
                macd = C.ema(c, 12) - C.ema(c, 26)
                mh = macd - C.ema(macd, 9)
                e200 = C.ema(c, 200)
                if not (s * (c[ult] - e200[ult]) > 0 and s * mh[ult] > 0):
                    return None
                achou = fib_ultima(h, l, c, atr, s, ult)
            if achou is None:
                return None
            stp, alvo_alt = achou, (alvo_fig if r.get("alvo_tec") else None)
        if s * (entrada - stp) <= 0:
            return None
        dist = s * (entrada - stp)
        if not (0.2 * atr[ult] <= dist <= 6 * atr[ult]):
            return None
        if r.get("alvo_tec") and alvo_alt is not None:
            cand = [(float(entrada + s * k * dist), f"{k:g}R") for k in r["rs"]]
            if s * (alvo_alt - entrada) > 0.5 * dist:
                cand.append((float(alvo_alt), r["alvo_tec"]))
            else:
                cand.append((float(entrada + s * dist), "1R"))
            cand.sort(key=lambda z: s * z[0])
        elif r["fam"] == "exaustao" and s == -1:
            cand = [(float(entrada + s * 1.5 * dist), "1,5R"), (float(entrada + s * 2 * dist), "2R")]
            if s * (alvo_alt - entrada) > 0.5 * dist:
                cand.append((alvo_alt, "correção de 38,2%"))
            else:
                cand.append((float(entrada + s * dist), "1R"))
            cand.sort(key=lambda z: s * z[0])
        elif r["fam"] == "cunha":
            cand = [(float(entrada + s * 2 * dist), "2R"), (float(entrada + s * 3 * dist), "3R")]
            if s * (alvo_alt - entrada) > 0.5 * dist:
                cand.append((alvo_alt, "altura da cunha"))
            else:
                cand.append((float(entrada + s * dist), "1R"))
            cand.sort(key=lambda z: s * z[0])
        else:
            cand = [(float(entrada + s * k * dist), f"{k:g}R") for k in r["rs"]]
        return {"sym": sym, "nome": nome.get(sym, sym[:-4]), "tf": r["tf"], "lado": r["lado"], "t": agora,
                "entrada": entrada, "takes": [z[0] for z in cand], "stop": float(stp), "stop0": float(stp), "tp": 0,
                "casas": AC.casas(entrada), "titulo": r["titulo"], "teste": r["teste"], "conf": r["conf"],
                "nomes_takes": [z[1] for z in cand], "visto": agora - agora % 300, "n": 1, "acerto": 0, "combo": r["fig"]}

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
        send(f"Mais {len(resto)} sinais agora (mercado andando junto, ficam só no placar): "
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
