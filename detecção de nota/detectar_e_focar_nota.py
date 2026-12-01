#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
detectar_e_focar_nota.py
========================

Módulo autônomo (apenas PDS clássico: numpy, scipy, matplotlib, json, csv)
para rastrear a NOTA PRINCIPAL de uma música quadro a quadro, isolar essa nota
por uma máscara harmônica dinâmica e entregar a sequência de notas pronta para
os slides.

O que ele corrige em relação à detecção anterior
------------------------------------------------
* O pico bruto/harmônico podia "travar" no primeiro bin da banda (250 Hz no
  sax, 200 Hz no guzheng) porque o vazamento de graves virava máximo na borda.
  Agora só vale **máximo local estrito**, ignorando 2 bins de cada borda; se o
  maior valor estiver colado na borda, o quadro é silêncio.
* A janela de 256 ms borrava notas rápidas. ``n_win`` e ``n_fft`` agora são
  separados (zero-padding): dá para usar janela curta mantendo Δf ≈ 3,91 Hz.
* O pedal/ressonância fazia uma nota antiga roubar a nova. A **ênfase de
  ataque** (|Z| + β·Δ+, com atraso de 2 quadros) e o anti-subharmônico
  reforçado favorecem a nota recém-tocada.
* Gravações fora de 440 Hz: o **A4 efetivo** é estimado pela mediana circular
  dos desvios por nota, e o relatório mostra o desvio vs 440 e o calibrado.

Pipeline
--------
1. STFT Hann com ``n_win``, ``n_fft`` e ``hop`` configuráveis (zero-padding).
2. HPSS leve por mediana 2D (tempo x frequência) -> espectro harmônico.
3. Soma harmônica + ênfase de ataque + penalização anti-subharmônico
   (fundamental fraca e/ou ataque em 2f muito maior) + refino parabólico.
4. Rejeição de travamento na borda: máximo local estrito, sem os 2 primeiros
   e os 2 últimos bins da grade.
4b. Rastreamento contínuo opcional (``--penalidade-salto``): programação
   dinâmica sobre a saliência normalizada em dB, penalizando saltos grandes em
   semitons entre quadros ativos consecutivos. Desligado por padrão; ativado no
   preset do guzheng para não pular entre melodia e acompanhamento.
5. Limiar adaptativo + gate opcional melodia/graves (``--razao-banda-grave-db``).
6. Mediana temporal, segmentação que **nunca atravessa quadros inválidos**.
7. Calibração automática do A4 (``--calibrar-afinacao``; ``--a4-fixo`` desliga).
8. Máscara dinâmica M_nota(t, f) com lobos gaussianos em h*f0(t), aplicada na
   STFT complexa original (fase preservada) + ISTFT.

Presets (``--perfil auto``)
---------------------------
* ``fur_elise_piano``: 5–15 s, 255–750 Hz, n_win=2048/hop=256, β=2,5, 3 harm.
* ``pink_panther_sax``: 24–34 s, 255–900 Hz, limiar -18 dB, gate -3 dB.
* ``mo_li_hua_guzheng``: janela melódica automática de 15 s, 380–920 Hz,
  β=1,0, continuidade DP com penalidade de salto 0,45.
* ``dizi_flute_chinese``: 6–16 s, 400–2000 Hz, sem ênfase de ataque.

Saídas (em ``detecção de nota/<nome_musica>/``)
----------------------------------------------
::

    01_original.wav                  trecho analisado
    02_nota_isolada.wav              apenas a nota principal e harmônicos
    03_nota_em_foco.wav              nota em 0 dB + fundo a -18 dB
    04_notas_detectadas_sintese.wav  senoide + 2º harmônico (attack/release 15 ms)
    05_verificacao_estereo.wav       L = original, R = melodia sintetizada
    sequencia_notas.txt              relatório legível
    sequencia_notas.csv              tabela para planilha
    notas_detectadas.json            dados prontos para os slides HTML
    painel_deteccao.png              espectrogramas + piano-roll (300 dpi)

Uso
---
::

    # as 4 músicas calibradas (presets automáticos por música)
    python "detectar_e_focar_nota.py" --musicas dizi_flute_chinese ^
        pink_panther_sax fur_elise_piano mo_li_hua_guzheng

    # forçar o perfil de piano em outra faixa
    python "detectar_e_focar_nota.py" --musicas fur_elise_piano --perfil piano

    # desligar a calibração e usar A4 = 440
    python "detectar_e_focar_nota.py" --musicas dizi_flute_chinese --a4-fixo 440

    # incluir o B3 do tema Pink Panther (o preset de 255 Hz o deixa fora)
    python "detectar_e_focar_nota.py" --musicas pink_panther_sax --fmin 240

    # um arquivo qualquer
    python "detectar_e_focar_nota.py" --arquivo audios_teste/fur_elise_piano.wav ^
        --inicio 5 --fim 15 --fmin 255 --fmax 750

No Windows, com o virtualenv do projeto::

    .venv\\Scripts\\python.exe "detecção de nota\\detectar_e_focar_nota.py"

Dependências: numpy, scipy, matplotlib (nenhum pacote de áudio neural).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import median_filter

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
DIR_MODULO = Path(__file__).resolve().parent
DIR_AUDIOS = RAIZ / "audios_teste"
ARQ_CATALOGO = DIR_AUDIOS / "catalogo_musicas.json"

FS = 16000
N_FFT = 4096
HOP = 512
OVERLAP = N_FFT - HOP
JANELA = "hann"

# HPSS "leve": mediana no tempo (harmônico) e na frequência (percussivo).
KERNEL_T = 9
KERNEL_F = 17
POTENCIA_HPSS = 2.0

# Soma harmônica.
N_HARMONICOS = 5
ALPHA_HARMONICO = 0.75
RESOLUCAO_CENTS = 10.0
PENALIDADE_SUBHARMONICO = 0.20
RAZAO_SUBHARMONICO = 0.15

LIMIAR_DB = -28.0
MEDIANA_QUADROS = 5
DURACAO_MINIMA_NOTA = 0.12
A4_HZ = 440.0

#: Perfil padrão: preserva o comportamento clássico (dizi etc.).
PERFIL_PADRAO = {
    "nome": "padrao",
    "inicio": None,
    "fim": None,
    "f_min": None,
    "f_max": None,
    "n_win": N_FFT,
    "n_fft": N_FFT,
    "hop": HOP,
    "kernel_t": KERNEL_T,
    "kernel_f": KERNEL_F,
    "n_harmonicos": N_HARMONICOS,
    "alpha": ALPHA_HARMONICO,
    "peso_ataque": 0.0,
    "razao_sub": RAZAO_SUBHARMONICO,
    "penalidade_sub": PENALIDADE_SUBHARMONICO,
    "ataque_ratio": 1.5,
    "voz_superior_db": None,
    "mediana_quadros": MEDIANA_QUADROS,
    "duracao_minima": DURACAO_MINIMA_NOTA,
    "limiar_db": LIMIAR_DB,
    "razao_banda_grave_db": None,
    "penalidade_salto": 0.0,
    "auto_trecho_melodico": False,
    "auto_trecho_janela": 10.0,
    "auto_trecho_passo": 0.5,
    "auto_trecho_inicio_min": 10.0,
    "auto_trecho_inicio_max": 38.0,
    "calibrar_afinacao": True,
    "a4_fixo": None,
}

#: Piano melódico (Für Elise): janela curta com zero-padding, banda estrita da
#: mão direita, ênfase de ataque, voz superior e anti-subharmônico reforçado.
PERFIL_PIANO = {
    **PERFIL_PADRAO,
    "nome": "piano",
    "inicio": 5.0,
    "fim": 15.0,
    "f_min": 255.0,
    "f_max": 750.0,
    "n_win": 2048,
    "n_fft": 4096,
    "hop": 256,
    "kernel_t": 5,
    "kernel_f": 17,
    "n_harmonicos": 3,
    "alpha": 0.65,
    "peso_ataque": 2.5,
    "razao_sub": 0.35,
    "ataque_ratio": 1.5,
    "voz_superior_db": 3.0,
    "mediana_quadros": 3,
    "duracao_minima": 0.08,
    "limiar_db": -28.0,
}

#: Sax (Pink Panther): banda C4–A5, limiar firme e gate contra o contrabaixo.
PERFIL_PINK = {
    **PERFIL_PADRAO,
    "nome": "pink_panther",
    "inicio": 24.0,
    "fim": 34.0,
    "f_min": 255.0,
    "f_max": 900.0,
    "n_win": 4096,
    "n_fft": 4096,
    "hop": 512,
    "kernel_t": 9,
    "mediana_quadros": 5,
    "duracao_minima": 0.12,
    "limiar_db": -18.0,
    "razao_banda_grave_db": -3.0,
}

#: Guzheng (Mo Li Hua): a banda 380–920 Hz cobre G4–A5 na afinação real
#: (A4 ≈ 447 Hz), deixando de fora o acompanhamento D4/E4 e o 3º harmônico
#: espúrio em B5. A continuidade DP segura o vaivém entre melodia e cordas.
PERFIL_MOLI = {
    **PERFIL_PADRAO,
    "nome": "mo_li_hua",
    "inicio": None,
    "fim": None,
    "f_min": 380.0,
    "f_max": 920.0,
    "n_win": 2048,
    "n_fft": 4096,
    "hop": 256,
    "kernel_t": 9,
    "kernel_f": 17,
    "n_harmonicos": 4,
    "alpha": 0.70,
    "peso_ataque": 1.0,
    "mediana_quadros": 5,
    "duracao_minima": 0.12,
    "limiar_db": -28.0,
    "penalidade_salto": 0.45,
    "auto_trecho_melodico": True,
    "auto_trecho_janela": 15.0,
    "auto_trecho_passo": 1.0,
    "auto_trecho_inicio_min": 10.0,
    "auto_trecho_inicio_max": 38.0,
}

#: Configuração da rodada anterior (270–1200 Hz, sem DP), usada apenas para a
#: auditoria "antes vs. depois" do guzheng.
PERFIL_MOLI_LEGADO = {
    **PERFIL_MOLI,
    "inicio": 20.0,
    "fim": 30.0,
    "f_min": 270.0,
    "f_max": 1200.0,
    "peso_ataque": 2.0,
    "mediana_quadros": 3,
    "duracao_minima": 0.10,
    "penalidade_salto": 0.0,
    "auto_trecho_melodico": False,
}

#: Dizi: preset já validado; mantém janela longa e nenhuma ênfase de ataque.
PERFIL_DIZI = {
    **PERFIL_PADRAO,
    "nome": "dizi",
    "inicio": 6.0,
    "fim": 16.0,
    "f_min": 400.0,
    "f_max": 2000.0,
    "n_win": 4096,
    "n_fft": 4096,
    "hop": 512,
    "peso_ataque": 0.0,
    "mediana_quadros": 5,
    "duracao_minima": 0.12,
}

PERFIS_POR_MUSICA = {
    "fur_elise_piano": PERFIL_PIANO,
    "pink_panther_sax": PERFIL_PINK,
    "mo_li_hua_guzheng": PERFIL_MOLI,
    "dizi_flute_chinese": PERFIL_DIZI,
}

#: Sequência esperada da mão direita em Für Elise (5–15 s), para validação.
ESPERADO_FUR_ELISE = [
    "E5", "D#5", "E5", "D#5", "E5", "B4", "D5", "C5", "A4",
    "C4", "E4", "A4", "B4", "E4", "G#4", "B4", "C5", "E4",
    "E5", "D#5", "E5", "D#5", "E5", "B4", "D5", "C5", "A4",
]

#: As cinco faixas do experimento (a banda vem do catálogo).
MUSICAS_PADRAO = [
    "fur_elise_piano",
    "dizi_flute_chinese",
    "pink_panther_sax",
    "mo_li_hua_guzheng",
    "kung_fu_fighting_intro",
]

NOMES_CIFRA = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOMES_PT = ["Dó", "Dó#", "Ré", "Ré#", "Mi", "Fá", "Fá#", "Sol", "Sol#",
            "Lá", "Lá#", "Si"]


# ---------------------------------------------------------------------------
# Utilidades de texto
# ---------------------------------------------------------------------------
def formatar_tabela(cabecalho, linhas):
    """Devolve a tabela alinhada como lista de strings."""
    linhas = [tuple(str(valor) for valor in linha) for linha in linhas]
    cabecalho = tuple(str(coluna) for coluna in cabecalho)
    larguras = []
    for i, coluna in enumerate(cabecalho):
        largura = len(coluna)
        for linha in linhas:
            largura = max(largura, len(linha[i]))
        larguras.append(largura)

    separador = " | "
    saida = [separador.join(cabecalho[i].center(larguras[i])
                            for i in range(len(cabecalho)))]
    saida.append("-+-".join("-" * largura for largura in larguras))
    for linha in linhas:
        saida.append(separador.join(linha[i].center(larguras[i])
                                    for i in range(len(cabecalho))))
    return saida


def imprimir_tabela(cabecalho, linhas):
    for linha in formatar_tabela(cabecalho, linhas):
        print(linha)


def fmt(valor, casas=2, sinal=False):
    """Formata float de forma segura (NaN/inf -> '—')."""
    try:
        valor = float(valor)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(valor):
        return "—"
    return f"{valor:+.{casas}f}" if sinal else f"{valor:.{casas}f}"


# ---------------------------------------------------------------------------
# Notas musicais
# ---------------------------------------------------------------------------
def midi_para_cifra(midi):
    midi = int(round(midi))
    return f"{NOMES_CIFRA[midi % 12]}{midi // 12 - 1}"


def midi_para_pt(midi):
    midi = int(round(midi))
    return f"{NOMES_PT[midi % 12]}{midi // 12 - 1}"


def freq_para_midi(freq, a4=A4_HZ):
    return 69.0 + 12.0 * math.log2(float(freq) / float(a4))


def midi_para_freq(midi, a4=A4_HZ):
    return float(a4) * 2.0 ** ((float(midi) - 69.0) / 12.0)


def erro_cents(freq_medida, freq_teorica):
    if not (np.isfinite(freq_medida) and np.isfinite(freq_teorica)):
        return float("nan")
    if freq_medida <= 0 or freq_teorica <= 0:
        return float("nan")
    return 1200.0 * math.log2(freq_medida / freq_teorica)


def mediana_circular_cents(valores, passo=0.1):
    """Mediana circular de desvios em cents (período de 100 cents)."""
    valores = np.asarray(valores, dtype=float)
    valores = valores[np.isfinite(valores)]
    if valores.size == 0:
        return float("nan")
    grade = np.arange(-50.0, 50.0 + passo * 0.5, passo)
    dist = ((valores[None, :] - grade[:, None] + 50.0) % 100.0) - 50.0
    custo = np.sum(np.abs(dist), axis=1)
    return float(grade[int(np.argmin(custo))])


def estimar_afinacao_notas(notas, a4_base=A4_HZ):
    """Estima o A4 efetivo com uma votação por nota (robusto a notas longas).

    Cada nota contribui com o desvio do seu centro medido em relação à escala
    temperada; a mediana circular evita que um D5/G5 sustentado por vários
    segundos domine a estimativa.
    """
    desvios = []
    for nota in notas:
        freq = nota.get("freq_mediana_hz")
        if freq is None or not np.isfinite(freq) or freq <= 0:
            continue
        midi = 69.0 + 12.0 * math.log2(float(freq) / float(a4_base))
        desvios.append(100.0 * (midi - round(midi)))
    if len(desvios) < 3:
        return None
    delta = mediana_circular_cents(desvios)
    if not np.isfinite(delta):
        return None
    return float(delta), float(a4_base * 2.0 ** (delta / 1200.0))


# ---------------------------------------------------------------------------
# Áudio
# ---------------------------------------------------------------------------
def carregar_audio(caminho, fs_alvo=FS):
    """Lê WAV, converte para mono, reamostra e normaliza o pico em 0,95."""
    sr, dados = wavfile.read(str(caminho))
    dados = np.asarray(dados)
    if dados.ndim > 1:
        dados = dados.mean(axis=1)
    if np.issubdtype(dados.dtype, np.integer):
        dados = dados.astype(np.float64) / float(np.iinfo(dados.dtype).max)
    else:
        dados = dados.astype(np.float64)

    if abs(int(sr) - int(fs_alvo)) > 1e-9:
        divisor = math.gcd(int(sr), int(fs_alvo))
        dados = signal.resample_poly(dados, int(fs_alvo) // divisor,
                                     int(sr) // divisor)

    dados = dados - float(np.mean(dados))
    pico = float(np.max(np.abs(dados))) if dados.size else 0.0
    if pico > 0:
        dados = dados / pico * 0.95
    return dados.astype(np.float64), int(fs_alvo)


def salvar_wav(caminho, sinal, fs=FS):
    """PCM 16 bits mono. Só reescala se houver risco de clipping."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    sinal = np.asarray(sinal, dtype=float).ravel()
    pico = float(np.max(np.abs(sinal))) if sinal.size else 0.0
    if pico > 0.999:
        sinal = sinal / pico * 0.99
    wavfile.write(str(caminho), int(fs),
                  (np.clip(sinal, -1.0, 1.0) * 32767.0).astype(np.int16))
    return caminho


def salvar_estereo(caminho, esquerda, direita, fs=FS):
    """WAV estéreo 16 bits (L, R)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(esquerda), len(direita))
    dados = np.stack([np.asarray(esquerda[:n], dtype=float),
                      np.asarray(direita[:n], dtype=float)], axis=1)
    pico = float(np.max(np.abs(dados))) if dados.size else 0.0
    if pico > 0.999:
        dados = dados / pico * 0.99
    wavfile.write(str(caminho), int(fs),
                  (np.clip(dados, -1.0, 1.0) * 32767.0).astype(np.int16))
    return caminho


def carregar_catalogo():
    if not ARQ_CATALOGO.exists():
        print(f"[aviso] catálogo ausente: {ARQ_CATALOGO}")
        return {"musicas": {}}
    try:
        return json.loads(ARQ_CATALOGO.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[aviso] catálogo inválido ({exc}); seguindo sem metadados.")
        return {"musicas": {}}


def json_seguro(valor):
    if isinstance(valor, dict):
        return {str(k): json_seguro(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [json_seguro(v) for v in valor]
    if isinstance(valor, (np.integer,)):
        return int(valor)
    if isinstance(valor, (np.floating,)):
        valor = float(valor)
    if isinstance(valor, np.bool_):
        return bool(valor)
    if isinstance(valor, float) and not math.isfinite(valor):
        return None
    return valor


def _caminho_relativo(caminho):
    """Caminho relativo à raiz do projeto quando possível."""
    try:
        return str(Path(caminho).resolve().relative_to(RAIZ))
    except (ValueError, OSError):
        return str(caminho)


# ---------------------------------------------------------------------------
# STFT / ISTFT
# ---------------------------------------------------------------------------
def calcular_stft(sinal, fs=FS, n_win=N_FFT, n_fft=N_FFT, hop=HOP,
                  janela=JANELA):
    """STFT com janela ``n_win`` e zero-padding opcional até ``n_fft``."""
    sinal = np.asarray(sinal, dtype=float).ravel()
    if sinal.size < n_win:
        sinal = np.pad(sinal, (0, n_win - sinal.size))
    f, t, Zxx = signal.stft(
        sinal, fs=fs, window=janela, nperseg=int(n_win),
        noverlap=int(n_win - hop), nfft=int(n_fft),
        detrend=False, boundary="zeros", padded=True,
    )
    return f, t, Zxx


def reconstruir_istft(Zxx, n_amostras, fs=FS, n_win=N_FFT, n_fft=N_FFT,
                      hop=HOP, janela=JANELA):
    _, sinal = signal.istft(
        Zxx, fs=fs, window=janela, nperseg=int(n_win),
        noverlap=int(n_win - hop), nfft=int(n_fft), boundary=True,
    )
    sinal = np.asarray(sinal, dtype=float)
    if sinal.size < n_amostras:
        sinal = np.pad(sinal, (0, n_amostras - sinal.size))
    return sinal[:n_amostras]


# ---------------------------------------------------------------------------
# HPSS leve
# ---------------------------------------------------------------------------
def espectro_harmonico(mag, kernel_t=KERNEL_T, kernel_f=KERNEL_F,
                       potencia=POTENCIA_HPSS):
    """Mediana 2D: suave no tempo -> harmônico; na frequência -> percussivo."""
    mag = np.asarray(mag, dtype=float)
    harmonico = median_filter(mag, size=(1, int(kernel_t)), mode="reflect")
    percussivo = median_filter(mag, size=(int(kernel_f), 1), mode="reflect")
    eps = 1e-10
    mascara = harmonico ** potencia / (
        harmonico ** potencia + percussivo ** potencia + eps)
    return mag * mascara


# ---------------------------------------------------------------------------
# Saliência harmônica e f0
# ---------------------------------------------------------------------------
def grade_candidatos(f_min, f_max, cents=RESOLUCAO_CENTS):
    """Grade geométrica de f0 candidatos (passo de ``cents``)."""
    if f_max <= f_min:
        raise ValueError("f_max precisa ser maior que f_min")
    n = int(math.floor(1200.0 * math.log2(f_max / f_min) / float(cents)))
    return f_min * 2.0 ** (np.arange(n + 1) * float(cents) / 1200.0)


def interpolar_magnitude(mag, frequencias, df):
    """|Z| interpolado linearmente nas frequências pedidas, por quadro.

    ``mag`` tem forma (bins, quadros). Devolve (len(frequencias), quadros).
    Frequências acima de Nyquist recebem zero.
    """
    pos = np.asarray(frequencias, dtype=float) / float(df)
    i0 = np.floor(pos).astype(int)
    frac = pos - i0
    ok = (i0 >= 0) & (i0 + 1 < mag.shape[0])
    i0c = np.clip(i0, 0, mag.shape[0] - 2)
    valores = ((1.0 - frac)[:, None] * mag[i0c, :]
               + frac[:, None] * mag[i0c + 1, :])
    valores[~ok, :] = 0.0
    return valores


def magnitude_com_ataque(mag, peso_ataque):
    """|Z_H(t,f)| + beta * max(0, |Z_H(t,f)| - |Z_H(t-2,f)|).

    A novidade positiva destaca o ataque da tecla e reduz o peso do que está
    apenas ressoando pelo pedal de sustentação.
    """
    mag = np.asarray(mag, dtype=float)
    if peso_ataque is None or float(peso_ataque) <= 0:
        return mag, np.zeros_like(mag)
    ataque = np.zeros_like(mag)
    ataque[:, 2:] = np.maximum(0.0, mag[:, 2:] - mag[:, :-2])
    return mag + float(peso_ataque) * ataque, ataque


def selecionar_picos(S, voz_superior_db=None):
    """Pico de cada quadro com rejeição de travamento na borda.

    Só aceita máximo local estrito e nunca os 2 primeiros/2 últimos pontos da
    grade: vazamento de graves abaixo de ``f_min`` (ou de agudos acima de
    ``f_max``) costuma formar um "pico" colado na borda. Se o maior valor do
    quadro estiver nessa borda, o quadro é marcado como inválido (sem nota).

    Com ``voz_superior_db``, escolhe o máximo local mais agudo que esteja a
    menos de ``voz_superior_db`` dB do máximo local do quadro.
    """
    n, n_quadros = S.shape
    indices = np.full(n_quadros, -1, dtype=int)
    if n < 5:
        return indices

    maximo_local = np.zeros_like(S, dtype=bool)
    maximo_local[2:-2] = ((S[2:-2] > S[1:-3])
                          & (S[2:-2] > S[3:-1]))

    for k in range(n_quadros):
        coluna = S[:, k]
        if not np.isfinite(coluna).all() or float(coluna.max()) <= 0:
            continue
        pico_global = int(np.argmax(coluna))
        if pico_global < 2 or pico_global > n - 3:
            continue  # maior valor na borda: vazamento, não nota

        candidatos = np.where(maximo_local[:, k], coluna, -np.inf)
        melhor = float(candidatos.max())
        if not np.isfinite(melhor) or melhor <= 0:
            continue

        if voz_superior_db is not None and float(voz_superior_db) > 0:
            limiar = melhor * 10.0 ** (-float(voz_superior_db) / 20.0)
            aceitos = np.where(maximo_local[:, k] & (coluna >= limiar))[0]
            indices[k] = (int(aceitos.max()) if aceitos.size
                          else int(np.argmax(candidatos)))
        else:
            indices[k] = int(np.argmax(candidatos))
    return indices


def matriz_custo_transicao(grid, penalidade):
    """Custo de saltar entre dois candidatos da grade, em dB.

    O termo linear em semitons já desencoraja o vaivém; os termos extras
    encarecem quinta (>= 7 semitons) e oitava (>= 12 semitons), exigindo um
    ganho real de saliência para trocar de registro.
    """
    semitons = 12.0 * np.log2(grid[:, None] / grid[None, :])
    delta = np.abs(semitons)
    custo = delta + 2.0 * np.maximum(0.0, delta - 6.5) \
        + 2.0 * np.maximum(0.0, delta - 11.5)
    return float(penalidade) * custo


def rastrear_continuidade(S_db, ativos, permitidos, grid, penalidade):
    """Caminho de f0 por programação dinâmica (estilo Viterbi) em numpy puro.

    Só percorre quadros ativos consecutivos; uma pausa encerra o caminho e o
    próximo trecho recomeça sem herdar o custo anterior. ``permitidos`` já
    exclui os 2 bins extremos (rejeição de travamento na borda).
    """
    n, n_quadros = S_db.shape
    indices = np.full(n_quadros, -1, dtype=int)
    if n_quadros == 0 or n < 5:
        return indices

    transicao = matriz_custo_transicao(grid, penalidade)
    emissao = np.where(permitidos, S_db, -np.inf)
    emissao[:, ~np.asarray(ativos, dtype=bool)] = -np.inf
    arange = np.arange(n)
    ponteiros = np.full((n_quadros, n), -1, dtype=np.int16)

    custo_anterior = None
    inicio_trecho = None

    def fechar(fim, custo):
        if custo is None or inicio_trecho is None:
            return
        j = int(np.argmax(custo))
        for quadro in range(fim, inicio_trecho - 1, -1):
            indices[quadro] = j
            if quadro > inicio_trecho:
                j = int(ponteiros[quadro, j])
                if j < 0:
                    break

    for quadro in range(n_quadros):
        if not ativos[quadro]:
            if custo_anterior is not None:
                fechar(quadro - 1, custo_anterior)
            custo_anterior = None
            inicio_trecho = None
            continue

        if custo_anterior is None:
            inicio_trecho = quadro
            custo = emissao[:, quadro].copy()
        else:
            candidato = custo_anterior[None, :] - transicao
            melhor_anterior = np.argmax(candidato, axis=1)
            custo = candidato[arange, melhor_anterior] + emissao[:, quadro]
            ponteiros[quadro] = melhor_anterior

        custo[~np.isfinite(custo)] = -np.inf
        custo_anterior = custo

    if custo_anterior is not None:
        fechar(n_quadros - 1, custo_anterior)
    return indices


def saliencia_harmonica(mag_efetivo, mag_ataque, grid, df, n_harmonicos=None,
                        alpha=None, razao_sub=None, penalidade=None,
                        ataque_ratio=1.5):
    """Soma harmônica com anti-subharmônico e (opcional) ênfase de ataque.

    Anti-subharmônico: candidato ``f`` com fundamental muito mais fraca que o
    2º harmônico é provavelmente ``f0/2`` e é atenuado. Com ênfase de ataque,
    o mesmo vale quando o ataque em ``2f`` é muito maior que em ``f``: é o
    caso de ``E4`` sustentado pelo pedal enquanto ``E5`` acaba de ser tocado.
    """
    if n_harmonicos is None:
        n_harmonicos = N_HARMONICOS
    if alpha is None:
        alpha = ALPHA_HARMONICO
    if razao_sub is None:
        razao_sub = RAZAO_SUBHARMONICO
    if penalidade is None:
        penalidade = PENALIDADE_SUBHARMONICO

    S = np.zeros((grid.size, mag_efetivo.shape[1]), dtype=float)
    for h in range(1, int(n_harmonicos) + 1):
        S += alpha ** (h - 1) * interpolar_magnitude(
            mag_efetivo, h * grid, df)

    fundamental = interpolar_magnitude(mag_efetivo, grid, df)
    segundo = interpolar_magnitude(mag_efetivo, 2.0 * grid, df)
    razao = np.divide(fundamental, segundo,
                      out=np.full_like(fundamental, np.inf),
                      where=segundo > 1e-12)
    p = np.where(razao < float(razao_sub), float(penalidade), 1.0)

    if mag_ataque is not None and np.any(mag_ataque > 0):
        ataque_f = interpolar_magnitude(mag_ataque, grid, df)
        ataque_2f = interpolar_magnitude(mag_ataque, 2.0 * grid, df)
        condicao = ataque_2f > float(ataque_ratio) * ataque_f + 1e-12
        p = np.where(condicao, p * float(penalidade), p)

    return S * p


def estimar_f0(mag_efetivo, mag_ataque, grid, df, cfg):
    """Escolhe f0 por quadro, refina por parábola e marca silêncios.

    Com ``penalidade_salto`` > 0, a escolha deixa de ser um argmax isolado e
    passa a ser um caminho contínuo de programação dinâmica sobre os quadros
    ativos. O default do perfil é 0 (comportamento clássico intacto).
    """
    limiar_db = float(cfg.get("limiar_db", LIMIAR_DB))
    S = saliencia_harmonica(
        mag_efetivo, mag_ataque, grid, df,
        n_harmonicos=cfg.get("n_harmonicos"),
        alpha=cfg.get("alpha"),
        razao_sub=cfg.get("razao_sub"),
        penalidade=cfg.get("penalidade_sub"),
        ataque_ratio=cfg.get("ataque_ratio", 1.5),
    )
    n_quadros = S.shape[1]

    pico = S.max(axis=0)
    pico_max = float(pico.max()) if pico.size else 0.0
    if pico_max <= 0:
        vazio = np.full(n_quadros, np.nan)
        return vazio, vazio, np.full(n_quadros, -np.inf), S

    pico_db = 20.0 * np.log10(pico / pico_max + 1e-30)
    validas = pico_db >= limiar_db

    # Contraste espectral (nitidez): pico / mediana dos candidatos.
    mediana = np.median(S, axis=0)
    contraste = 20.0 * np.log10(pico / (mediana + 1e-30) + 1e-30)

    indices = selecionar_picos(S, cfg.get("voz_superior_db"))
    validas = validas & (indices >= 0)

    penalidade = float(cfg.get("penalidade_salto") or 0.0)
    if penalidade > 0.0 and grid.size >= 5:
        S_db = 20.0 * np.log10(S / pico_max + 1e-30)
        maximo_local = np.zeros_like(S, dtype=bool)
        maximo_local[2:-2] = ((S[2:-2] > S[1:-3])
                              & (S[2:-2] > S[3:-1]))
        indices = rastrear_continuidade(S_db, validas, maximo_local,
                                        grid, penalidade)
        validas = indices >= 0

    # Interpolação parabólica em log-saliencia (sub-passo da grade).
    logS = np.log(S + 1e-20)
    colunas = np.arange(n_quadros)
    i_seguro = np.clip(indices, 1, grid.size - 2)
    y0 = logS[i_seguro - 1, colunas]
    y1 = logS[i_seguro, colunas]
    y2 = logS[i_seguro + 1, colunas]
    denominador = y0 - 2.0 * y1 + y2
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = np.where(np.abs(denominador) > 1e-12,
                         0.5 * (y0 - y2) / denominador, 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    delta[(indices == 0) | (indices == grid.size - 1)] = 0.0

    passo = 2.0 ** (RESOLUCAO_CENTS / 1200.0)
    f0 = grid[indices] * passo ** delta
    f0 = np.where(validas, f0, np.nan)
    return f0, pico_db, contraste, S


# ---------------------------------------------------------------------------
# Suavização, segmentação e fusão de micro-segmentos
# ---------------------------------------------------------------------------
def suavizar_midi(midi, validas, quadros=None):
    """Mediana temporal sobre a curva em semitons, preservando as pausas."""
    if quadros is None:
        quadros = MEDIANA_QUADROS
    midi = np.asarray(midi, dtype=float)
    validas = np.asarray(validas, dtype=bool)
    valores = np.where(validas, midi, np.nan)

    if not np.isfinite(valores).any():
        return valores

    preenchido = valores.copy()
    if np.isnan(preenchido).any():
        eixo = np.arange(preenchido.size)
        bons = ~np.isnan(preenchido)
        preenchido[~bons] = np.interp(eixo[~bons], eixo[bons],
                                      preenchido[bons])

    suave = median_filter(preenchido, size=int(quadros), mode="nearest")
    return np.where(validas, suave, np.nan)


def _duracao_segmento(seg, t, hop, fs, duracao=None):
    fim = float(t[seg[1]]) + hop / fs
    if duracao is not None:
        fim = min(fim, float(duracao))
    inicio = max(0.0, float(t[seg[0]]))
    return fim - inicio


def segmentar(midi_suave, t, hop=HOP, fs=FS, duracao_minima=None,
              duracao=None):
    """Agrupa quadros válidos consecutivos da mesma nota e funde os curtos.

    Regra importante: uma nota NUNCA atravessa quadros inválidos. A fusão de
    micro-segmentos só acontece entre vizinhos imediatamente adjacentes; um
    micro-segmento isolado entre pausas é descartado. Assim uma pausa no fim
    do trecho não é absorvida pelo último bloco (bug da dizi após 9,024 s).
    """
    if duracao_minima is None:
        duracao_minima = DURACAO_MINIMA_NOTA
    midi_suave = np.asarray(midi_suave, dtype=float)
    n = midi_suave.size
    segmentos = []
    i = 0
    while i < n:
        if not np.isfinite(midi_suave[i]):
            i += 1
            continue
        nota = int(round(midi_suave[i]))
        j = i
        while (j + 1 < n and np.isfinite(midi_suave[j + 1])
               and int(round(midi_suave[j + 1])) == nota):
            j += 1
        segmentos.append([i, j, nota])
        i = j + 1

    def dur(seg):
        return _duracao_segmento(seg, t, hop, fs, duracao)

    while len(segmentos) > 1:
        curtos = [k for k in range(len(segmentos))
                  if dur(segmentos[k]) < duracao_minima]
        if not curtos:
            break
        k = min(curtos, key=lambda q: dur(segmentos[q]))
        anterior = segmentos[k - 1] if k > 0 else None
        seguinte = segmentos[k + 1] if k + 1 < len(segmentos) else None

        adj_anterior = (anterior is not None
                        and anterior[1] + 1 == segmentos[k][0])
        adj_seguinte = (seguinte is not None
                        and segmentos[k][1] + 1 == seguinte[0])

        if (anterior is not None and seguinte is not None
                and adj_anterior and adj_seguinte
                and anterior[2] == seguinte[2]):
            anterior[1] = seguinte[1]
            del segmentos[k:k + 2]
        elif adj_anterior and (not adj_seguinte or dur(anterior) >= dur(seguinte)):
            anterior[1] = segmentos[k][1]
            del segmentos[k]
        elif adj_seguinte:
            seguinte[0] = segmentos[k][0]
            del segmentos[k]
        else:
            # Micro-segmento isolado entre pausas: não estica ninguém.
            del segmentos[k]
    return segmentos


def construir_notas(segmentos, midi_suave, f0, t, duracao, hop=HOP, fs=FS,
                    a4=A4_HZ):
    """Converte segmentos em notas com frequências, nomes e desvios em cents."""
    notas = []
    for indice, (a, b, midi) in enumerate(segmentos):
        t_inicio = max(0.0, float(t[a]))
        t_fim = min(float(duracao), float(t[b]) + hop / fs)
        if t_fim <= t_inicio:
            continue

        quadros = np.arange(a, b + 1)
        validos = (np.isfinite(midi_suave[quadros])
                   & np.isfinite(f0[quadros]))
        # Prefere os quadros que realmente pertencem à nota rotulada.
        mesmo = validos & (np.round(midi_suave[quadros]) == midi)
        if mesmo.any():
            validos = mesmo
        freqs = f0[quadros][validos]

        freq_mediana = float(np.median(freqs)) if freqs.size else float("nan")
        freq_440 = midi_para_freq(midi, A4_HZ)
        freq_teorica = midi_para_freq(midi, a4)
        erro_440 = erro_cents(freq_mediana, freq_440)
        erro = erro_cents(freq_mediana, freq_teorica)

        # Coerência rótulo x medição: se a frequência medida está a mais de
        # 100 cents da nota rotulada (na escala calibrada), adota a nota mais
        # próxima da medição. Evita linhas como "D4 com 449 Hz".
        if np.isfinite(erro) and abs(erro) > 100.0:
            midi = int(round(freq_para_midi(freq_mediana, a4)))
            freq_440 = midi_para_freq(midi, A4_HZ)
            freq_teorica = midi_para_freq(midi, a4)
            erro_440 = erro_cents(freq_mediana, freq_440)
            erro = erro_cents(freq_mediana, freq_teorica)

        notas.append({
            "indice": indice + 1,
            "t_inicio": t_inicio,
            "t_fim": t_fim,
            "duracao": t_fim - t_inicio,
            "midi": int(midi),
            "nota_cifra": midi_para_cifra(midi),
            "nota_pt": midi_para_pt(midi),
            "freq_mediana_hz": freq_mediana,
            "freq_teorica_hz": freq_teorica,
            "freq_teorica_440_hz": freq_440,
            "erro_cents": erro,
            "erro_cents_440": erro_440,
        })
    return notas


# ---------------------------------------------------------------------------
# Máscara harmônica dinâmica e síntese
# ---------------------------------------------------------------------------
def mascara_harmonica_dinamica(f, f0, validas, n_harmonicos=None):
    """M_nota(t, f) com lobos gaussianos em h*f0(t); 0 nas pausas."""
    if n_harmonicos is None:
        n_harmonicos = N_HARMONICOS
    f = np.asarray(f, dtype=float)
    f0 = np.asarray(f0, dtype=float)
    n_freq = f.size
    n_quadros = f0.size

    mascara = np.zeros((n_freq, n_quadros), dtype=float)
    if n_quadros == 0:
        return mascara

    f0_seguro = np.where(validas & np.isfinite(f0), f0, 0.0)
    for h in range(1, int(n_harmonicos) + 1):
        centros = h * f0_seguro
        sigma = np.maximum(18.0, 0.025 * centros)
        sigma = np.where(centros > 0, sigma, 1.0)
        # Só calcula nas colunas ativas (economiza memória e tempo).
        ativas = centros > 0
        if not ativas.any():
            continue
        dist = (f[:, None] - centros[None, ativas]) / sigma[None, ativas]
        mascara[:, ativas] += np.exp(-0.5 * dist ** 2)

    mascara = np.clip(mascara, 0.0, 1.0)
    mascara[:, ~np.asarray(validas, dtype=bool)] = 0.0
    return mascara


def sintetizar_notas(notas, duracao, fs=FS, ataque_s=0.015, release_s=0.015,
                     amplitude=0.32):
    """Senoide + 2º harmônico suave, com envelope attack/release."""
    n = int(round(duracao * fs))
    sintese = np.zeros(n, dtype=float)
    if n == 0:
        return sintese

    for nota in notas:
        a = int(round(nota["t_inicio"] * fs))
        b = int(round(nota["t_fim"] * fs))
        a = max(0, min(a, n))
        b = max(0, min(b, n))
        if b - a < 8:
            continue

        freq = nota.get("freq_mediana_hz")
        if not np.isfinite(freq) or freq <= 0:
            freq = nota.get("freq_teorica_hz", 440.0)

        t_local = np.arange(b - a) / float(fs)
        onda = (np.sin(2.0 * np.pi * freq * t_local)
                + 0.30 * np.sin(2.0 * np.pi * 2.0 * freq * t_local))
        envelope = np.ones_like(onda)

        n_ataque = min(int(round(ataque_s * fs)), onda.size // 2)
        if n_ataque > 0:
            envelope[:n_ataque] = np.linspace(0.0, 1.0, n_ataque, endpoint=False)
        n_release = min(int(round(release_s * fs)), onda.size // 2)
        if n_release > 0:
            envelope[-n_release:] = np.linspace(1.0, 0.0, n_release)

        sintese[a:b] += amplitude * onda * envelope

    pico = float(np.max(np.abs(sintese))) if sintese.size else 0.0
    if pico > 0.90:
        sintese = sintese / pico * 0.90
    return sintese


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def energia(sinal):
    sinal = np.asarray(sinal, dtype=float)
    return float(np.sum(sinal ** 2))


def estabilidade_sequencia(midi_suave):
    """% de pares consecutivos de quadros válidos com a mesma nota."""
    valores = np.asarray(midi_suave, dtype=float)
    validos = np.isfinite(valores)
    if validos.sum() < 2:
        return float("nan")
    indices = np.where(validos)[0]
    # Considera apenas pares realmente consecutivos.
    pares = [(a, b) for a, b in zip(indices[:-1], indices[1:]) if b == a + 1]
    if not pares:
        return float("nan")
    iguais = sum(1 for a, b in pares
                 if int(round(valores[a])) == int(round(valores[b])))
    return 100.0 * iguais / len(pares)


def calcular_resumo(notas, midi_suave, duracao, original, isolada,
                    contraste_db, validas):
    n = len(notas)
    cobertura = (100.0 * sum(nota["duracao"] for nota in notas) / duracao
                 if duracao > 0 else float("nan"))
    cobertura = float(np.clip(cobertura, 0.0, 100.0))

    desvios = np.array([abs(nota["erro_cents"]) for nota in notas
                        if np.isfinite(nota["erro_cents"])], dtype=float)
    desvios_440 = np.array([abs(nota["erro_cents_440"]) for nota in notas
                            if np.isfinite(nota["erro_cents_440"])],
                           dtype=float)
    desvio_medio = float(np.mean(desvios)) if desvios.size else float("nan")
    desvio_medio_440 = (float(np.mean(desvios_440))
                        if desvios_440.size else float("nan"))
    desvio_max = float(np.max(desvios)) if desvios.size else float("nan")
    desvio_mediano = float(np.median(desvios)) if desvios.size else float("nan")

    e_original = energia(original)
    e_isolada = energia(isolada)
    removida_db = 10.0 * math.log10((e_original + 1e-20) / (e_isolada + 1e-20))
    fracao_nota = 100.0 * e_isolada / (e_original + 1e-20)

    contraste = (float(np.median(contraste_db[np.asarray(validas, dtype=bool)]))
                 if np.any(validas) else float("nan"))

    return {
        "n_notas": int(n),
        "cobertura_pct": float(cobertura),
        "quadros_validos_pct": (100.0 * float(np.mean(validas))
                                if len(validas) else float("nan")),
        "desvio_medio_abs_cents": desvio_medio,
        "desvio_medio_abs_cents_440": desvio_medio_440,
        "desvio_mediano_abs_cents": desvio_mediano,
        "desvio_maximo_abs_cents": desvio_max,
        "estabilidade_pct": float(estabilidade_sequencia(midi_suave)),
        "contraste_db": contraste,
        "energia_removida_db": float(removida_db),
        "fracao_energia_nota_pct": float(fracao_nota),
    }


# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------
def plotar_painel(caminho, musica, original, isolada, f, t, Zxx, f0,
                  validas, notas, duracao, f_min, f_max, resumo, cfg,
                  fs=FS):
    """3 painéis: espectrograma original, isolado e piano-roll com nomes."""
    f_plot = min(float(fs) / 2.0, max(1200.0, 1.6 * float(f_max)))

    fig = plt.figure(figsize=(12.0, 13.2))
    grade = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.45],
                             hspace=0.32, left=0.075, right=0.88,
                             top=0.915, bottom=0.055)
    ax0 = fig.add_subplot(grade[0])
    ax1 = fig.add_subplot(grade[1], sharex=ax0)
    ax2 = fig.add_subplot(grade[2], sharex=ax0)

    # --- painel 1: original + f0 -------------------------------------------
    S = 20.0 * np.log10(np.abs(Zxx) + 1e-12)
    vmax = float(S.max()) if S.size else 0.0
    img0 = ax0.pcolormesh(t, f, S, shading="nearest", cmap="magma",
                          vmin=vmax - 70.0, vmax=vmax)
    ax0.set_ylim(0, f_plot)
    ax0.set_ylabel("Frequência [Hz]")
    ax0.set_title("1) Original + f0 detectado", fontsize=10, loc="left")

    tempos = np.where(np.asarray(validas, dtype=bool), t, np.nan)
    ax0.plot(tempos, f0, color="lime", lw=1.5, marker="o", ms=2.0,
             label="$f_0$ detectado")
    ax0.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax0.tick_params(labelsize=7)
    posicao0 = ax0.get_position()
    barra0 = fig.colorbar(img0, cax=fig.add_axes(
        [posicao0.x1 + 0.010, posicao0.y0, 0.012, posicao0.height]))
    barra0.set_label("dB", fontsize=8)
    barra0.ax.tick_params(labelsize=6)

    # --- painel 2: nota isolada --------------------------------------------
    f2, t2, Z2 = calcular_stft(isolada, fs=fs, n_win=cfg["n_win"],
                               n_fft=cfg["n_fft"], hop=cfg["hop"])
    S2 = 20.0 * np.log10(np.abs(Z2) + 1e-12)
    vmax2 = float(S2.max()) if S2.size else 0.0
    img1 = ax1.pcolormesh(t2, f2, S2, shading="nearest", cmap="magma",
                          vmin=vmax2 - 70.0, vmax=vmax2)
    ax1.set_ylim(0, f_plot)
    ax1.set_ylabel("Frequência [Hz]")
    ax1.set_title("2) Nota isolada (máscara harmônica dinâmica)", fontsize=10,
                  loc="left")
    ax1.tick_params(labelsize=7)
    posicao1 = ax1.get_position()
    barra1 = fig.colorbar(img1, cax=fig.add_axes(
        [posicao1.x1 + 0.010, posicao1.y0, 0.012, posicao1.height]))
    barra1.set_label("dB", fontsize=8)
    barra1.ax.tick_params(labelsize=6)

    # --- painel 3: piano-roll ----------------------------------------------
    if notas:
        midis = sorted({nota["midi"] for nota in notas})
        for posicao, nota in enumerate(notas):
            y = nota["midi"]
            largura = max(nota["duracao"], 1e-3)
            ax2.barh(y, largura, left=nota["t_inicio"], height=0.68,
                     color=cm.viridis((nota["midi"] % 12) / 11.0),
                     edgecolor="black", linewidth=0.5, alpha=0.9)
            centro = nota["t_inicio"] + largura / 2.0
            if largura >= 0.30:
                ax2.text(centro, y, nota["nota_pt"], ha="center",
                         va="center", fontsize=7.5, clip_on=True)
            else:
                # Blocos estreitos: nome logo acima, alternando a altura.
                deslocamento = 0.42 if posicao % 2 == 0 else 0.86
                ax2.text(centro, y + deslocamento, nota["nota_pt"],
                         ha="center", va="bottom", fontsize=6.2,
                         color="#1a1a1a", clip_on=True)
        ax2.set_yticks(midis)
        ax2.set_yticklabels([midi_para_cifra(m) for m in midis], fontsize=6.5)
        ax2.set_ylim(min(midis) - 1.0, max(midis) + 1.4)
    else:
        ax2.set_yticks([])
    ax2.set_title("3) Piano-roll — sequência de notas detectadas", fontsize=10,
                  loc="left")
    ax2.set_xlabel("Tempo [s]")
    ax2.set_xlim(0.0, float(duracao))
    ax2.grid(axis="x", alpha=0.25)
    ax2.tick_params(labelsize=7)

    fig.suptitle(f"{musica} — detecção da nota principal", fontsize=13,
                 y=0.982)
    fig.text(0.075, 0.952,
             f"perfil {cfg['nome']} | trecho 0–{duracao:.2f} s | "
             f"banda {f_min:.0f}–{f_max:.0f} Hz | "
             f"{resumo['n_notas']} notas | cobertura {fmt(resumo['cobertura_pct'], 1)} % | "
             f"desvio {fmt(resumo['desvio_medio_abs_cents'], 1)} cents | "
             f"estab. {fmt(resumo['estabilidade_pct'], 1)} %",
             fontsize=8.5, color="#333333")

    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return Path(caminho)


# ---------------------------------------------------------------------------
# Relatórios
# ---------------------------------------------------------------------------
def montar_relatorio(info, notas, resumo, cfg):
    linhas = []
    linhas.append("=" * 88)
    linhas.append(f"DETECÇÃO DE NOTA PRINCIPAL — {info['musica']}")
    linhas.append("=" * 88)
    if info.get("titulo_video"):
        linhas.append(f"Título .........: {info['titulo_video']}")
    if info.get("canal"):
        linhas.append(f"Canal ..........: {info['canal']}")
    linhas.append(f"Arquivo ........: {info['arquivo']}")
    linhas.append(f"Perfil .........: {cfg['nome']}")
    linhas.append(f"Trecho .........: {info['inicio']:.2f} s a {info['fim']:.2f} s "
                  f"({info['duracao']:.2f} s)")
    linhas.append(f"Banda alvo .....: {info['f_min']:.0f} a {info['f_max']:.0f} Hz")
    linhas.append(f"STFT ...........: n_win={cfg['n_win']} "
                  f"({1000.0 * cfg['n_win'] / FS:.0f} ms) -> n_fft={cfg['n_fft']} "
                  f"(Δf≈{FS / cfg['n_fft']:.2f} Hz), "
                  f"hop={cfg['hop']} ({1000.0 * cfg['hop'] / FS:.1f} ms), Hann")
    linhas.append(f"HPSS ...........: mediana {cfg['kernel_t']} quadros x "
                  f"{cfg['kernel_f']} bins")
    linhas.append(f"Saliência ......: {cfg['n_harmonicos']} harmônicos, "
                  f"alpha={cfg['alpha']}, grade {RESOLUCAO_CENTS:.0f} cents, "
                  f"limiar {cfg['limiar_db']:.0f} dB")
    linhas.append("Borda ..........: máximo local estrito, ignorando 2 bins "
                  "em cada borda da banda")
    if cfg.get("razao_banda_grave_db") is not None:
        linhas.append(f"Gate grave .....: melodia >= "
                      f"{cfg['razao_banda_grave_db']:.1f} dB acima dos graves "
                      f"[60, {info['f_min'] - 20:.0f}] Hz")
    if cfg["peso_ataque"] > 0:
        linhas.append(f"Ênfase ataque ..: beta={cfg['peso_ataque']} "
                      f"(|Z_H| + beta*Δ+ com atraso de 2 quadros)")
    if cfg.get("voz_superior_db"):
        linhas.append(f"Voz superior ...: pico agudo dentro de "
                      f"{cfg['voz_superior_db']:.0f} dB do máximo do quadro")
    linhas.append(f"Anti-subharm. ..: fundamental < {cfg['razao_sub']:.2f} x 2º "
                  f"harmônico (ou ataque(2f) > {cfg['ataque_ratio']:.1f} x ataque(f))")
    linhas.append(f"Suavização .....: mediana {cfg['mediana_quadros']} quadros "
                  f"(≈{1000.0 * cfg['mediana_quadros'] * cfg['hop'] / FS:.0f} ms), "
                  f"mínimo {cfg['duracao_minima'] * 1000:.0f} ms por nota")
    linhas.append("")
    linhas.append("Sequência de notas (cifra):")
    linhas.append("  " + " -> ".join(nota["nota_cifra"] for nota in notas)
                  if notas else "  (nenhuma nota detectada)")
    linhas.append("")
    linhas.append("Sequência de notas (português):")
    linhas.append("  " + " -> ".join(nota["nota_pt"] for nota in notas)
                  if notas else "  (nenhuma nota detectada)")
    linhas.append("")
    linhas.append(f"Tabela cronológica ({len(notas)} notas):")
    tabela = formatar_tabela(
        ["Início (s)", "Fim (s)", "Duração (s)", "Nota", "Freq. medida (Hz)",
         "Teórica 440 (Hz)", "Desvio 440 (cents)", "Teórica calib. (Hz)",
         "Desvio calib. (cents)"],
        [[fmt(nota["t_inicio"], 3), fmt(nota["t_fim"], 3),
          fmt(nota["duracao"], 3), nota["nota_cifra"],
          fmt(nota["freq_mediana_hz"], 1),
          fmt(nota.get("freq_teorica_440_hz", nota["freq_teorica_hz"]), 1),
          fmt(nota.get("erro_cents_440", nota["erro_cents"]), 1, sinal=True),
          fmt(nota["freq_teorica_hz"], 1),
          fmt(nota["erro_cents"], 1, sinal=True)] for nota in notas],
    )
    linhas.extend("  " + linha for linha in tabela)
    linhas.append("")
    linhas.append("Resumo numérico:")
    linhas.append(f"  Notas detectadas ................ {resumo['n_notas']}")
    linhas.append(f"  Cobertura do trecho ............. {fmt(resumo['cobertura_pct'], 1)} %")
    linhas.append(f"  Quadros com f0 válido ........... {fmt(resumo['quadros_validos_pct'], 1)} %")
    linhas.append(f"  A4 estimado ..................... {fmt(info.get('a4_estimado_hz'), 2)} Hz "
                  f"({fmt(info.get('desvio_afinacao_cents'), 1, sinal=True)} cents vs 440)")
    linhas.append(f"  Desvio médio absoluto vs 440 .... {fmt(resumo.get('desvio_medio_abs_cents_440'), 1)} cents")
    linhas.append(f"  Desvio médio absoluto calibrado . {fmt(resumo['desvio_medio_abs_cents'], 1)} cents")
    linhas.append(f"  Desvio mediano absoluto ......... {fmt(resumo['desvio_mediano_abs_cents'], 1)} cents")
    linhas.append(f"  Desvio máximo absoluto .......... {fmt(resumo['desvio_maximo_abs_cents'], 1)} cents")
    linhas.append(f"  Estabilidade (mesma nota/quadro)  {fmt(resumo['estabilidade_pct'], 1)} %")
    linhas.append(f"  Contraste espectral (nitidez) ... {fmt(resumo['contraste_db'], 1)} dB")
    linhas.append(f"  Energia removida ................ {fmt(resumo['energia_removida_db'], 1)} dB")
    linhas.append(f"  Fração de energia na nota ....... {fmt(resumo['fracao_energia_nota_pct'], 1)} %")
    linhas.append("")
    linhas.append("Definições:")
    linhas.append("  Energia removida = 10·log10(E_original / E_nota_isolada).")
    linhas.append("  Desvio vs 440 = 1200·log2(f_medida / f_teórica da nota em A4=440).")
    linhas.append("  Desvio calibrado = idem usando o A4 estimado da gravação.")
    linhas.append("  A4 estimado = 440·2^(delta_mediano/1200), delta circular em [-50,50] cents.")
    linhas.append("  Contraste = mediana de 20·log10(pico de saliência / mediana")
    linhas.append("  da saliência entre candidatos); maior = pitch mais definido.")
    linhas.append("")
    linhas.append(f"Gerado em: {info['gerado_em']}")
    return "\n".join(linhas)


def lcs_pares(a, b):
    """Pares (i, j) do maior subsequência comum entre duas listas."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return []
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])

    pares = []
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            pares.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pares


def comparar_com_esperado(notas, esperado):
    """Compara a sequência detectada com a melodia esperada via LCS."""
    detectada = [nota["nota_cifra"] for nota in notas]
    pares = lcs_pares(detectada, esperado)
    usados_esperado = {j for _, j in pares}

    desvios = [abs(float(nota["erro_cents"])) for nota in notas
               if np.isfinite(nota["erro_cents"])]
    desvios_alinhados = [abs(float(notas[i]["erro_cents"]))
                         for i, _ in pares
                         if np.isfinite(notas[i]["erro_cents"])]

    return {
        "esperada": list(esperado),
        "detectada": detectada,
        "alinhadas": [detectada[i] for i, _ in pares],
        "recuperadas": len(pares),
        "total_esperado": len(esperado),
        "percentual": (100.0 * len(pares) / len(esperado)
                       if esperado else float("nan")),
        "faltando": [esperado[j] for j in range(len(esperado))
                     if j not in usados_esperado],
        "desvio_medio_todas_cents": (float(np.mean(desvios))
                                     if desvios else float("nan")),
        "desvio_medio_alinhadas_cents": (float(np.mean(desvios_alinhados))
                                         if desvios_alinhados else float("nan")),
    }


def linhas_validacao(validacao):
    """Texto da comparação detectado x esperado (terminal e relatório)."""
    linhas = []
    linhas.append("Validação contra a mão direita esperada:")
    linhas.append("  esperada : " + " -> ".join(validacao["esperada"]))
    linhas.append("  detectada: " + " -> ".join(validacao["detectada"]))
    linhas.append(f"  LCS ......: {validacao['recuperadas']}/"
                  f"{validacao['total_esperado']} notas "
                  f"({fmt(validacao['percentual'], 1)} %)")
    linhas.append("  alinhadas: " + " -> ".join(validacao["alinhadas"]))
    if validacao["faltando"]:
        linhas.append("  não recuperadas: " + ", ".join(validacao["faltando"]))
    linhas.append(f"  desvio médio (todas as detectadas): "
                  f"{fmt(validacao['desvio_medio_todas_cents'], 1)} cents")
    linhas.append(f"  desvio médio (notas alinhadas) ...: "
                  f"{fmt(validacao['desvio_medio_alinhadas_cents'], 1)} cents")
    return linhas


def _notas_json(notas):
    """Notas com números arredondados, prontas para os slides."""
    resultado = []
    for nota in notas:
        item = dict(nota)
        for chave in ("t_inicio", "t_fim", "duracao"):
            item[chave] = round(float(item[chave]), 4)
        for chave in ("freq_mediana_hz", "freq_teorica_hz",
                      "freq_teorica_440_hz", "erro_cents", "erro_cents_440"):
            item[chave] = round(float(item[chave]), 2)
        item["midi"] = int(item["midi"])
        resultado.append(item)
    return resultado


def salvar_csv(caminho, notas):
    campos = ["indice", "t_inicio_s", "t_fim_s", "duracao_s", "nota_cifra",
              "nota_pt", "midi", "freq_mediana_hz", "freq_teorica_hz",
              "freq_teorica_440_hz", "erro_cents", "erro_cents_440"]
    with Path(caminho).open("w", encoding="utf-8-sig", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=campos)
        escritor.writeheader()
        for nota in notas:
            escritor.writerow({
                "indice": nota["indice"],
                "t_inicio_s": f"{nota['t_inicio']:.4f}",
                "t_fim_s": f"{nota['t_fim']:.4f}",
                "duracao_s": f"{nota['duracao']:.4f}",
                "nota_cifra": nota["nota_cifra"],
                "nota_pt": nota["nota_pt"],
                "midi": nota["midi"],
                "freq_mediana_hz": f"{nota['freq_mediana_hz']:.2f}",
                "freq_teorica_hz": f"{nota['freq_teorica_hz']:.2f}",
                "freq_teorica_440_hz": f"{nota['freq_teorica_440_hz']:.2f}",
                "erro_cents": f"{nota['erro_cents']:+.2f}",
                "erro_cents_440": f"{nota['erro_cents_440']:+.2f}",
            })
    return Path(caminho)


# ---------------------------------------------------------------------------
# Pipeline de uma música
# ---------------------------------------------------------------------------
def resolver_trecho(meta, duracao_arquivo, inicio, fim):
    """Trecho icônico do catálogo por padrão; --inicio/--fim têm prioridade."""
    a_catalogo, b_catalogo = 0.0, min(10.0, duracao_arquivo)
    subtrechos = meta.get("subtrechos_iconicos") or []
    if subtrechos:
        trecho = subtrechos[0]
        a_catalogo = float(trecho.get("inicio_s", a_catalogo))
        b_catalogo = float(trecho.get("fim_s", b_catalogo))

    a = a_catalogo if inicio is None else float(inicio)
    b = b_catalogo if fim is None else float(fim)
    a = max(0.0, min(a, duracao_arquivo))
    b = max(0.0, min(b, duracao_arquivo))
    if b - a < 0.2:
        a, b = 0.0, min(10.0, duracao_arquivo)
    return a, b


def escolher_trecho_melodico(sinal, fs, cfg, janela=None, inicio_min=None,
                             inicio_max=None, passo=None):
    """Escolhe a janela com melhor equilíbrio entre variedade e estabilidade.

    Usa a mesma análise de f0 do pipeline (só que no áudio inteiro) e conta
    notas distintas, trocas reais de nota e duração mediana dentro de cada
    janela candidata. Serve para o guzheng, cuja introdução é um trêmolo único
    de ~4 s: ali há poucas notas distintas, então a pontuação cai.
    """
    duracao = sinal.size / float(fs)
    janela = float(cfg.get("auto_trecho_janela", 10.0) if janela is None
                   else janela)
    inicio_min = float(cfg.get("auto_trecho_inicio_min", 10.0)
                       if inicio_min is None else inicio_min)
    inicio_max = float(cfg.get("auto_trecho_inicio_max", 38.0)
                       if inicio_max is None else inicio_max)
    passo = float(cfg.get("auto_trecho_passo", 0.5) if passo is None else passo)
    inicio_max = min(inicio_max, duracao - janela)
    if inicio_max <= inicio_min:
        return None

    n_win = int(cfg["n_win"])
    n_fft = int(cfg["n_fft"])
    hop = int(cfg["hop"])
    f, t, Zxx = calcular_stft(sinal, fs=fs, n_win=n_win, n_fft=n_fft, hop=hop)
    mag = np.abs(Zxx)
    mag_harmonica = espectro_harmonico(mag, kernel_t=cfg["kernel_t"],
                                       kernel_f=cfg["kernel_f"])
    mag_efetivo, mag_ataque = magnitude_com_ataque(
        mag_harmonica, cfg["peso_ataque"])
    df = fs / float(n_fft)

    f_min = float(cfg["f_min"] if cfg.get("f_min") is not None else 270.0)
    f_max = float(cfg["f_max"] if cfg.get("f_max") is not None else 1200.0)
    grid = grade_candidatos(f_min, f_max)
    f0, _pico_db, _contraste, _S = estimar_f0(
        mag_efetivo, mag_ataque, grid, df, cfg)
    validas = np.isfinite(f0)

    midi = np.where(validas,
                    69.0 + 12.0 * np.log2(np.where(validas, f0, 1.0) / A4_HZ),
                    np.nan)
    midi_suave = suavizar_midi(midi, validas, cfg["mediana_quadros"])
    segmentos = segmentar(midi_suave, t, hop=hop, fs=fs,
                          duracao_minima=cfg["duracao_minima"],
                          duracao=duracao)
    notas = construir_notas(segmentos, midi_suave, f0, t, duracao,
                            hop=hop, fs=fs)

    avaliacoes = []
    for inicio in np.arange(inicio_min, inicio_max + 1e-9, passo):
        fim = inicio + janela
        dentro = sorted(
            (nota for nota in notas
             if nota["t_fim"] > inicio and nota["t_inicio"] < fim),
            key=lambda nota: nota["t_inicio"])
        if not dentro:
            continue
        distintas = len({nota["nota_cifra"] for nota in dentro})
        trocas = sum(1 for a, b in zip(dentro, dentro[1:])
                     if a["nota_cifra"] != b["nota_cifra"])
        duracoes = [nota["duracao"] for nota in dentro]
        mediana_duracao = float(np.median(duracoes))
        fracao_estavel = float(np.mean(np.asarray(duracoes) >= 0.18))
        # Variedade manda; estabilidade desempata contra trêmolo e arpejo
        # parado (notas longas e sem trocas reais).
        pontuacao = (3.0 * distintas + 1.0 * trocas + 0.1 * len(dentro)
                     + 2.0 * mediana_duracao + 1.5 * fracao_estavel)
        avaliacoes.append((pontuacao, float(inicio), float(fim),
                           distintas, trocas, len(dentro), mediana_duracao))

    if not avaliacoes:
        return None

    avaliacoes.sort(key=lambda item: item[0], reverse=True)
    escolhido = avaliacoes[0]

    print(f"[trecho] janela melódica escolhida: {escolhido[1]:.1f}–"
          f"{escolhido[2]:.1f} s ({escolhido[3]} notas distintas, "
          f"{escolhido[4]} trocas, mediana {escolhido[6]:.2f} s)")
    for item in avaliacoes[:5]:
        print(f"         {item[1]:5.1f}–{item[2]:5.1f} s | "
              f"score {item[0]:6.1f} | distintas {item[3]} | "
              f"trocas {item[4]} | notas {item[5]} | "
              f"mediana {item[6]:.2f} s")
    return escolhido[1], escolhido[2]


def processar(nome, caminho_audio, meta, cfg, nome_saida=None, gravar=True):
    """Roda todo o pipeline e, por padrão, grava as saídas da música.

    ``gravar=False`` é usado pela auditoria antes/depois: calcula tudo sem
    tocar nas pastas de saída.
    """
    print("\n" + "=" * 88)
    print(f"MÚSICA: {nome}")
    if meta.get("titulo_video"):
        print(f"        {meta['titulo_video']}")
    print("=" * 88)
    print(f"Perfil ........: {cfg['nome']} | n_win={cfg['n_win']} -> "
          f"n_fft={cfg['n_fft']} | hop={cfg['hop']} | "
          f"{cfg['n_harmonicos']} harm. | beta={cfg['peso_ataque']}")
    if cfg.get("voz_superior_db"):
        print(f"Voz superior ..: margem {cfg['voz_superior_db']:.0f} dB")

    sinal_completo, fs = carregar_audio(caminho_audio)
    duracao_arquivo = sinal_completo.size / float(fs)

    a, b = None, None
    if (cfg.get("auto_trecho_melodico")
            and cfg.get("inicio") is None and cfg.get("fim") is None):
        escolha = escolher_trecho_melodico(sinal_completo, fs, cfg)
        if escolha is not None:
            a, b = escolha
    if a is None:
        a, b = resolver_trecho(meta, duracao_arquivo, cfg.get("inicio"),
                               cfg.get("fim"))
    trecho = sinal_completo[int(round(a * fs)):int(round(b * fs))]
    duracao = trecho.size / float(fs)
    if trecho.size < int(cfg["n_win"]):
        trecho = np.pad(trecho, (0, int(cfg["n_win"]) - trecho.size))

    if cfg.get("f_min") is not None:
        f_banda = float(cfg["f_min"])
    else:
        f_banda = float(meta.get("f_min", 200.0))
    if cfg.get("f_max") is not None:
        f_banda_max = float(cfg["f_max"])
    else:
        f_banda_max = float(meta.get("f_max", 1200.0))
    f_min = f_banda
    f_max = float(min(f_banda_max, fs / 2.0))
    if f_max <= f_min:
        raise ValueError(f"banda inválida: {f_min}–{f_max} Hz")

    print(f"Duração .......: {duracao:.2f} s | trecho {a:.2f}–{b:.2f} s")
    print(f"Banda alvo ....: {f_min:.0f}–{f_max:.0f} Hz")

    n_win = int(cfg["n_win"])
    n_fft = int(cfg["n_fft"])
    hop = int(cfg["hop"])

    # 1) STFT (janela curta + zero-padding) + HPSS
    f, t, Zxx = calcular_stft(trecho, fs=fs, n_win=n_win, n_fft=n_fft, hop=hop)
    mag = np.abs(Zxx)

    gate = np.ones(mag.shape[1], dtype=bool)
    if cfg.get("razao_banda_grave_db") is not None:
        banda = (f >= f_min) & (f <= f_max)
        graves = (f >= 60.0) & (f <= max(61.0, f_min - 20.0))
        if banda.any() and graves.any():
            e_banda = np.sum(mag[banda, :] ** 2, axis=0)
            e_graves = np.sum(mag[graves, :] ** 2, axis=0)
            razao_db = 10.0 * np.log10(
                (e_banda + 1e-20) / (e_graves + 1e-20))
            gate = razao_db >= float(cfg["razao_banda_grave_db"])
            print(f"[gate] {100.0 * gate.mean():.1f}% dos quadros passam no "
                  f"critério melodia/graves >= {cfg['razao_banda_grave_db']:.1f} dB")

    mag_harmonica = espectro_harmonico(mag, kernel_t=cfg["kernel_t"],
                                       kernel_f=cfg["kernel_f"])
    mag_efetivo, mag_ataque = magnitude_com_ataque(
        mag_harmonica, cfg["peso_ataque"])
    df = fs / float(n_fft)

    # 2) Saliência (com ênfase de ataque) e f0
    grid = grade_candidatos(f_min, f_max)
    f0, pico_db, contraste_db, S = estimar_f0(
        mag_efetivo, mag_ataque, grid, df, cfg)
    validas = np.isfinite(f0) & gate

    # 2b) Afinação de referência (A4 efetivo da gravação): passagem prévia
    # em 440 Hz e uma votação por nota (notas longas não dominam).
    if cfg.get("calibrar_afinacao", True):
        midi440 = np.where(
            validas,
            69.0 + 12.0 * np.log2(np.where(validas, f0, 1.0) / A4_HZ),
            np.nan,
        )
        suave440 = suavizar_midi(midi440, validas, cfg["mediana_quadros"])
        segs440 = segmentar(suave440, t, hop=hop, fs=fs,
                            duracao_minima=cfg["duracao_minima"],
                            duracao=duracao)
        notas440 = construir_notas(segs440, suave440, f0, t, duracao,
                                   hop=hop, fs=fs, a4=A4_HZ)
        estimativa = estimar_afinacao_notas(notas440)
        if estimativa is None:
            delta_afinacao, a4_estimado = 0.0, A4_HZ
        else:
            delta_afinacao, a4_estimado = estimativa
    else:
        a4_estimado = float(cfg.get("a4_fixo") or A4_HZ)
        delta_afinacao = 1200.0 * math.log2(a4_estimado / A4_HZ)
    print(f"[afinação] A4 = {a4_estimado:.2f} Hz "
          f"({delta_afinacao:+.1f} cents vs 440)")

    midi = np.where(
        validas,
        69.0 + 12.0 * np.log2(np.where(validas, f0, 1.0) / a4_estimado),
        np.nan,
    )

    # 3) Suavização + segmentação (sem atravessar pausas)
    midi_suave = suavizar_midi(midi, validas, cfg["mediana_quadros"])
    segmentos = segmentar(midi_suave, t, hop=hop, fs=fs,
                          duracao_minima=cfg["duracao_minima"],
                          duracao=duracao)
    notas = construir_notas(segmentos, midi_suave, f0, t, duracao,
                            hop=hop, fs=fs, a4=a4_estimado)

    # 4) Máscara dinâmica + isolamento (fase preservada)
    mascara = mascara_harmonica_dinamica(f, f0, validas, cfg["n_harmonicos"])
    isolada = reconstruir_istft(Zxx * mascara, trecho.size, fs=fs,
                                n_win=n_win, n_fft=n_fft, hop=hop)
    foco = reconstruir_istft(
        Zxx * (mascara + 0.125 * (1.0 - mascara)), trecho.size, fs=fs,
        n_win=n_win, n_fft=n_fft, hop=hop)

    # 5) Síntese e auditoria
    sintese = sintetizar_notas(notas, duracao, fs=fs)
    if sintese.size < trecho.size:
        sintese = np.pad(sintese, (0, trecho.size - sintese.size))

    # 6) Métricas
    resumo = calcular_resumo(notas, midi_suave, duracao, trecho, isolada,
                             contraste_db, validas)
    resumo["a4_estimado_hz"] = float(a4_estimado)
    resumo["desvio_afinacao_cents"] = float(delta_afinacao)

    # 7) Saídas
    pasta = DIR_MODULO / (nome_saida or nome)
    if gravar:
        pasta.mkdir(parents=True, exist_ok=True)

        salvar_wav(pasta / "01_original.wav", trecho, fs=fs)
        salvar_wav(pasta / "02_nota_isolada.wav", isolada, fs=fs)
        salvar_wav(pasta / "03_nota_em_foco.wav", foco, fs=fs)
        salvar_wav(pasta / "04_notas_detectadas_sintese.wav", sintese, fs=fs)
        salvar_estereo(pasta / "05_verificacao_estereo.wav", trecho, sintese,
                       fs=fs)

    info = {
        "musica": nome,
        "perfil": cfg["nome"],
        "titulo_video": meta.get("titulo_video", ""),
        "canal": meta.get("canal", ""),
        "url_youtube": meta.get("url_youtube", ""),
        "arquivo": _caminho_relativo(caminho_audio),
        "inicio": a,
        "fim": b,
        "duracao": duracao,
        "f_min": f_min,
        "f_max": f_max,
        "a4_estimado_hz": float(a4_estimado),
        "desvio_afinacao_cents": float(delta_afinacao),
        "calibrada": bool(cfg.get("calibrar_afinacao", True)),
        "gerado_em": dt.datetime.now().isoformat(timespec="seconds"),
    }

    texto_relatorio = montar_relatorio(info, notas, resumo, cfg)
    validacao = None
    if nome == "fur_elise_piano":
        validacao = comparar_com_esperado(notas, ESPERADO_FUR_ELISE)
        texto_relatorio += "\n\n" + "\n".join(linhas_validacao(validacao))
    if gravar:
        (pasta / "sequencia_notas.txt").write_text(
            texto_relatorio, encoding="utf-8")
        salvar_csv(pasta / "sequencia_notas.csv", notas)

    curva_f0 = [
        {"t_s": round(float(t[k]), 4),
         "freq_hz": (round(float(f0[k]), 3) if np.isfinite(f0[k]) else None),
         "midi": (round(float(midi[k]), 3) if np.isfinite(midi[k]) else None),
         "saliencia_db": round(float(pico_db[k]), 3),
         "valida": bool(validas[k])}
        for k in range(len(t))
    ]

    dados_json = {
        **{chave: valor for chave, valor in info.items()},
        "banda_alvo_hz": [f_min, f_max],
        "afinacao": {
            "calibrada": bool(cfg.get("calibrar_afinacao", True)),
            "a4_estimado_hz": float(a4_estimado),
            "desvio_vs_440_cents": float(delta_afinacao),
        },
        "parametros": {
            "fs_hz": fs,
            "n_win": n_win,
            "n_fft": n_fft,
            "hop_amostras": hop,
            "janela": JANELA,
            "delta_f_hz": df,
            "hpss_kernel_t": cfg["kernel_t"],
            "hpss_kernel_f": cfg["kernel_f"],
            "n_harmonicos": cfg["n_harmonicos"],
            "alpha": cfg["alpha"],
            "peso_ataque": cfg["peso_ataque"],
            "razao_subharmonico": cfg["razao_sub"],
            "penalidade_subharmonico": cfg["penalidade_sub"],
            "ataque_ratio": cfg["ataque_ratio"],
            "voz_superior_db": cfg["voz_superior_db"],
            "penalidade_salto_db": float(cfg.get("penalidade_salto") or 0.0),
            "resolucao_cents": RESOLUCAO_CENTS,
            "limiar_db": cfg["limiar_db"],
            "mediana_quadros": cfg["mediana_quadros"],
            "duracao_minima_nota_s": cfg["duracao_minima"],
            "a4_hz": A4_HZ,
            "a4_estimado_hz": float(a4_estimado),
        },
        "resumo": resumo,
        "sequencia_cifras": [nota["nota_cifra"] for nota in notas],
        "sequencia_pt": [nota["nota_pt"] for nota in notas],
        "notas": _notas_json(notas),
        "curva_f0": curva_f0,
    }
    if validacao is not None:
        dados_json["validacao"] = validacao
    if gravar:
        (pasta / "notas_detectadas.json").write_text(
            json.dumps(json_seguro(dados_json), ensure_ascii=False, indent=2),
            encoding="utf-8")

        plotar_painel(pasta / "painel_deteccao.png", nome, trecho, isolada, f,
                      t, Zxx, f0, validas, notas, duracao, f_min, f_max,
                      resumo, cfg, fs=fs)

    print(f"[stft] {len(t)} quadros | f0 válido em "
          f"{100.0 * validas.mean():.1f}% | {len(notas)} notas")
    if notas:
        print("[sequência] " + " -> ".join(nota["nota_cifra"] for nota in notas))
    print(f"[métricas] cobertura {fmt(resumo['cobertura_pct'], 1)}% | "
          f"desvio {fmt(resumo['desvio_medio_abs_cents'], 1)} cents | "
          f"estab. {fmt(resumo['estabilidade_pct'], 1)}% | "
          f"nitidez {fmt(resumo['contraste_db'], 1)} dB | "
          f"removida {fmt(resumo['energia_removida_db'], 1)} dB")
    print(f"[saída] {pasta}")

    return {
        "musica": nome,
        "pasta": str(pasta),
        "perfil": cfg["nome"],
        "inicio": float(a),
        "fim": float(b),
        "resumo": resumo,
        "notas": notas,
        "sequencia_cifras": [nota["nota_cifra"] for nota in notas],
        "sequencia_pt": [nota["nota_pt"] for nota in notas],
        "validacao": validacao,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def montar_parser():
    epilogo = __doc__.split("Uso\n---")[-1]
    if epilogo.strip().startswith("::"):
        epilogo = epilogo.strip()[2:].lstrip("\n")

    parser = argparse.ArgumentParser(
        description="Detecta e isola a nota principal com PDS clássico.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilogo,
    )
    parser.add_argument(
        "--musicas", nargs="+", default=list(MUSICAS_PADRAO),
        metavar="NOME",
        help="faixas do catálogo a processar (padrão: as 5 do experimento)",
    )
    parser.add_argument(
        "--arquivo", default=None,
        help="WAV avulso (ignora --musicas)",
    )
    parser.add_argument("--inicio", type=float, default=None,
                        help="início do trecho em segundos")
    parser.add_argument("--fim", type=float, default=None,
                        help="fim do trecho em segundos")
    parser.add_argument("--fmin", type=float, default=None,
                        help="limite inferior da banda-alvo (Hz)")
    parser.add_argument("--fmax", type=float, default=None,
                        help="limite superior da banda-alvo (Hz)")
    parser.add_argument("--nome-saida", default=None,
                        help="nome da pasta de saída (padrão: nome da música)")
    parser.add_argument(
        "--perfil", choices=["auto", "padrao", "piano"], default="auto",
        help="preset de parâmetros: auto (piano para fur_elise_piano), "
             "padrao ou piano (padrão: auto)")
    parser.add_argument("--limiar-db", type=float, default=None,
                        help="limiar de silêncio em dB (padrão do perfil)")
    parser.add_argument("--alpha", type=float, default=None,
                        help="peso entre harmônicos (padrão do perfil)")
    parser.add_argument("--harmonics", type=int, default=None,
                        help="número de harmônicos somados (padrão do perfil)")
    parser.add_argument("--peso-ataque", type=float, default=None,
                        help="beta da ênfase de ataque (0 desliga; padrão do perfil)")
    parser.add_argument("--penalidade-salto", type=float, default=None,
                        help="peso (dB/semitom) da continuidade DP; 0 desliga "
                             "(padrão do perfil; guzheng usa 0,45)")
    parser.add_argument("--sem-comparacao", action="store_true",
                        help="não reexecuta a auditoria antes/depois do guzheng")
    parser.add_argument("--n-win", type=int, default=None,
                        help="tamanho da janela da STFT (padrão do perfil)")
    parser.add_argument("--n-fft", type=int, default=None,
                        help="tamanho da FFT / zero-padding (padrão do perfil)")
    parser.add_argument("--hop", type=int, default=None,
                        help="hop da STFT em amostras (padrão do perfil)")
    parser.add_argument("--hpss-kernel-t", type=int, default=None,
                        help="mediana temporal do HPSS (padrão do perfil)")
    parser.add_argument("--mediana-quadros", type=int, default=None,
                        help="janela da mediana temporal (padrão do perfil)")
    parser.add_argument("--min-dur", type=float, default=None,
                        help="duração mínima de uma nota, em s (padrão do perfil)")
    parser.add_argument("--voz-superior-db", type=float, default=None,
                        help="margem (dB) para escolher o pico agudo; 0 desliga "
                             "(padrão do perfil)")
    parser.add_argument("--ataque-ratio", type=float, default=None,
                        help="razão ataque(2f)/ataque(f) para favorecer a oitava "
                             "superior (padrão do perfil)")
    parser.add_argument("--razao-banda-grave-db", type=float, default=None,
                        help="gate opcional: exige melodia X dB acima dos graves "
                             "[60, f_min-20] Hz (padrão do perfil)")
    parser.add_argument("--calibrar-afinacao",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="estima o A4 efetivo da gravação (padrão: ligado)")
    parser.add_argument("--a4-fixo", type=float, default=None,
                        help="usa um A4 fixo e desliga a calibração (ex.: 440.0)")
    return parser


def perfil_musica(nome, args):
    """Monta o perfil efetivo: preset automático por música + overrides da CLI."""
    if args.perfil == "padrao":
        base = PERFIL_PADRAO
    elif args.perfil == "piano":
        base = PERFIL_PIANO
    else:
        base = PERFIS_POR_MUSICA.get(nome, PERFIL_PADRAO)
    cfg = dict(base)

    overrides = {
        "inicio": args.inicio,
        "fim": args.fim,
        "f_min": args.fmin,
        "f_max": args.fmax,
        "n_win": args.n_win,
        "n_fft": args.n_fft,
        "hop": args.hop,
        "kernel_t": args.hpss_kernel_t,
        "n_harmonicos": args.harmonics,
        "alpha": args.alpha,
        "peso_ataque": args.peso_ataque,
        "mediana_quadros": args.mediana_quadros,
        "duracao_minima": args.min_dur,
        "limiar_db": args.limiar_db,
        "voz_superior_db": args.voz_superior_db,
        "ataque_ratio": args.ataque_ratio,
        "razao_banda_grave_db": args.razao_banda_grave_db,
        "penalidade_salto": args.penalidade_salto,
    }
    for chave, valor in overrides.items():
        if valor is not None:
            cfg[chave] = valor

    if args.a4_fixo is not None:
        cfg["a4_fixo"] = float(args.a4_fixo)
        cfg["calibrar_afinacao"] = False
    if args.calibrar_afinacao is False:
        cfg["calibrar_afinacao"] = False
    return cfg


def metricas_saltos(notas):
    """Fração das transições com |Δmidi| >= 7 e >= 12, e o salto máximo."""
    midis = np.asarray([nota["midi"] for nota in notas], dtype=float)
    if midis.size < 2:
        return 0.0, 0.0, 0
    delta = np.abs(np.diff(midis))
    return (100.0 * float(np.mean(delta >= 7.0)),
            100.0 * float(np.mean(delta >= 12.0)),
            int(delta.max()))


def imprimir_comparacao_mo_li(antes, depois):
    """Tabela antes/depois da auditoria do guzheng."""
    saltos_antes = metricas_saltos(antes["notas"])
    saltos_depois = metricas_saltos(depois["notas"])

    def linha(rotulo, valor_antes, valor_depois):
        return [rotulo, valor_antes, valor_depois]

    resumo_antes = antes["resumo"]
    resumo_depois = depois["resumo"]
    print("\n" + "=" * 88)
    print("AUDITORIA MO LI HUA: ANTES vs. DEPOIS")
    print("=" * 88)
    imprimir_tabela(
        ["métrica", "antes (270–1200 Hz)", "depois (380–920 Hz + DP)"],
        [
            linha("trecho (s)",
                  f"{antes['inicio']:.1f}–{antes['fim']:.1f}",
                  f"{depois['inicio']:.1f}–{depois['fim']:.1f}"),
            linha("total de notas", resumo_antes["n_notas"],
                  resumo_depois["n_notas"]),
            linha("estabilidade (%)",
                  fmt(resumo_antes["estabilidade_pct"], 1),
                  fmt(resumo_depois["estabilidade_pct"], 1)),
            linha("saltos >= 7 semitons (%)",
                  fmt(saltos_antes[0], 1), fmt(saltos_depois[0], 1)),
            linha("saltos >= 12 semitons (%)",
                  fmt(saltos_antes[1], 1), fmt(saltos_depois[1], 1)),
            linha("salto máximo (semitons)", saltos_antes[2],
                  saltos_depois[2]),
            linha("fração de energia na nota (%)",
                  fmt(resumo_antes["fracao_energia_nota_pct"], 1),
                  fmt(resumo_depois["fracao_energia_nota_pct"], 1)),
            linha("desvio calibrado (cents)",
                  fmt(resumo_antes["desvio_medio_abs_cents"], 2),
                  fmt(resumo_depois["desvio_medio_abs_cents"], 2)),
            linha("A4 estimado (Hz)",
                  fmt(resumo_antes["a4_estimado_hz"], 2),
                  fmt(resumo_depois["a4_estimado_hz"], 2)),
        ],
    )
    print("\nSequência depois:")
    print("  " + " -> ".join(depois["sequencia_cifras"]))


def main(argv=None):
    parser = montar_parser()
    args = parser.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    catalogo = carregar_catalogo()
    musicas_meta = catalogo.get("musicas", {})

    print("=" * 88)
    print("DETECÇÃO E FOCO DA NOTA PRINCIPAL — PDS CLÁSSICO")
    print("=" * 88)
    print(f"Raiz ............ {RAIZ}")
    print(f"Saída ........... {DIR_MODULO}")
    print("Perfis .......... presets por música + overrides da CLI")
    calibrada = (args.a4_fixo is None and args.calibrar_afinacao)
    print(f"Calibração ...... {'ligada (A4 automático)' if calibrada else 'desligada'}")
    print("=" * 88)

    resultados = []
    if args.arquivo:
        caminho = Path(args.arquivo)
        if not caminho.is_absolute() and not caminho.exists():
            caminho = RAIZ / args.arquivo
        if not caminho.exists():
            parser.error(f"arquivo não encontrado: {args.arquivo}")
        caminho = caminho.resolve()
        nome = caminho.stem
        meta = musicas_meta.get(nome, {})
        cfg = perfil_musica(nome, args)
        try:
            resultados.append(processar(
                nome, caminho, meta, cfg, nome_saida=args.nome_saida))
        except Exception as exc:
            print(f"\n[erro] {nome}: {type(exc).__name__}: {exc}")
            import traceback
            traceback.print_exc()
    else:
        desconhecidas = [m for m in args.musicas if m not in musicas_meta]
        if desconhecidas:
            parser.error("música(s) desconhecida(s): "
                         + ", ".join(desconhecidas)
                         + ". Use: " + ", ".join(sorted(musicas_meta)))

        if args.nome_saida and len(args.musicas) > 1:
            print("[aviso] --nome-saida ignorado ao processar várias músicas.")

        for nome in args.musicas:
            meta = musicas_meta[nome]
            caminho = RAIZ / meta.get("arquivo", f"audios_teste/{nome}.wav")
            if not caminho.exists():
                print(f"\n[ignorado] {nome}: {caminho} não existe.")
                continue

            nome_saida = args.nome_saida
            if nome_saida is None and (args.inicio is not None
                                       or args.fim is not None):
                a = 0.0 if args.inicio is None else args.inicio
                b = "fim" if args.fim is None else f"{args.fim:g}"
                nome_saida = f"{nome}_{a:g}-{b}s"

            cfg = perfil_musica(nome, args)
            try:
                resultados.append(processar(
                    nome, caminho, meta, cfg, nome_saida=nome_saida))
            except Exception as exc:
                print(f"\n[erro] {nome}: {type(exc).__name__}: {exc}")
                import traceback
                traceback.print_exc()

    if not resultados:
        print("\nNenhuma música processada.")
        return 1

    # --- Tabela comparativa final -------------------------------------------
    print("\n" + "=" * 112)
    print("COMPARAÇÃO FINAL")
    print("=" * 112)
    imprimir_tabela(
        ["música", "trecho (s)", "A4 (Hz)", "notas", "cob. (%)",
         "desvio 440 (cents)", "desvio calib. (cents)", "estab. (%)",
         "removida (dB)"],
        [[r["musica"], f"{r['inicio']:.1f}–{r['fim']:.1f}",
          fmt(r["resumo"].get("a4_estimado_hz"), 1),
          r["resumo"]["n_notas"],
          fmt(r["resumo"]["cobertura_pct"], 1),
          fmt(r["resumo"].get("desvio_medio_abs_cents_440"), 1),
          fmt(r["resumo"]["desvio_medio_abs_cents"], 1),
          fmt(r["resumo"]["estabilidade_pct"], 1),
          fmt(r["resumo"]["energia_removida_db"], 1)]
         for r in resultados],
    )

    print("\nSequências detectadas:")
    for r in resultados:
        sequencia = " -> ".join(r["sequencia_cifras"]) or "(vazia)"
        marca = ""
        if r.get("validacao"):
            marca = (f"   [LCS {r['validacao']['recuperadas']}/"
                     f"{r['validacao']['total_esperado']}]")
        print(f"  {r['musica']:<24} {sequencia}{marca}")

    for r in resultados:
        if r.get("validacao"):
            print()
            for linha in linhas_validacao(r["validacao"]):
                print(linha)

    if not args.sem_comparacao:
        alvo = next((r for r in resultados
                     if r["musica"] == "mo_li_hua_guzheng"), None)
        if alvo is not None:
            meta_moli = musicas_meta.get("mo_li_hua_guzheng", {})
            caminho_moli = RAIZ / meta_moli.get(
                "arquivo", "audios_teste/mo_li_hua_guzheng.wav")
            if caminho_moli.exists():
                with contextlib.redirect_stdout(io.StringIO()):
                    antes = processar("mo_li_hua_guzheng", caminho_moli,
                                      meta_moli, dict(PERFIL_MOLI_LEGADO),
                                      gravar=False)
                imprimir_comparacao_mo_li(antes, alvo)

    # Consistência interna (não substitui escuta/partitura).
    def consistencia(r):
        s = r["resumo"]
        desvio = s["desvio_medio_abs_cents"]
        bonus = max(0.0, 100.0 - 2.0 * desvio) if np.isfinite(desvio) else 0.0
        cob = s["cobertura_pct"] if np.isfinite(s["cobertura_pct"]) else 0.0
        est = s["estabilidade_pct"] if np.isfinite(s["estabilidade_pct"]) else 0.0
        return 0.45 * cob + 0.35 * est + 0.20 * bonus

    ranking = sorted(resultados, key=consistencia, reverse=True)
    print("\nConsistência interna (cobertura + estabilidade + afinação):")
    for posicao, r in enumerate(ranking, start=1):
        print(f"  {posicao}. {r['musica']:<24} {consistencia(r):5.1f}")
    print("  (mede a consistência do rastreamento, não se a nota é de fato a")
    print("   melodia: em trechos polifônicos o acompanhamento pode dominar.)")

    print("\nArquivos por música em: " + str(DIR_MODULO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
