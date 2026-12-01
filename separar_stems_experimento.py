#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
separar_stems_experimento.py
============================

Experimento LOCAL de separação por fonte nas faixas já baixadas em
``audios_teste/``. Este arquivo é independente do notebook oficial
``P3_Equipe4_NotasMelodia.ipynb``: nada aqui é importado pelo Colab, então a
reprodutibilidade da entrega continua intacta.

O que o script faz
------------------
Para cada música escolhida, cria::

    stems_separados/<musica>/
        pds_classico/             # STFT Hann 50% + HPSS + máscaras cossenoidais
            01_original.wav
            02_so_percussao.wav
            03_so_baixo_graves.wav
            04_so_melodia_alvo.wav
            05_so_agudos_residuo.wav
        nmf_espectrograma/        # NMF (K=4, KL, numpy puro) sobre a magnitude harmônica
            comp_1_grave.wav
            comp_2_medio_grave.wav
            comp_3_medio_agudo.wav
            comp_4_agudo.wav
            bases_nmf.png
        demucs_neural/            # opcional (pip install demucs)
            so_voz.wav
            so_bateria.wav
            so_baixo.wav
            so_instrumentos_melodia.wav
            so_flauta_melodia_filtrada.wav   # só kung_fu_fighting_intro
        comparativo_separacao.png
        resumo_notas.json

No fim, gera também ``stems_separados/comparativo_geral.csv`` e imprime a
tabela consolidada no terminal.

Detecção de notas
-----------------
Usa a MESMA função do notebook (STFT 4096 / Hann / 50%, pico espectral dentro
da banda ou HPS). Para comparar os métodos de igual para igual, o HPS é usado
em TODAS as versões (mistura, PDS, NMF e Demucs), sempre com a busca de f0
restrita a ``[f_min, f_max]``. O HPS evita o erro clássico de oitava/quinta
quando o harmônico fica mais forte que a fundamental.

A avaliação roda apenas no subtrecho icônico de 10 s registrado em
``audios_teste/catalogo_musicas.json`` (primeiro ``subtrechos_iconicos``).

Métricas
--------
* ``estabilidade_pct`` — % de janelas válidas consecutivas com a mesma nota
  (mesma definição do notebook).
* ``cobertura_pct`` — % das janelas do trecho em que alguma nota foi
  detectada. É o contrapeso da estabilidade: um stem quase mudo pode parecer
  "estável" só porque poucas janelas sobreviveram, então o ranking final
  compara apenas métodos que cobrem >= 90 % do trecho.
* ``energia_removida_db`` e ``pureza_banda_pct`` — quanto de energia saiu e
  quanto da energia restante está na banda-alvo.
* Componente NMF escolhido: maior energia dentro da banda entre os
  componentes com pureza de banda >= 20 %.

Uso
---
::

    # modos clássicos nas 5 faixas (padrão: apenas pds)
    python separar_stems_experimento.py --modo pds nmf

    # faixas específicas
    python separar_stems_experimento.py --musicas kung_fu_fighting_intro pink_panther_sax

    # todos os modos (demucs avisa e segue se não estiver instalado)
    python separar_stems_experimento.py --modo todos

No Windows, com o virtualenv do projeto::

    .venv\\Scripts\\python.exe separar_stems_experimento.py --modo pds nmf

Dependências obrigatórias: numpy, scipy, matplotlib.
Opcional: torch + demucs (apenas para ``--modo demucs``/``todos``).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import median_filter

# ---------------------------------------------------------------------------
# Configuração geral (mesmos parâmetros do notebook, quando aplicável)
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
DIR_AUDIOS = RAIZ / "audios_teste"
DIR_SAIDA = RAIZ / "stems_separados"
ARQ_CATALOGO = DIR_AUDIOS / "catalogo_musicas.json"

FS = 16000
N_FFT = 4096
OVERLAP = 2048
JANELA = "hann"
LIMIAR_DB = -60.0
A4_HZ = 440.0
SEED = 42

KERNEL_H = 9
KERNEL_P = 17
POTENCIA_HPSS = 2.0
RAMPA_HZ = 30.0

NMF_K = 4
NMF_ITERACOES = 200
NMF_EPS = 1e-10

NOMES_NOTAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

#: Faixas pedidas no experimento. A banda vem daqui (não do catálogo) para
#: que o teste seja exatamente o combinado.
MUSICAS = {
    "pink_panther_sax": {
        "f_min": 250.0, "f_max": 1100.0,
        "descricao": "saxofone (tema Pink Panther)",
    },
    "dizi_flute_chinese": {
        "f_min": 400.0, "f_max": 2000.0,
        "descricao": "flauta chinesa dizi",
    },
    "mo_li_hua_guzheng": {
        "f_min": 200.0, "f_max": 1200.0,
        "descricao": "guzheng (Mo Li Hua)",
    },
    "fur_elise_piano": {
        "f_min": 200.0, "f_max": 1200.0,
        "descricao": "piano (Für Elise)",
    },
    "kung_fu_fighting_intro": {
        "f_min": 400.0, "f_max": 1800.0,
        "descricao": "voz/instrumento vs. acompanhamento (Kung Fu Fighting)",
    },
}

#: Nome amigável de cada fonte do htdemucs.
FONTES_DEMUCS = {
    "vocals": ("so_voz.wav", "voz"),
    "drums": ("so_bateria.wav", "bateria"),
    "bass": ("so_baixo.wav", "baixo"),
    "other": ("so_instrumentos_melodia.wav", "instrumentos/melodia"),
}


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def imprimir_tabela(cabecalho, linhas):
    """Tabela de texto alinhada (mesmo formato usado no notebook)."""
    linhas = [tuple(str(valor) for valor in linha) for linha in linhas]
    cabecalho = tuple(str(coluna) for coluna in cabecalho)
    larguras = []
    for i, coluna in enumerate(cabecalho):
        largura = len(coluna)
        for linha in linhas:
            largura = max(largura, len(linha[i]))
        larguras.append(largura)

    separador = " | "
    print(separador.join(cabecalho[i].center(larguras[i]) for i in range(len(cabecalho))))
    print("-+-".join("-" * largura for largura in larguras))
    for linha in linhas:
        print(separador.join(linha[i].center(larguras[i]) for i in range(len(cabecalho))))


def formatar_numero(valor, casas=2, sinal=False):
    """Formata float de forma segura (NaN -> '—')."""
    try:
        valor = float(valor)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(valor):
        return "—"
    return f"{valor:+.{casas}f}" if sinal else f"{valor:.{casas}f}"


def salvar_wav(caminho, sinal, fs=FS):
    """Salva PCM 16 bits mono. Só reescala se houver risco de clipping."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    sinal = np.asarray(sinal, dtype=float).ravel()
    pico = float(np.max(np.abs(sinal))) if sinal.size else 0.0
    if pico > 0.999:
        sinal = sinal / pico * 0.99
    wavfile.write(str(caminho), int(fs), (np.clip(sinal, -1.0, 1.0) * 32767.0).astype(np.int16))
    return caminho


def carregar_audio(caminho, fs_alvo=FS):
    """Lê WAV, converte para mono, reamostra para 16 kHz e normaliza o pico.

    Mesmo padrão de aquisição do notebook: DC removido e pico em 0.95.
    """
    sr, dados = wavfile.read(str(caminho))
    dados = np.asarray(dados)
    if dados.ndim > 1:
        dados = dados.mean(axis=1)
    if np.issubdtype(dados.dtype, np.integer):
        dados = dados.astype(np.float64) / float(np.iinfo(dados.dtype).max)
    else:
        dados = dados.astype(np.float64)

    if abs(sr - fs_alvo) > 1e-9:
        divisor = math.gcd(int(sr), int(fs_alvo))
        dados = signal.resample_poly(dados, fs_alvo // divisor, sr // divisor)

    dados = dados - float(np.mean(dados))
    pico = float(np.max(np.abs(dados))) if dados.size else 0.0
    if pico > 0:
        dados = dados / pico * 0.95
    return dados.astype(np.float64), int(fs_alvo)


def carregar_catalogo():
    if not ARQ_CATALOGO.exists():
        print(f"[aviso] catálogo ausente: {ARQ_CATALOGO}")
        return {}
    try:
        return json.loads(ARQ_CATALOGO.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[aviso] catálogo inválido ({exc}); seguindo sem metadados.")
        return {}


def json_seguro(valor):
    """Converte tipos numpy para tipos serializáveis em JSON."""
    if isinstance(valor, dict):
        return {str(k): json_seguro(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [json_seguro(v) for v in valor]
    if isinstance(valor, (np.integer,)):
        return int(valor)
    if isinstance(valor, (np.floating,)):
        valor = float(valor)
    if isinstance(valor, float) and not math.isfinite(valor):
        return None
    return valor


# ---------------------------------------------------------------------------
# PDS base: notas, STFT e ISTFT (mesmas funções do notebook)
# ---------------------------------------------------------------------------
def freq_para_nota(freq, a4=A4_HZ):
    """Converte frequência em nome de nota temperada ('C4', 'F#3')."""
    if freq is None or not np.isfinite(freq) or freq <= 0:
        return "---"
    semitons = 12.0 * np.log2(float(freq) / a4)
    k = int(round(semitons))
    indice = (k + 9) % 12
    oitava = 4 + (k + 9) // 12
    return f"{NOMES_NOTAS[indice]}{oitava}"


def calcular_stft(sinal, fs=FS, n_fft=N_FFT, overlap=OVERLAP, janela=JANELA):
    """STFT Hann com boundary='zeros' (reconstrução completa pela ISTFT)."""
    sinal = np.asarray(sinal, dtype=float).ravel()
    if sinal.size < n_fft:
        sinal = np.pad(sinal, (0, n_fft - sinal.size))
    f, t, Zxx = signal.stft(
        sinal, fs=fs, window=janela, nperseg=int(n_fft), noverlap=int(overlap),
        nfft=int(n_fft), detrend=False, boundary="zeros", padded=True,
    )
    return f, t, Zxx


def reconstruir_istft(Zxx, n_amostras, fs=FS, n_fft=N_FFT, overlap=OVERLAP,
                      janela=JANELA):
    """ISTFT com overlap-add, alinhando o comprimento ao sinal original."""
    _, sinal = signal.istft(
        Zxx, fs=fs, window=janela, nperseg=int(n_fft), noverlap=int(overlap),
        nfft=int(n_fft), boundary=True,
    )
    sinal = np.asarray(sinal, dtype=float)
    if sinal.size < n_amostras:
        sinal = np.pad(sinal, (0, n_amostras - sinal.size))
    return sinal[:n_amostras]


def matriz_hps(mag, n_harmonicos=4, piso_rel=1e-4):
    """Harmonic Product Spectrum vetorizado (idêntico ao notebook)."""
    mag = np.asarray(mag, dtype=float)
    if mag.size == 0:
        return mag
    piso = max(float(mag.max()) * piso_rel, 1e-30)
    base = np.maximum(mag, piso)
    hps = base.copy()
    for h in range(2, int(n_harmonicos) + 1):
        decimado = base[::h, :]
        limite = min(decimado.shape[0], hps.shape[0])
        hps[:limite, :] *= decimado[:limite, :]
    return hps


def detectar_notas_stft(sinal, fs=FS, n_fft=N_FFT, overlap=OVERLAP,
                        f_min=200.0, f_max=1200.0, limiar_db=LIMIAR_DB,
                        usar_hps=False, n_harmonicos=4, janela=JANELA):
    """Detecção de notas por janela — cópia da função do notebook P3."""
    f, t, Zxx = calcular_stft(sinal, fs=fs, n_fft=n_fft, overlap=overlap, janela=janela)
    mag = np.abs(Zxx)

    banda = (f >= f_min) & (f <= f_max)
    if not banda.any():
        raise ValueError("A banda de análise não contém bins da FFT.")

    espectro_busca = matriz_hps(mag, n_harmonicos) if usar_hps else mag
    energia = np.sum(mag ** 2, axis=0)
    energia_db = 10.0 * np.log10(energia / (energia.max() + 1e-300) + 1e-300)
    validas = energia_db >= limiar_db

    f_banda = f[banda]
    indice_pico = np.argmax(espectro_busca[banda, :], axis=0)
    frequencias = np.where(validas, f_banda[indice_pico], np.nan)

    notas = np.array([freq_para_nota(valor) for valor in frequencias], dtype=object)
    return {
        "f": f, "t": t, "freqs": frequencias, "notas": notas,
        "validas": validas, "energia_db": energia_db, "mag": mag,
        "Zxx": Zxx, "banda": banda, "usar_hps": bool(usar_hps),
    }


def mascara_banda_suave(f, f_min, f_max, rampa_hz=RAMPA_HZ):
    """Máscara cossenoidal 0 -> 1 -> 0 em torno de [f_min, f_max]."""
    f = np.asarray(f, dtype=float)
    rampa = max(float(rampa_hz), 1e-6)
    subida = np.clip((f - (f_min - rampa / 2.0)) / rampa, 0.0, 1.0)
    descida = np.clip(((f_max + rampa / 2.0) - f) / rampa, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * subida)) * (0.5 - 0.5 * np.cos(np.pi * descida))


def aplicar_mascara_banda(sinal, f_min, f_max, rampa_hz=RAMPA_HZ, fs=FS):
    """Filtro de banda pela STFT (fase original preservada)."""
    sinal = np.asarray(sinal, dtype=float).ravel()
    f, _t, Zxx = calcular_stft(sinal, fs=fs)
    M = mascara_banda_suave(f, f_min, f_max, rampa_hz)
    return reconstruir_istft(Zxx * M[:, np.newaxis], sinal.size, fs=fs)


def _tamanho_impar(valor, minimo=3):
    valor = max(int(valor), int(minimo))
    return valor if valor % 2 == 1 else valor + 1


def estabilidade_notas(deteccao, t_ini, t_fim):
    """% de janelas válidas consecutivas que mantêm a mesma nota (notebook)."""
    t = deteccao["t"]
    validas = deteccao["validas"]
    notas = deteccao["notas"]
    indices = [i for i in range(len(t)) if validas[i] and t_ini <= t[i] <= t_fim]
    if len(indices) < 2:
        return float("nan")
    iguais = sum(1 for a, b in zip(indices[:-1], indices[1:]) if notas[a] == notas[b])
    return 100.0 * iguais / (len(indices) - 1)


def resumir_blocos(deteccao, t_ini, t_fim, duracao_minima=0.20):
    """Agrupa janelas consecutivas com a mesma nota dentro de um intervalo."""
    blocos = []
    anterior = None
    for tempo, nota, freq, valida in zip(
        deteccao["t"], deteccao["notas"], deteccao["freqs"], deteccao["validas"]
    ):
        tempo = float(tempo)
        if not (t_ini <= tempo <= t_fim) or not valida or not np.isfinite(freq):
            anterior = None
            continue
        nota = str(nota)
        if blocos and anterior is not None and anterior == nota:
            blocos[-1]["fim"] = tempo
            blocos[-1]["freqs"].append(float(freq))
        else:
            blocos.append({"nota": nota, "inicio": tempo, "fim": tempo,
                           "freqs": [float(freq)]})
        anterior = nota

    if duracao_minima > 0:
        blocos = [b for b in blocos if (b["fim"] - b["inicio"]) >= duracao_minima]

    for bloco in blocos:
        bloco["f0_hz"] = float(np.mean(bloco.pop("freqs")))
    return blocos


def energia_total(sinal):
    sinal = np.asarray(sinal, dtype=float)
    return float(np.sum(sinal ** 2))


def pureza_banda_pct(sinal, fs, f_min, f_max):
    """Fração (%) da energia total que está dentro da banda-alvo (Welch)."""
    sinal = np.asarray(sinal, dtype=float)
    if sinal.size < 8:
        return float("nan")
    nperseg = int(min(4096, 2 ** int(np.log2(max(256, sinal.size)))))
    nperseg = min(nperseg, sinal.size)
    f, Pxx = signal.welch(sinal, fs=fs, nperseg=nperseg, window=JANELA,
                          scaling="density", detrend=False)
    dentro = (f >= f_min) & (f <= f_max)
    total = float(np.sum(Pxx))
    if total <= 0:
        return float("nan")
    return 100.0 * float(np.sum(Pxx[dentro])) / total


# ---------------------------------------------------------------------------
# Método 1 — PDS clássico: HPSS + máscaras de banda cossenoidais
# ---------------------------------------------------------------------------
def separar_pds_classico(sinal, f_min, f_max, fs=FS, n_fft=N_FFT,
                         overlap=OVERLAP, kernel_h=KERNEL_H, kernel_p=KERNEL_P,
                         potencia=POTENCIA_HPSS, rampa_hz=RAMPA_HZ):
    """Separa percussão + graves + melodia-alvo + agudos.

    Partição exata (as quatro máscaras somam 1 em cada célula t-f)::

        P      = (1 - M_HPSS) * |Z|
        H_low  = M_HPSS * (1 - sobe)             # abaixo de f_min
        H_alvo = M_HPSS * sobe * desce           # dentro da banda
        H_high = M_HPSS * sobe * (1 - desce)     # acima de f_max

    A fase da STFT original é preservada em todos os ramos.
    """
    sinal = np.asarray(sinal, dtype=float).ravel()
    f, t, Zxx = calcular_stft(sinal, fs=fs, n_fft=n_fft, overlap=overlap)
    mag = np.abs(Zxx)
    fase = np.angle(Zxx)

    kernel_h = _tamanho_impar(kernel_h)
    kernel_p = _tamanho_impar(kernel_p)
    H = median_filter(mag, size=(1, kernel_h), mode="reflect")
    P = median_filter(mag, size=(kernel_p, 1), mode="reflect")

    Hp, Pp = H ** potencia, P ** potencia
    eps = 1e-12 * (float(Hp.max() + Pp.max()) + 1e-30)
    M_hpss = np.clip(Hp / (Hp + Pp + eps), 0.0, 1.0)

    rampa = max(float(rampa_hz), 1e-6)
    sobe = np.clip((f - (f_min - rampa / 2.0)) / rampa, 0.0, 1.0)
    desce = np.clip(((f_max + rampa / 2.0) - f) / rampa, 0.0, 1.0)
    sobe = 0.5 - 0.5 * np.cos(np.pi * sobe)
    desce = 0.5 - 0.5 * np.cos(np.pi * desce)

    M_baixo = 1.0 - sobe
    M_alvo = sobe * desce
    M_agudo = sobe * (1.0 - desce)
    M_perc = 1.0 - M_hpss

    def _audio(mascara):
        return reconstruir_istft((mag * mascara) * np.exp(1j * fase), sinal.size,
                                 fs=fs, n_fft=n_fft, overlap=overlap)

    audio_perc = _audio(M_perc)
    audio_baixo = _audio(M_hpss * M_baixo[:, np.newaxis])
    audio_alvo = _audio(M_hpss * M_alvo[:, np.newaxis])
    audio_agudo = _audio(M_hpss * M_agudo[:, np.newaxis])

    erro_soma = float(np.max(np.abs(
        audio_perc + audio_baixo + audio_alvo + audio_agudo - sinal
    )))
    return {
        "original": sinal, "percussao": audio_perc, "baixo": audio_baixo,
        "melodia_alvo": audio_alvo, "agudos": audio_agudo,
        "M_hpss": M_hpss, "M_baixo": M_baixo, "M_alvo": M_alvo,
        "M_agudo": M_agudo, "f": f, "t": t, "Zxx": Zxx,
        "erro_soma": erro_soma, "kernel_h": kernel_h, "kernel_p": kernel_p,
    }


def salvar_pds_classico(resultado, pasta):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    arquivos = {
        "01_original.wav": resultado["original"],
        "02_so_percussao.wav": resultado["percussao"],
        "03_so_baixo_graves.wav": resultado["baixo"],
        "04_so_melodia_alvo.wav": resultado["melodia_alvo"],
        "05_so_agudos_residuo.wav": resultado["agudos"],
    }
    caminhos = {}
    for nome, sinal in arquivos.items():
        caminhos[nome] = salvar_wav(pasta / nome, sinal)
    return caminhos


# ---------------------------------------------------------------------------
# Método 2 — NMF com divergência KL (numpy puro)
# ---------------------------------------------------------------------------
def fatorar_nmf(V, K=NMF_K, iteracoes=NMF_ITERACOES, seed=SEED, eps=NMF_EPS):
    """V ~= W H com atualizações multiplicativas de divergência KL.

    Retorna W (F x K), H (K x T) e o histórico da divergência KL.
    """
    V = np.asarray(V, dtype=float)
    if V.ndim != 2 or V.size == 0:
        raise ValueError("V precisa ser uma matriz não vazia (frequência x tempo).")
    if np.any(V < 0):
        raise ValueError("NMF exige matriz não negativa.")

    rng = np.random.default_rng(seed)
    F, T = V.shape
    escala = math.sqrt(float(V.mean()) / max(K, 1)) + eps
    W = rng.random((F, K)) * escala + eps
    H = rng.random((K, T)) * escala + eps

    historico = []
    for it in range(int(iteracoes)):
        WH = W @ H + eps
        W *= ((V / WH) @ H.T) / (np.sum(H, axis=1, keepdims=True).T + eps)
        WH = W @ H + eps
        H *= (W.T @ (V / WH)) / (np.sum(W, axis=0, keepdims=True).T + eps)

        if it in (0, int(iteracoes) - 1) or (it + 1) % 25 == 0:
            WH = W @ H + eps
            kl = float(np.sum(V * np.log((V + eps) / WH) - V + WH))
            historico.append((it + 1, kl))
    return W, H, historico


def separar_nmf(sinal, f_min, f_max, fs=FS, n_fft=N_FFT, overlap=OVERLAP,
                K=NMF_K, iteracoes=NMF_ITERACOES, seed=SEED,
                kernel_h=KERNEL_H, kernel_p=KERNEL_P):
    """NMF sobre a magnitude harmônica; 4 componentes com máscara de Wiener."""
    sinal = np.asarray(sinal, dtype=float).ravel()
    f, t, Zxx = calcular_stft(sinal, fs=fs, n_fft=n_fft, overlap=overlap)
    mag = np.abs(Zxx)
    fase = np.angle(Zxx)

    # Magnitude harmônica = |Z| ponderada pela máscara HPSS (kernel_h=9).
    kernel_h = _tamanho_impar(kernel_h)
    kernel_p = _tamanho_impar(kernel_p)
    H_hpss = median_filter(mag, size=(1, kernel_h), mode="reflect")
    P_hpss = median_filter(mag, size=(kernel_p, 1), mode="reflect")
    Hp, Pp = H_hpss ** POTENCIA_HPSS, P_hpss ** POTENCIA_HPSS
    eps_hpss = 1e-12 * (float(Hp.max() + Pp.max()) + 1e-30)
    M_hpss = np.clip(Hp / (Hp + Pp + eps_hpss), 0.0, 1.0)
    V = mag * M_hpss

    W, H, historico = fatorar_nmf(V, K=K, iteracoes=iteracoes, seed=seed)

    # Ordena do mais grave ao mais agudo pelo centroide espectral de W.
    # Ponderamos por W^2 (energia) para que a cauda numérica de alta frequência
    # não domine o centroide de componentes graves.
    centroides = (f[:, None] * W ** 2).sum(axis=0) / ((W ** 2).sum(axis=0) + NMF_EPS)
    ordem = np.argsort(centroides)
    W = W[:, ordem]
    H = H[ordem, :]
    centroides = centroides[ordem]

    V_hat = W @ H
    # Soma dos componentes NO MESMO ponto (t, f) -> W H, não a soma em frequência.
    soma = V_hat + NMF_EPS
    nomes = ["comp_1_grave", "comp_2_medio_grave", "comp_3_medio_agudo", "comp_4_agudo"]
    componentes = []
    for k in range(K):
        Vk = W[:, [k]] * H[[k], :]
        M_k = Vk / soma                      # máscara de Wiener suave
        audio = reconstruir_istft((M_k * V) * np.exp(1j * fase), sinal.size,
                                  fs=fs, n_fft=n_fft, overlap=overlap)
        componentes.append({
            "nome": nomes[k] if k < len(nomes) else f"comp_{k + 1}",
            "audio": audio,
            "W": W[:, k],
            "H": H[k, :],
            "centroide_hz": float(centroides[k]),
            "energia": energia_total(audio),
        })

    erro_soma = float(np.max(np.abs(
        sum(comp["audio"] for comp in componentes)
        - reconstruir_istft(V * np.exp(1j * fase), sinal.size,
                            fs=fs, n_fft=n_fft, overlap=overlap)
    )))
    return {
        "original": sinal, "componentes": componentes, "f": f, "t": t,
        "V": V, "W": W, "H": H, "historico_kl": historico,
        "erro_soma": erro_soma, "centroides": centroides,
    }


def salvar_nmf(resultado, pasta):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    caminhos = {}
    for comp in resultado["componentes"]:
        caminhos[comp["nome"]] = salvar_wav(pasta / f"{comp['nome']}.wav", comp["audio"])
    return caminhos


def plotar_bases_nmf(resultado, musica, caminho):
    """Perfis W_k (frequência) e ativações H_k (tempo) dos 4 componentes."""
    f, t = resultado["f"], resultado["t"]
    f_limite = min(float(FS) / 2.0, 4000.0)
    fig, eixos = plt.subplots(len(resultado["componentes"]), 2,
                              figsize=(14, 10), sharex="col")
    if len(resultado["componentes"]) == 1:
        eixos = np.atleast_2d(eixos)

    for linha, comp in zip(eixos, resultado["componentes"]):
        ax_w, ax_h = linha
        ax_w.plot(f, comp["W"], color="steelblue", lw=1.0)
        ax_w.set_xlim(0, f_limite)
        ax_w.set_ylabel("W (peso)")
        ax_w.set_title(f"{comp['nome']} — centroide {comp['centroide_hz']:.0f} Hz",
                       fontsize=9, loc="left")
        ax_w.grid(alpha=0.25)

        ax_h.plot(t, comp["H"], color="darkorange", lw=0.9)
        ax_h.set_ylabel("H (ativação)")
        ax_h.set_xlim(float(t[0]), float(t[-1]))
        ax_h.grid(alpha=0.25)

    eixos[-1, 0].set_xlabel("Frequência [Hz]")
    eixos[-1, 1].set_xlabel("Tempo [s]")
    kl_final = resultado["historico_kl"][-1][1] if resultado["historico_kl"] else float("nan")
    fig.suptitle(f"Bases NMF (K={len(resultado['componentes'])}) — {musica} "
                 f"(KL final = {kl_final:.1f})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return Path(caminho)


# ---------------------------------------------------------------------------
# Método 3 — Demucs (opcional)
# ---------------------------------------------------------------------------
def verificar_demucs():
    """Retorna (disponivel, mensagem). Não derruba o script se faltar."""
    try:
        import torch  # noqa: F401
        from demucs.apply import apply_model  # noqa: F401
        from demucs.pretrained import get_model  # noqa: F401
    except Exception as exc:  # ImportError, OSError de DLL, versão incompatível...
        return False, f"{type(exc).__name__}: {exc}"
    return True, "ok"


def separar_demucs(sinal, fs=FS, device=None):
    """Separa a mistura com htdemucs e devolve os 4 stems em 16 kHz mono."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    sinal = np.asarray(sinal, dtype=float).ravel()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    modelo = get_model("htdemucs")
    modelo.eval()
    modelo.to(device)
    sr_modelo = int(getattr(modelo, "samplerate", 44100))

    # Demucs trabalha em estéreo; duplicamos o mono e reamostramos.
    x_modelo = signal.resample_poly(sinal, sr_modelo, fs)
    par = np.stack([x_modelo, x_modelo]).astype(np.float32)
    wav = torch.from_numpy(par)
    ref = wav.mean(dim=0)
    wav_norm = (wav - ref.mean()) / (ref.std() + 1e-8)

    with torch.no_grad():
        fontes = apply_model(modelo, wav_norm[None, :, :], device=device,
                             progress=True)[0]
    fontes = fontes * ref.std() + ref.mean()

    stems = {}
    for indice, nome_fonte in enumerate(modelo.sources):
        mono = fontes[indice].mean(dim=0).cpu().numpy().astype(np.float64)
        mono = signal.resample_poly(mono, fs, sr_modelo)
        if mono.size < sinal.size:
            mono = np.pad(mono, (0, sinal.size - mono.size))
        stems[nome_fonte] = mono[:sinal.size]
    return stems, device, sr_modelo


def salvar_demucs(stems, pasta, f_min=None, f_max=None, filtro_extra=False):
    """Salva os stems em português; devolve (caminhos, áudio_filtrado)."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    caminhos = {}
    for fonte, (arquivo, _rotulo) in FONTES_DEMUCS.items():
        if fonte in stems:
            caminhos[fonte] = salvar_wav(pasta / arquivo, stems[fonte])

    # Filtro de banda extra pedido apenas para o Kung Fu Fighting.
    filtrado = None
    if filtro_extra and f_min is not None and f_max is not None and "other" in stems:
        filtrado = aplicar_mascara_banda(stems["other"], f_min, f_max)
        caminhos["other_filtrado"] = salvar_wav(
            pasta / "so_flauta_melodia_filtrada.wav", filtrado
        )
    return caminhos, filtrado


# ---------------------------------------------------------------------------
# Avaliação e figuras
# ---------------------------------------------------------------------------
def avaliar_metodo(rotulo, sinal, sinal_original, f_min, f_max, t_ini, t_fim,
                   fs=FS, usar_hps=False, descricao="", componente=""):
    """Roda o detector do notebook e mede estabilidade/energia/frequência."""
    deteccao = detectar_notas_stft(sinal, fs=fs, f_min=f_min, f_max=f_max,
                                   usar_hps=usar_hps)
    seg = np.asarray(sinal, dtype=float)[int(round(t_ini * fs)):int(round(t_fim * fs))]
    orig = np.asarray(sinal_original, dtype=float)[int(round(t_ini * fs)):int(round(t_fim * fs))]
    if seg.size == 0:
        seg = np.asarray(sinal, dtype=float)
        orig = np.asarray(sinal_original, dtype=float)

    estabilidade = estabilidade_notas(deteccao, t_ini, t_fim)
    blocos = resumir_blocos(deteccao, t_ini, t_fim, duracao_minima=0.20)
    dentro = (deteccao["t"] >= t_ini) & (deteccao["t"] <= t_fim)
    validas = deteccao["validas"] & dentro & np.isfinite(deteccao["freqs"])
    if validas.any():
        freq_mediana = float(np.median(deteccao["freqs"][validas]))
    else:
        freq_media = [b["f0_hz"] for b in blocos]
        freq_mediana = float(np.median(freq_media)) if freq_media else float("nan")

    if blocos:
        duracoes = {}
        for bloco in blocos:
            duracoes[bloco["nota"]] = duracoes.get(bloco["nota"], 0.0) + (bloco["fim"] - bloco["inicio"])
        nota_principal = max(duracoes, key=duracoes.get)
    else:
        nota_principal = "—"

    energia_orig = energia_total(orig)
    energia_met = energia_total(seg)
    removida_db = 10.0 * math.log10((energia_orig + 1e-20) / (energia_met + 1e-20))
    if componente == "original":
        removida_db = 0.0

    dentro_trecho = [tempo for tempo in deteccao["t"] if t_ini <= tempo <= t_fim]
    n_validas = sum(
        1 for tempo, valida in zip(deteccao["t"], deteccao["validas"])
        if valida and t_ini <= tempo <= t_fim
    )
    n_totais = len(dentro_trecho)
    cobertura = 100.0 * n_validas / n_totais if n_totais else float("nan")
    sequencia_texto = " ".join(
        f"{b['nota']}({b['fim'] - b['inicio']:.1f}s)" for b in blocos[:20]
    )
    if len(blocos) > 20:
        sequencia_texto += " ..."

    return {
        "metodo": rotulo,
        "descricao": descricao,
        "componente": componente,
        "usar_hps": bool(usar_hps),
        "deteccao": ("HPS com f0 restrito à banda" if usar_hps
                     else "pico espectral na banda"),
        "n_janelas_validas": int(n_validas),
        "cobertura_pct": float(cobertura),
        "estabilidade_pct": float(estabilidade),
        "energia_removida_db": float(removida_db),
        "pureza_banda_pct": float(pureza_banda_pct(seg, fs, f_min, f_max)),
        "freq_mediana_hz": float(freq_mediana),
        "nota_principal": str(nota_principal),
        "sequencia_resumida": [
            {"t_ini_s": round(b["inicio"], 3), "t_fim_s": round(b["fim"], 3),
             "nota": b["nota"], "f0_hz": round(b["f0_hz"], 2)}
            for b in blocos
        ],
        "sequencia_texto": sequencia_texto,
        "_deteccao": deteccao,
        "_sinal": seg,
    }


def escolher_componente_nmf(resultado, f_min, f_max, t_ini, t_fim, fs=FS):
    """Melhor componente na banda-alvo.

    Critério objetivo: maior ENERGIA dentro de ``[f_min, f_max]`` entre os
    componentes que tenham pelo menos 20 % de sua energia na banda. Assim
    escolhemos o componente dominante da região melódica, e não um resíduo
    quase mudo que por acaso está todo dentro da banda. A estabilidade das
    notas é medida em seguida, para o relatório.
    """
    comps = resultado["componentes"]
    purezas, estabilidades, energias_banda = [], [], []
    for comp in comps:
        pureza = pureza_banda_pct(comp["audio"], fs, f_min, f_max)
        deteccao = detectar_notas_stft(comp["audio"], fs=fs, f_min=f_min,
                                       f_max=f_max, usar_hps=True)
        estabilidade = estabilidade_notas(deteccao, t_ini, t_fim)
        purezas.append(pureza)
        estabilidades.append(estabilidade)
        energias_banda.append(comp["energia"] * (pureza if np.isfinite(pureza) else 0.0) / 100.0)

    candidatos = [i for i in range(len(comps)) if purezas[i] >= 20.0]
    if not candidatos:
        candidatos = list(range(len(comps)))
    escolhido = max(candidatos, key=lambda i: (energias_banda[i], purezas[i]))
    return escolhido, purezas, estabilidades, energias_banda


def plotar_comparativo(avaliacoes, musica, f_min, f_max, t_ini, t_fim, caminho,
                       fs=FS):
    """Espectrogramas dos métodos lado a lado + trilha de notas detectada."""
    import textwrap

    n = len(avaliacoes)
    ncols = n if n <= 3 else (2 if n == 4 else 3)
    nrows = 1 if n <= 3 else 2
    fig, grade = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.5 * nrows),
                              squeeze=False)
    eixos = grade.ravel()[:n]
    for ax in grade.ravel()[n:]:
        ax.axis("off")

    f_plot = min(float(fs) / 2.0, max(1600.0, f_max * 1.5))
    ultimo = None

    for ax, aval in zip(eixos, avaliacoes):
        seg = aval["_sinal"]
        f, t, Zxx = calcular_stft(seg, fs=fs)
        S = 20.0 * np.log10(np.abs(Zxx) + 1e-12)
        vmax = float(S.max()) if S.size else 0.0
        ultimo = ax.pcolormesh(t, f, S, shading="nearest", cmap="magma",
                               vmin=vmax - 70.0, vmax=vmax)
        ax.set_ylim(0, f_plot)
        ax.set_xlim(float(t[0]), float(t[-1]))

        det = aval["_deteccao"]
        dentro = (det["t"] >= t_ini) & (det["t"] <= t_fim)
        tempos = det["t"][dentro] - t_ini
        freqs = det["freqs"][dentro]
        validos = np.isfinite(freqs)
        if validos.any():
            ax.plot(tempos[validos], freqs[validos], color="lime", lw=1.2,
                    marker="o", ms=2.2, label="$f_0$ detectado")
            ax.legend(loc="upper right", fontsize=7, framealpha=0.85)

        titulo = aval["metodo"]
        if aval.get("componente") and aval["componente"] not in ("original", ""):
            titulo += f" · {aval['componente']}"
        titulo = textwrap.fill(titulo, width=34)
        titulo += (f"\nestab. {formatar_numero(aval['estabilidade_pct'], 1)}% | "
                   f"-{formatar_numero(aval['energia_removida_db'], 1)} dB | "
                   f"pureza {formatar_numero(aval['pureza_banda_pct'], 0)}%")
        ax.set_title(titulo, fontsize=8.5, pad=5)
        ax.set_xlabel("Tempo [s]")
        ax.tick_params(labelsize=7)

    eixos[0].set_ylabel("Frequência [Hz]")
    fig.suptitle(f"{musica} — comparação de separação no trecho "
                 f"{t_ini:.1f}-{t_fim:.1f} s (banda {f_min:.0f}-{f_max:.0f} Hz)",
                 fontsize=11, y=0.99)
    fig.subplots_adjust(top=0.86 if nrows == 1 else 0.90, bottom=0.08,
                        right=0.93, wspace=0.18, hspace=0.38)
    if ultimo is not None:
        caixa = fig.add_axes([0.955, 0.16, 0.010, 0.66])
        barra = fig.colorbar(ultimo, cax=caixa)
        barra.set_label("dB re. máx. do painel", fontsize=8)
        barra.ax.tick_params(labelsize=7)
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return Path(caminho)


# ---------------------------------------------------------------------------
# Pipeline de uma música
# ---------------------------------------------------------------------------
def obter_trecho_avaliacao(meta, duracao):
    subtrechos = meta.get("subtrechos_iconicos") or []
    if subtrechos:
        t_ini = float(subtrechos[0].get("inicio_s", 0.0))
        t_fim = float(subtrechos[0].get("fim_s", min(10.0, duracao)))
    else:
        t_ini, t_fim = 0.0, min(10.0, duracao)
    t_ini = max(0.0, min(t_ini, duracao))
    t_fim = max(0.0, min(t_fim, duracao))
    if t_fim - t_ini < 1.0:
        t_ini, t_fim = 0.0, min(10.0, duracao)
    return t_ini, t_fim


def processar_musica(nome, modos, catalogo):
    config = MUSICAS[nome]
    f_min, f_max = float(config["f_min"]), float(config["f_max"])
    meta = (catalogo.get("musicas") or {}).get(nome, {})

    caminho_audio = DIR_AUDIOS / f"{nome}.wav"
    if not caminho_audio.exists():
        print(f"\n[ignorado] {nome}: {caminho_audio} não existe.")
        return []

    print("\n" + "=" * 78)
    print(f"MÚSICA: {nome}  ({config['descricao']})")
    print(f"Banda alvo: [{f_min:.0f}, {f_max:.0f}] Hz | arquivo: {caminho_audio.name}")
    print("=" * 78)

    sinal, fs = carregar_audio(caminho_audio)
    duracao = sinal.size / fs
    t_ini, t_fim = obter_trecho_avaliacao(meta, duracao)
    print(f"Duração: {duracao:.2f} s | trecho avaliado: {t_ini:.2f}-{t_fim:.2f} s")

    pasta_musica = DIR_SAIDA / nome
    pasta_musica.mkdir(parents=True, exist_ok=True)
    avaliacoes = []

    avaliacoes.append(avaliar_metodo(
        "original", sinal, sinal, f_min, f_max, t_ini, t_fim, fs=fs,
        usar_hps=True, descricao="mistura original (linha de base)",
        componente="original",
    ))

    # --- PDS clássico -------------------------------------------------------
    if "pds" in modos:
        t0 = time.perf_counter()
        pds = separar_pds_classico(sinal, f_min, f_max, fs=fs)
        caminhos = salvar_pds_classico(pds, pasta_musica / "pds_classico")
        print(f"[pds] {len(caminhos)} WAVs em {time.perf_counter() - t0:.1f} s | "
              f"erro de soma = {pds['erro_soma']:.2e}")
        avaliacoes.append(avaliar_metodo(
            "pds_classico", pds["melodia_alvo"], sinal, f_min, f_max,
            t_ini, t_fim, fs=fs, usar_hps=True,
            descricao="HPSS + máscara de banda cossenoidal",
            componente="04_so_melodia_alvo",
        ))

    # --- NMF ----------------------------------------------------------------
    componente_escolhido = None
    resumo_nmf = None
    if "nmf" in modos:
        t0 = time.perf_counter()
        nmf = separar_nmf(sinal, f_min, f_max, fs=fs, iteracoes=NMF_ITERACOES)
        caminhos = salvar_nmf(nmf, pasta_musica / "nmf_espectrograma")
        plotar_bases_nmf(nmf, nome, pasta_musica / "nmf_espectrograma" / "bases_nmf.png")
        indice, purezas, estabilidades_nmf, energias_banda = escolher_componente_nmf(
            nmf, f_min, f_max, t_ini, t_fim, fs=fs)
        componente_escolhido = nmf["componentes"][indice]
        resumo_nmf = {
            "escolhido": componente_escolhido["nome"],
            "criterio": "maior energia na banda-alvo entre componentes com "
                        "pureza de banda >= 20%",
            "componentes": [
                {
                    "nome": comp["nome"],
                    "centroide_hz": round(comp["centroide_hz"], 1),
                    "energia": round(comp["energia"], 4),
                    "energia_banda": round(energias_banda[i], 4),
                    "pureza_banda_pct": round(purezas[i], 2),
                    "estabilidade_pct": round(estabilidades_nmf[i], 2),
                }
                for i, comp in enumerate(nmf["componentes"])
            ],
        }
        print(f"[nmf] K={len(nmf['componentes'])} em {time.perf_counter() - t0:.1f} s | "
              f"KL {nmf['historico_kl'][0][1]:.1f} -> {nmf['historico_kl'][-1][1]:.1f} | "
              f"melhor na banda: {componente_escolhido['nome']} "
              f"({estabilidades_nmf[indice]:.0f}% estab., {purezas[indice]:.0f}% pureza)")
        avaliacoes.append(avaliar_metodo(
            "nmf_espectrograma", componente_escolhido["audio"], sinal, f_min, f_max,
            t_ini, t_fim, fs=fs, usar_hps=True,
            descricao="NMF (K=4, KL) sobre a magnitude harmônica",
            componente=componente_escolhido["nome"],
        ))

    # --- Demucs -------------------------------------------------------------
    if "demucs" in modos:
        disponivel, mensagem = verificar_demucs()
        if not disponivel:
            print("\n[demucs] INDISPONÍVEL neste ambiente.")
            print(f"          motivo: {mensagem}")
            print("          instale com: python -m pip install demucs")
            print("          os modos pds/nmf continuam válidos; seguindo sem demucs.")
        else:
            try:
                t0 = time.perf_counter()
                stems, dispositivo, sr_modelo = separar_demucs(sinal, fs=fs)
                filtrar_extra = nome == "kung_fu_fighting_intro"
                caminhos, other_filtrado = salvar_demucs(
                    stems, pasta_musica / "demucs_neural",
                    f_min=f_min, f_max=f_max, filtro_extra=filtrar_extra,
                )
                print(f"[demucs] {len(stems)} stems em {dispositivo} "
                      f"({sr_modelo} Hz -> {fs} Hz) em {time.perf_counter() - t0:.1f} s")

                avaliacoes.append(avaliar_metodo(
                    "demucs_neural", stems["other"], sinal, f_min, f_max,
                    t_ini, t_fim, fs=fs, usar_hps=True,
                    descricao="htdemucs: stem 'other' (instrumentos/melodia)",
                    componente="so_instrumentos_melodia",
                ))
                if other_filtrado is not None:
                    avaliacoes.append(avaliar_metodo(
                        "demucs_neural_filtrado", other_filtrado, sinal,
                        f_min, f_max, t_ini, t_fim, fs=fs, usar_hps=True,
                        descricao=f"htdemucs 'other' + máscara {f_min:.0f}-{f_max:.0f} Hz",
                        componente="so_flauta_melodia_filtrada",
                    ))
            except Exception as exc:
                print(f"\n[demucs] falhou nesta música ({type(exc).__name__}: {exc}).")
                print("          seguindo com os demais métodos.")

    # --- Figura comparativa e JSON ------------------------------------------
    caminho_fig = pasta_musica / "comparativo_separacao.png"
    plotar_comparativo(avaliacoes, nome, f_min, f_max, t_ini, t_fim, caminho_fig, fs=fs)
    print(f"[figura] {caminho_fig}")

    resumo = {
        "musica": nome,
        "titulo_video": meta.get("titulo_video", ""),
        "canal": meta.get("canal", ""),
        "url_youtube": meta.get("url_youtube", ""),
        "banda_alvo_hz": [f_min, f_max],
        "trecho_avaliado_s": {"inicio": t_ini, "fim": t_fim},
        "gerado_em": dt.datetime.now().isoformat(timespec="seconds"),
        "observacao": (
            "Todas as versões avaliadas com a mesma função do notebook P3 "
            "(HPS, f0 restrito à banda-alvo) para comparação justa. Estabilidade "
            "= % de janelas válidas consecutivas com a mesma nota."
        ),
        "metodos": {},
    }
    if resumo_nmf is not None:
        resumo["nmf_componentes"] = resumo_nmf
    for aval in avaliacoes:
        resumo["metodos"][aval["metodo"]] = {
            chave: valor for chave, valor in aval.items() if not chave.startswith("_")
        }
    (pasta_musica / "resumo_notas.json").write_text(
        json.dumps(json_seguro(resumo), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Tabela local da música.
    linhas = []
    for aval in avaliacoes:
        linhas.append([
            aval["metodo"], aval["componente"],
            formatar_numero(aval["estabilidade_pct"], 1),
            formatar_numero(aval["energia_removida_db"], 1),
            formatar_numero(aval["pureza_banda_pct"], 1),
            formatar_numero(aval["freq_mediana_hz"], 1),
            aval["nota_principal"],
            formatar_numero(aval["cobertura_pct"], 0),
        ])
    print()
    imprimir_tabela(
        ["método", "componente", "estab. (%)", "removida (dB)",
         "pureza banda (%)", "f mediana (Hz)", "nota principal", "cobertura (%)"],
        linhas,
    )

    return [{
        "musica": nome,
        "metodo": aval["metodo"],
        "componente": aval["componente"],
        "estabilidade_pct": aval["estabilidade_pct"],
        "energia_removida_db": aval["energia_removida_db"],
        "pureza_banda_pct": aval["pureza_banda_pct"],
        "freq_mediana_hz": aval["freq_mediana_hz"],
        "nota_principal": aval["nota_principal"],
        "n_janelas_validas": aval["n_janelas_validas"],
        "cobertura_pct": aval["cobertura_pct"],
        "sequencia_texto": aval["sequencia_texto"],
    } for aval in avaliacoes]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def montar_parser():
    epilogo = __doc__.split("Uso\n---")[-1].strip() if "Uso\n---" in __doc__ else ""
    if epilogo.startswith("::"):
        epilogo = epilogo[2:].lstrip("\n")
    parser = argparse.ArgumentParser(
        description="Teste local de separação por fonte nas faixas de audios_teste/.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilogo,
    )
    parser.add_argument(
        "--musicas", nargs="+", default=list(MUSICAS),
        help="faixas a processar (padrão: as 5 do experimento)",
    )
    parser.add_argument(
        "--modo", nargs="+", default=["pds"],
        choices=["pds", "nmf", "demucs", "todos"],
        help="método(s) de separação (padrão: pds)",
    )
    parser.add_argument(
        "--iteracoes-nmf", type=int, default=NMF_ITERACOES,
        help=f"iterações das atualizações KL (padrão: {NMF_ITERACOES})",
    )
    return parser


def main(argv=None):
    parser = montar_parser()
    args = parser.parse_args(argv)

    try:  # console do Windows pode estar em cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    musicas = list(dict.fromkeys(args.musicas))
    desconhecidas = [m for m in musicas if m not in MUSICAS]
    if desconhecidas:
        parser.error(f"música(s) desconhecida(s): {', '.join(desconhecidas)}. "
                     f"Use: {', '.join(MUSICAS)}")

    modos = set(args.modo)
    if "todos" in modos:
        modos = {"pds", "nmf", "demucs"}

    global NMF_ITERACOES
    NMF_ITERACOES = int(args.iteracoes_nmf)

    catalogo = carregar_catalogo()
    DIR_SAIDA.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("SEPARAÇÃO DE STEMS — EXPERIMENTO LOCAL (fora do notebook oficial)")
    print("=" * 78)
    print(f"Raiz ........... {RAIZ}")
    print(f"Saída .......... {DIR_SAIDA}")
    print(f"Músicas ........ {', '.join(musicas)}")
    print(f"Modos .......... {', '.join(sorted(modos))}")
    print(f"STFT ........... N={N_FFT}, hop={N_FFT - OVERLAP}, janela={JANELA}")
    if "pds" in modos:
        print(f"HPSS ........... kernel_h={KERNEL_H}, kernel_p={KERNEL_P}, "
              f"p={POTENCIA_HPSS}, rampa={RAMPA_HZ:.0f} Hz")
    if "nmf" in modos:
        print(f"NMF ............ K={NMF_K}, iterações={NMF_ITERACOES}, seed={SEED}, KL")
    if "demucs" in modos:
        disponivel, mensagem = verificar_demucs()
        print(f"Demucs ......... {'disponível' if disponivel else 'indisponível'} "
              f"({mensagem[:70]})")
    print("=" * 78)

    linhas_gerais = []
    t_inicio = time.perf_counter()
    for nome in musicas:
        try:
            linhas_gerais.extend(processar_musica(nome, modos, catalogo))
        except Exception as exc:
            print(f"\n[erro] {nome}: {type(exc).__name__}: {exc}")
            import traceback
            traceback.print_exc()

    # --- CSV consolidado -----------------------------------------------------
    campos = ["musica", "metodo", "componente", "estabilidade_pct",
              "energia_removida_db", "pureza_banda_pct", "freq_mediana_hz",
              "nota_principal", "n_janelas_validas", "cobertura_pct",
              "sequencia_texto"]
    caminho_csv = DIR_SAIDA / "comparativo_geral.csv"
    with caminho_csv.open("w", encoding="utf-8-sig", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=campos, delimiter=",")
        escritor.writeheader()
        for linha in linhas_gerais:
            escritor.writerow({campo: linha.get(campo, "") for campo in campos})

    # --- Tabela consolidada --------------------------------------------------
    print("\n" + "=" * 100)
    print("TABELA CONSOLIDADA — todos os métodos")
    print("=" * 100)
    imprimir_tabela(
        ["música", "método", "componente", "estab. (%)", "removida (dB)",
         "pureza (%)", "f mediana (Hz)", "nota", "cobertura (%)"],
        [[
            linha["musica"], linha["metodo"], linha["componente"],
            formatar_numero(linha["estabilidade_pct"], 1),
            formatar_numero(linha["energia_removida_db"], 1),
            formatar_numero(linha["pureza_banda_pct"], 1),
            formatar_numero(linha["freq_mediana_hz"], 1),
            linha["nota_principal"],
            formatar_numero(linha["cobertura_pct"], 0),
        ] for linha in linhas_gerais],
    )

    separados = [l for l in linhas_gerais
                 if l["metodo"] != "original"
                 and np.isfinite(l["estabilidade_pct"])
                 and l["n_janelas_validas"] > 1]
    if separados:
        # A estabilidade só é comparável entre métodos que detectam nota em
        # quase todo o trecho; um stem quase mudo pode "acertar" por omissão.
        confiaveis = [l for l in separados if l["cobertura_pct"] >= 90.0]
        print("\nRanking por estabilidade das notas (métodos separados, "
              "cobertura >= 90%):")
        ranking = sorted(confiaveis or separados, key=lambda l: (
            -l["estabilidade_pct"], -l["pureza_banda_pct"]))
        for posicao, linha in enumerate(ranking[:10], start=1):
            print(f"  {posicao:2d}. {linha['musica']:<26} {linha['metodo']:<26} "
                  f"({linha['componente']:<24}) estab. {linha['estabilidade_pct']:5.1f}% | "
                  f"cob. {linha['cobertura_pct']:5.1f}% | "
                  f"pureza {linha['pureza_banda_pct']:5.1f}% | "
                  f"removida {linha['energia_removida_db']:5.1f} dB")
        melhor = ranking[0]
        print(f"\nMais limpo (estabilidade): {melhor['musica']} / {melhor['metodo']} "
              f"({melhor['componente']}), cobertura {melhor['cobertura_pct']:.1f}%.")

        excluidos = [l for l in separados if l["cobertura_pct"] < 90.0]
        if excluidos:
            print("Fora do ranking por cobrirem pouco do trecho (< 90%):")
            for linha in sorted(excluidos, key=lambda l: -l["estabilidade_pct"]):
                print(f"  - {linha['musica']:<26} {linha['metodo']:<26} "
                      f"estab. {linha['estabilidade_pct']:5.1f}% com apenas "
                      f"{linha['cobertura_pct']:4.1f}% de janelas com nota")

        print("\nRanking por energia removida (maior = mais acompanhamento descartado):")
        ranking_rem = sorted(separados, key=lambda l: -l["energia_removida_db"])
        for posicao, linha in enumerate(ranking_rem[:5], start=1):
            print(f"  {posicao}. {linha['musica']:<26} {linha['metodo']:<26} "
                  f"{linha['energia_removida_db']:5.1f} dB")

    print(f"\nCSV consolidado: {caminho_csv}")
    print(f"Tempo total: {time.perf_counter() - t_inicio:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
