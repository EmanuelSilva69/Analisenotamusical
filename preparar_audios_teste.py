#!/usr/bin/env python3
"""Prepara e triagem de áudios reais para o projeto P3 (notas de melodia).

O script baixa trechos de 35-40 s de músicas de teste com ``yt-dlp``, converte
tudo para o formato padrão do notebook (WAV mono, 16 bits, 16 kHz, pico em
-1 dBFS) e, opcionalmente, roda a separação HPSS + máscara de banda. Na
triagem, uma varredura de 10 s (passo de 2 s) escolhe os dois subtrechos mais
harmônicos/estáveis de cada faixa.

Uso típico
----------
    python preparar_audios_teste.py                  # baixa todas as faixas
    python preparar_audios_teste.py --avaliar        # baixa e roda a triagem
    python preparar_audios_teste.py --apenas fur_elise_piano --avaliar
    python preparar_audios_teste.py --sobrescrever --avaliar
    python preparar_audios_teste.py --sem-download --avaliar

Saídas
------
    audios_teste/<nome>.wav                     áudio padronizado (35-40 s)
    audios_teste/separados/<nome>_isolado.wav   instrumento-alvo isolado
    audios_teste/separados/<nome>_residuo.wav   resto da mistura
    audios_teste/separados/<nome>_preview.png   espectrogramas antes/depois
    audios_teste/triagem.csv                    resumo + subtrechos sugeridos
    audios_teste/catalogo_musicas.json          metadados dos vídeos, bandas e
                                                subtrechos icônicos

Requisitos para baixar: ``yt-dlp`` e ``ffmpeg`` no PATH. A triagem usa apenas
``numpy``, ``scipy`` e ``matplotlib`` e não precisa de rede.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import median_filter

# -----------------------------------------------------------------------------
# Parâmetros do projeto (espelham P3_Equipe4_NotasMelodia.ipynb)
# -----------------------------------------------------------------------------
FS = 16000            # frequência de amostragem [Hz]
N_FFT = 4096          # janela / FFT [amostras]
OVERLAP = 2048        # 50% de sobreposição
KERNEL_H = 9          # mediana no tempo (≈1,15 s com este hop)
KERNEL_P = 17         # mediana na frequência (≈66 Hz)
POTENCIA_HPSS = 2.0   # expoente da Wiener mask
RAMPA_HZ = 30.0       # rampa cossenoidal nas bordas da banda
LIMIAR_DB = -60.0     # limiar de energia por janela
PICO_DBFS = -1.0      # pico alvo dos WAVs de teste

# Busca do trecho mais icônico (varredura da faixa inteira de 35-40 s)
JANELA_ICONICA = 10.0     # duração da janela candidata [s]
PASSO_ICONICO = 2.0       # passo da varredura [s]
N_SUBTROCHOS = 2          # quantos subtrechos não sobrepostos guardar
MIN_COBERTURA_PCT = 40.0  # janelas com menos notas válidas são descartadas
MIN_RMS_REL_DB = -25.0    # janelas muito mais fracas que a faixa são descartadas

BASE_DIR = Path(__file__).resolve().parent
DIR_AUDIO = BASE_DIR / "audios_teste"
DIR_SEPARADOS = DIR_AUDIO / "separados"
ARQUIVO_CSV = DIR_AUDIO / "triagem.csv"
ARQUIVO_CATALOGO = DIR_AUDIO / "catalogo_musicas.json"

# -----------------------------------------------------------------------------
# Catálogo de faixas de teste
# -----------------------------------------------------------------------------
# "busca" usa ytsearch1: no yt-dlp. Troque por "url": "https://..." se preferir
# uma fonte direta (o campo "url" tem prioridade sobre "busca").
CATALOGO = [
    {
        "nome": "kung_fu_fighting_intro",
        "busca": "Carl Douglas Kung Fu Fighting official audio",
        "inicio_s": 0.0,
        "duracao_s": 40.0,
        "f_min": 400.0,
        "f_max": 1800.0,
        "descricao": "riff pentatônico com flauta/teclado + percussão entrando",
    },
    {
        "nome": "mo_li_hua_guzheng",
        "busca": "Mo Li Hua Jasmine Flower guzheng solo",
        "inicio_s": 0.0,
        "duracao_s": 40.0,
        "f_min": 200.0,
        "f_max": 1200.0,
        "descricao": "melodia tradicional chinesa pentatônica, notas espaçadas",
    },
    {
        "nome": "dizi_flute_chinese",
        "busca": "traditional Chinese bamboo flute dizi solo pentatonic",
        # ytsearch1 devolvia um improviso de outra flauta; URL verificada abaixo.
        "url": "https://www.youtube.com/watch?v=NpIF7tQqDJw",
        "inicio_s": 5.0,
        "duracao_s": 40.0,
        "f_min": 400.0,
        "f_max": 2000.0,
        "descricao": "flauta aguda, fundamental limpa e poucos harmônicos dominantes",
    },
    {
        "nome": "erhu_melody",
        "busca": "traditional Chinese erhu solo slow melody",
        "inicio_s": 5.0,
        "duracao_s": 40.0,
        "f_min": 250.0,
        "f_max": 1600.0,
        "descricao": "corda friccionada rica em harmônicos e vibrato",
    },
    {
        "nome": "pink_panther_sax",
        "busca": "Henry Mancini The Pink Panther Theme original",
        "inicio_s": 0.0,
        "duracao_s": 40.0,
        "f_min": 250.0,
        "f_max": 1100.0,
        "descricao": "sax + contrabaixo + bateria leve (três camadas)",
    },
    {
        "nome": "mario_overworld_8bit",
        "busca": "Super Mario Bros Overworld Theme original NES",
        "inicio_s": 0.0,
        "duracao_s": 35.0,
        "f_min": 300.0,
        "f_max": 1500.0,
        "descricao": "melodia aguda bem definida + linha de baixo separada",
    },
    {
        "nome": "fur_elise_piano",
        "busca": "Beethoven Fur Elise piano solo",
        "inicio_s": 0.0,
        "duracao_s": 35.0,
        "f_min": 200.0,
        "f_max": 1200.0,
        "descricao": "piano solo com notas conhecidas",
    },
]

NOMES_NOTAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# -----------------------------------------------------------------------------
# Utilidades de terminal
# -----------------------------------------------------------------------------
def secao(titulo: str) -> None:
    print()
    print("=" * 78)
    print(titulo)
    print("=" * 78)


def imprimir_tabela(cabecalho, linhas) -> None:
    """Tabela de texto alinhada, no mesmo estilo do notebook."""
    linhas = [tuple(str(valor) for valor in linha) for linha in linhas]
    cabecalho = tuple(str(coluna) for coluna in cabecalho)
    larguras = []
    for i, coluna in enumerate(cabecalho):
        largura = len(coluna)
        for linha in linhas:
            largura = max(largura, len(linha[i]))
        larguras.append(largura)

    print(" | ".join(cabecalho[i].center(larguras[i]) for i in range(len(cabecalho))))
    print("-+-".join("-" * largura for largura in larguras))
    for linha in linhas:
        print(" | ".join(linha[i].center(larguras[i]) for i in range(len(cabecalho))))


# -----------------------------------------------------------------------------
# Verificação de ferramentas externas
# -----------------------------------------------------------------------------
INSTRUCOES_INSTALACAO = """\
Instale as ferramentas que faltam e rode de novo:

  yt-dlp
    python -m pip install -U yt-dlp
    alternativas: winget install yt-dlp | choco install yt-dlp | brew install yt-dlp

  ffmpeg
    winget install ffmpeg | choco install ffmpeg | brew install ffmpeg
    Linux: sudo apt install ffmpeg
"""


def localizar_ferramentas():
    """Devolve (yt-dlp, ffmpeg) encontrados no PATH (ou None)."""
    return shutil.which("yt-dlp"), shutil.which("ffmpeg")


def exigir_ferramentas() -> tuple[str, str]:
    yt_dlp, ffmpeg = localizar_ferramentas()
    faltando = []
    if not yt_dlp:
        faltando.append("yt-dlp")
    if not ffmpeg:
        faltando.append("ffmpeg")
    if faltando:
        print(f"ERRO: não encontrei no PATH: {', '.join(faltando)}.")
        print(INSTRUCOES_INSTALACAO)
        raise SystemExit(1)
    return yt_dlp, ffmpeg


def executar(comando: list[str], ferramenta: str, timeout_s: int = 600) -> None:
    """Executa um subprocesso e transforma falha em RuntimeError legível."""
    try:
        processo = subprocess.run(
            comando,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{ferramenta} excedeu {timeout_s} s") from exc
    except OSError as exc:
        raise RuntimeError(f"não consegui executar {ferramenta}: {exc}") from exc

    if processo.returncode != 0:
        saida = (processo.stderr or processo.stdout or "").strip().splitlines()
        detalhe = saida[-1] if saida else f"código de saída {processo.returncode}"
        raise RuntimeError(f"{ferramenta} falhou: {detalhe}")


# -----------------------------------------------------------------------------
# Catálogo de metadados (consumido pelo notebook)
# -----------------------------------------------------------------------------
def data_br(valor) -> str:
    """Converte 'AAAA-MM-DD' em 'DD/MM/AAAA' (para a referência)."""
    try:
        return datetime.date.fromisoformat(str(valor)[:10]).strftime("%d/%m/%Y")
    except (TypeError, ValueError):
        return str(valor or "—")


def formatar_referencia(meta: dict) -> str:
    """Referência pronta para a seção de Referências do relatório."""
    canal = meta.get("canal") or "YouTube"
    titulo = meta.get("titulo_video") or meta.get("nome") or "Áudio"
    url = meta.get("url_youtube") or ""
    acesso = data_br(meta.get("data_acesso"))
    return (f"{canal}. {titulo}. YouTube, {acesso}. "
            f"Disponível em: {url}. Acesso em: {acesso}.")


def obter_metadados(item: dict, yt_dlp: str) -> dict:
    """Consulta título, canal e URL do vídeo sem baixar o áudio."""
    fonte = item.get("url") or f"ytsearch1:{item['busca']}"
    comando = [
        yt_dlp,
        "--no-playlist",
        "--skip-download",
        "--no-warnings",
        "--dump-single-json",
        fonte,
    ]
    try:
        processo = subprocess.run(
            comando, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("consulta de metadados excedeu 120 s") from exc

    if processo.returncode != 0:
        saida = (processo.stderr or processo.stdout or "").strip().splitlines()
        detalhe = saida[-1] if saida else f"código {processo.returncode}"
        raise RuntimeError(detalhe)

    info = json.loads(processo.stdout)
    if info.get("entries"):
        info = info["entries"][0]

    return {
        "titulo_video": info.get("title") or "",
        "canal": info.get("channel") or info.get("uploader") or "",
        "url_youtube": info.get("webpage_url") or fonte,
        "duracao_video_s": info.get("duration"),
        "data_publicacao": info.get("upload_date") or "",
    }


def atualizar_catalogo(itens: list[dict], sobrescrever: bool = False,
                       subtrechos: dict[str, list[dict]] | None = None) -> None:
    """Grava audios_teste/catalogo_musicas.json com os metadados dos vídeos.

    Só consulta o YouTube quando falta título/URL; entradas existentes são
    preservadas mesmo com --sobrescrever (que refaz apenas o áudio). ``subtrechos`` traz os
    intervalos icônicos encontrados na triagem (10 s, passo 2 s).
    """
    subtrechos = subtrechos or {}
    existentes: dict = {}
    if ARQUIVO_CATALOGO.exists():
        try:
            bruto = json.loads(ARQUIVO_CATALOGO.read_text(encoding="utf-8"))
            existentes = bruto.get("musicas", {})
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Aviso: catálogo existente inválido ({exc}); será refeito.")

    yt_dlp, _ = localizar_ferramentas()
    musicas = dict(existentes)
    hoje = datetime.date.today().isoformat()

    for item in itens:
        caminho = DIR_AUDIO / f"{item['nome']}.wav"
        if not caminho.exists():
            continue
        meta = dict(existentes.get(item["nome"], {}))
        precisa_meta = not (meta.get("titulo_video")
                            and meta.get("url_youtube"))
        if precisa_meta:
            if yt_dlp:
                try:
                    meta.update(obter_metadados(item, yt_dlp))
                except Exception as exc:  # noqa: BLE001 - metadado é opcional
                    print(f"  aviso: metadados de {item['nome']} indisponíveis ({exc})")
            else:
                print("  aviso: yt-dlp ausente; mantendo metadados já gravados.")

        meta.update({
            "nome": item["nome"],
            "arquivo": caminho.relative_to(BASE_DIR).as_posix(),
            "consulta": item.get("busca", ""),
            "inicio_s": float(item["inicio_s"]),
            "duracao_s": float(item["duracao_s"]),
            "f_min": float(item["f_min"]),
            "f_max": float(item["f_max"]),
            "data_acesso": hoje if (precisa_meta or not meta.get("data_acesso"))
                           else meta["data_acesso"],
        })
        if item["nome"] in subtrechos:
            meta["subtrechos_iconicos"] = subtrechos[item["nome"]]
        elif "subtrechos_iconicos" not in meta:
            meta["subtrechos_iconicos"] = []
        meta["referencia_formatada"] = formatar_referencia(meta)
        musicas[item["nome"]] = meta

    if not musicas:
        return

    dados = {
        "projeto": "P3 — Notas de uma melodia curta (PDS/UFMA)",
        "atualizado_em": datetime.datetime.now().isoformat(timespec="seconds"),
        "musicas": musicas,
    }
    ARQUIVO_CATALOGO.parent.mkdir(parents=True, exist_ok=True)
    ARQUIVO_CATALOGO.write_text(
        json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nCatálogo de metadados: {ARQUIVO_CATALOGO}")
    for nome in sorted(musicas):
        meta = musicas[nome]
        print(f"  {nome}: {meta.get('titulo_video') or '(sem título)'}")
        print(f"    {meta.get('referencia_formatada', '')}")
        for sub in meta.get("subtrechos_iconicos") or []:
            print(f"    subtrecho: {sub['inicio_s']:.1f}-{sub['fim_s']:.1f} s "
                  f"(H {sub['harmonico_pct']:.0f}%, estab. "
                  f"{sub['estabilidade_pct']:.0f}%)")


# -----------------------------------------------------------------------------
# Download e padronização
# -----------------------------------------------------------------------------
def normalizar_pico(sinal: np.ndarray, pico_dbfs: float = PICO_DBFS) -> np.ndarray:
    """Escala o sinal para o pico pedido em dBFS (padrão -1 dBFS)."""
    sinal = np.asarray(sinal, dtype=np.float64)
    pico = float(np.max(np.abs(sinal))) if sinal.size else 0.0
    if pico <= 0.0:
        return sinal
    return sinal * (10.0 ** (pico_dbfs / 20.0) / pico)


def float_para_pcm16(sinal: np.ndarray) -> np.ndarray:
    return np.clip(np.round(sinal * 32767.0), -32768, 32767).astype(np.int16)


def ler_wav(caminho: Path, fs_alvo: int = FS) -> np.ndarray:
    """Lê WAV (PCM inteiro ou float), converte para mono e reamostra."""
    sr, dados = wavfile.read(str(caminho))
    dados = np.asarray(dados)

    if dados.ndim > 1:
        dados = dados.mean(axis=1)
    if np.issubdtype(dados.dtype, np.integer):
        dados = dados.astype(np.float64) / float(np.iinfo(dados.dtype).max + 1)
    else:
        dados = dados.astype(np.float64)

    if sr != fs_alvo:
        divisor = math.gcd(int(sr), int(fs_alvo))
        dados = signal.resample_poly(dados, fs_alvo // divisor, sr // divisor)

    return np.ascontiguousarray(dados)


def baixar_item(item: dict, yt_dlp: str, ffmpeg: str, sobrescrever: bool) -> tuple[Path, bool]:
    """Baixa, recorta, converte e normaliza uma faixa do catálogo.

    Retorna (caminho, baixado_agora). Falhas viram RuntimeError para o chamador
    registrar e seguir para a próxima faixa.
    """
    DIR_AUDIO.mkdir(parents=True, exist_ok=True)
    destino = DIR_AUDIO / f"{item['nome']}.wav"

    if destino.exists() and not sobrescrever:
        print(f"  já existe: {destino.name} (use --sobrescrever para refazer)")
        return destino, False

    fonte = item.get("url") or f"ytsearch1:{item['busca']}"
    inicio = float(item["inicio_s"])
    duracao = float(item["duracao_s"])

    with tempfile.TemporaryDirectory(prefix="p3_yt_") as pasta_temp:
        temp = Path(pasta_temp)
        bruto = temp / "bruto.%(ext)s"

        print(f"  yt-dlp: {fonte}")
        executar(
            [
                yt_dlp,
                "--no-playlist",
                "--no-warnings",
                "--quiet",
                "--force-overwrite",
                "--no-part",
                "--max-filesize", "200M",
                "--retries", "3",
                "--socket-timeout", "30",
                "-f", "bestaudio/best",
                "-o", str(bruto),
                fonte,
            ],
            "yt-dlp",
        )

        baixados = sorted(
            p for p in temp.glob("bruto.*")
            if p.is_file() and p.suffix.lower() not in {".part", ".ytdl"}
        )
        if not baixados:
            raise RuntimeError("yt-dlp terminou sem gerar arquivo de áudio")
        arquivo_bruto = baixados[0]

        convertido = temp / "convertido.wav"
        print(f"  ffmpeg: recorte {inicio:.1f}s + {duracao:.1f}s -> mono 16 kHz")
        executar(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-ss", f"{inicio:.3f}",
                "-t", f"{duracao:.3f}",
                "-i", str(arquivo_bruto),
                "-vn",
                "-ac", "1",
                "-ar", str(FS),
                "-sample_fmt", "s16",
                str(convertido),
            ],
            "ffmpeg",
        )

        if not convertido.exists() or convertido.stat().st_size == 0:
            raise RuntimeError("ffmpeg não produziu WAV válido")

        sinal = ler_wav(convertido)
        sinal = normalizar_pico(sinal)

    wavfile.write(str(destino), FS, float_para_pcm16(sinal))
    print(f"  salvo: {destino}  ({sinal.size / FS:.2f} s, pico {PICO_DBFS:.0f} dBFS)")
    return destino, True


def preparar_audios(itens: list[dict], sobrescrever: bool) -> list[tuple[str, str]]:
    """Baixa todas as faixas pedidas; devolve [(nome, erro), ...] das falhas."""
    pendentes = [
        item for item in itens
        if sobrescrever or not (DIR_AUDIO / f"{item['nome']}.wav").exists()
    ]
    if not pendentes:
        print("Todas as faixas pedidas já existem; nada para baixar.")
        return []

    yt_dlp, ffmpeg = exigir_ferramentas()
    falhas: list[tuple[str, str]] = []

    for indice, item in enumerate(itens, start=1):
        secao(f"[{indice}/{len(itens)}] {item['nome']}  ({item['descricao']})")
        try:
            baixar_item(item, yt_dlp, ffmpeg, sobrescrever)
        except Exception as exc:  # noqa: BLE001 - falha por faixa, segue adiante
            print(f"  FALHOU: {exc}")
            falhas.append((item["nome"], str(exc)))

    return falhas


# -----------------------------------------------------------------------------
# Separação HPSS + máscara de banda (mesma lógica do notebook)
# -----------------------------------------------------------------------------
def calcular_stft(sinal: np.ndarray):
    sinal = np.asarray(sinal, dtype=float).ravel()
    if sinal.size < N_FFT:
        sinal = np.pad(sinal, (0, N_FFT - sinal.size))
    return signal.stft(
        sinal,
        fs=FS,
        window="hann",
        nperseg=N_FFT,
        noverlap=OVERLAP,
        nfft=N_FFT,
        detrend=False,
        boundary="zeros",
        padded=True,
    )


def reconstruir_istft(Zxx: np.ndarray, n_amostras: int) -> np.ndarray:
    _, sinal = signal.istft(
        Zxx,
        fs=FS,
        window="hann",
        nperseg=N_FFT,
        noverlap=OVERLAP,
        nfft=N_FFT,
        boundary=True,
    )
    sinal = np.asarray(sinal, dtype=float)
    if sinal.size < n_amostras:
        sinal = np.pad(sinal, (0, n_amostras - sinal.size))
    return sinal[:n_amostras]


def mascara_banda_suave(f: np.ndarray, f_min: float, f_max: float,
                        rampa_hz: float = RAMPA_HZ) -> np.ndarray:
    rampa = max(float(rampa_hz), 1e-6)
    subida = np.clip((f - (f_min - rampa / 2.0)) / rampa, 0.0, 1.0)
    descida = np.clip(((f_max + rampa / 2.0) - f) / rampa, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * subida)) * (0.5 - 0.5 * np.cos(np.pi * descida))


def separar_instrumento(sinal: np.ndarray, f_min: float, f_max: float) -> dict:
    """HPSS + máscara de banda + ISTFT, preservando a fase original."""
    sinal = np.asarray(sinal, dtype=float).ravel()
    f, t, Zxx = calcular_stft(sinal)
    mag = np.abs(Zxx)
    fase = np.angle(Zxx)

    H = median_filter(mag, size=(1, KERNEL_H), mode="reflect")
    P = median_filter(mag, size=(KERNEL_P, 1), mode="reflect")
    Hp = H ** POTENCIA_HPSS
    Pp = P ** POTENCIA_HPSS
    eps = 1e-12 * (float(Hp.max() + Pp.max()) + 1e-30)
    M_hpss = np.clip(Hp / (Hp + Pp + eps), 0.0, 1.0)

    M_banda = mascara_banda_suave(f, f_min, f_max)
    M_alvo = M_hpss * M_banda[:, np.newaxis]

    Z_isolado = (mag * M_alvo) * np.exp(1j * fase)
    Z_residuo = (mag * (1.0 - M_alvo)) * np.exp(1j * fase)

    audio_isolado = reconstruir_istft(Z_isolado, sinal.size)
    audio_residuo = reconstruir_istft(Z_residuo, sinal.size)

    return {
        "audio_mistura": sinal,
        "audio_isolado": audio_isolado,
        "audio_residuo": audio_residuo,
        "f": f,
        "t": t,
        "Zxx": Zxx,
        "mag": mag,
        "H": H,
        "P": P,
        "M_hpss": M_hpss,
        "M_alvo": M_alvo,
        "S_original": 20.0 * np.log10(mag + 1e-12),
        "S_isolado": 20.0 * np.log10(np.abs(Z_isolado) + 1e-12),
    }


# -----------------------------------------------------------------------------
# Detecção de notas e métricas da triagem
# -----------------------------------------------------------------------------
def freq_para_nota(freq: float, a4: float = 440.0) -> str:
    if freq is None or not np.isfinite(freq) or freq <= 0:
        return "---"
    semitons = 12.0 * math.log2(freq / a4)
    k = int(round(semitons))
    indice = (k + 9) % 12
    oitava = 4 + (k + 9) // 12
    return f"{NOMES_NOTAS[indice]}{oitava}"


def potencia_faixas(sinal: np.ndarray, f_min: float, f_max: float) -> tuple[float, float]:
    """Potência integrada dentro/fora da banda, via Welch."""
    sinal = np.asarray(sinal, dtype=float)
    if sinal.size < 8:
        return 0.0, 0.0
    nperseg = int(min(4096, 2 ** int(np.log2(max(256, sinal.size)))))
    nperseg = min(nperseg, sinal.size)
    f, Pxx = signal.welch(sinal, fs=FS, nperseg=nperseg, window="hann",
                          scaling="density", detrend=False)
    dentro = (f >= f_min) & (f <= f_max)
    df = float(f[1] - f[0]) if f.size > 1 else 1.0
    return float(np.sum(Pxx[dentro]) * df), float(np.sum(Pxx[~dentro]) * df)


def detectar_notas(sinal: np.ndarray, f_min: float, f_max: float) -> dict:
    """Pico espectral na banda por janela (o isolado já está limitado em banda)."""
    f, t, Zxx = calcular_stft(sinal)
    mag = np.abs(Zxx)
    banda = (f >= f_min) & (f <= f_max)
    if not banda.any():
        raise ValueError(f"a banda [{f_min:.0f}, {f_max:.0f}] Hz não contém bins")

    energia = np.sum(mag ** 2, axis=0)
    energia_db = 10.0 * np.log10(energia / (energia.max() + 1e-300) + 1e-300)
    validas = energia_db >= LIMIAR_DB

    indices = np.argmax(mag[banda, :], axis=0)
    freqs = np.where(validas, f[banda][indices], np.nan)
    notas = np.array([freq_para_nota(valor) for valor in freqs], dtype=object)

    return {"f": f, "t": t, "freqs": freqs, "notas": notas, "validas": validas,
            "mag": mag}


def resumir_sequencia(deteccao: dict) -> list[dict]:
    """Colapsa janelas consecutivas com a mesma nota."""
    blocos: list[dict] = []
    for i, tempo in enumerate(deteccao["t"]):
        if not deteccao["validas"][i]:
            continue
        nota = str(deteccao["notas"][i])
        if blocos and blocos[-1]["nota"] == nota:
            blocos[-1]["fim"] = float(tempo)
            blocos[-1]["freqs"].append(float(deteccao["freqs"][i]))
        else:
            blocos.append({"nota": nota, "inicio": float(tempo),
                           "fim": float(tempo),
                           "freqs": [float(deteccao["freqs"][i])]})
    return blocos


def sequencia_para_texto(blocos: list[dict], maximo: int = 16) -> str:
    if not blocos:
        return "—"
    partes = [f"{b['nota']}({b['fim'] - b['inicio']:.1f}s)" for b in blocos[:maximo]]
    if len(blocos) > maximo:
        partes.append("…")
    return " ".join(partes)


def _razao_db(numerador: float, denominador: float) -> float:
    return 10.0 * math.log10((numerador + 1e-20) / (denominador + 1e-20))


def _hp_banda(resultado: dict, f_min: float, f_max: float) -> tuple[float, float, float]:
    """Percentuais harmônico/percussivo e relação H/P dentro da banda."""
    banda = (resultado["f"] >= f_min) & (resultado["f"] <= f_max)
    energia_h = float(np.sum(resultado["H"][banda] ** 2))
    energia_p = float(np.sum(resultado["P"][banda] ** 2))
    total_hp = energia_h + energia_p + 1e-20
    harmonico_pct = 100.0 * energia_h / total_hp
    percussivo_pct = 100.0 - harmonico_pct
    return harmonico_pct, percussivo_pct, _razao_db(energia_h, energia_p)


def estabilidade_notas(deteccao: dict, t_ini: float = 0.0,
                       t_fim: float | None = None) -> float:
    """Estabilidade das notas (0-100) dentro de um intervalo.

    Agrupa janelas consecutivas com a mesma nota e mede o espalhamento em
    cents em torno da mediana de cada grupo. Notas limpas e sustentadas ficam
    perto de 100; vibrato largo, ruído e saltos espúrios reduzem o valor.
    """
    tempos = np.asarray(deteccao["t"], dtype=float)
    freqs = np.asarray(deteccao["freqs"], dtype=float)
    notas = np.asarray(deteccao["notas"], dtype=object)
    validas = np.asarray(deteccao["validas"], dtype=bool)
    if t_fim is None:
        t_fim = float(tempos[-1]) if tempos.size else 0.0
    dentro = (tempos >= t_ini) & (tempos <= t_fim) & validas & np.isfinite(freqs)
    if np.count_nonzero(dentro) < 2:
        return 0.0

    indices = np.flatnonzero(dentro)
    estabilidades: list[float] = []
    pesos: list[int] = []
    inicio = 0
    while inicio < indices.size:
        fim = inicio + 1
        while (fim < indices.size and notas[indices[fim]] == notas[indices[inicio]]
               and indices[fim] == indices[fim - 1] + 1):
            fim += 1
        grupo = indices[inicio:fim]
        if grupo.size >= 2:
            cents = 1200.0 * np.log2(freqs[grupo] / 440.0)
            desvio = float(np.median(np.abs(cents - np.median(cents))))
            estabilidades.append(100.0 * math.exp(-desvio / 100.0))
            pesos.append(int(grupo.size))
        inicio = fim

    if not estabilidades:
        return 0.0
    return float(np.average(estabilidades, weights=pesos))


def buscar_subtrechos(sinal: np.ndarray, f_min: float, f_max: float,
                      janela: float = JANELA_ICONICA, passo: float = PASSO_ICONICO,
                      n: int = N_SUBTROCHOS) -> list[dict]:
    """Varre a faixa e escolhe os melhores subtrechos de ``janela`` segundos.

    Cada candidato é separado (HPSS + banda), e o ranking combina a proporção
    de energia harmônica na banda-alvo com a estabilidade das notas. Janelas
    com pouca cobertura de notas ou muito mais fracas que a faixa são ignoradas.
    Os escolhidos não se sobrepõem.
    """
    sinal = np.asarray(sinal, dtype=float).ravel()
    duracao = sinal.size / FS
    if duracao <= janela + 1e-9:
        return []

    janela_n = int(round(janela * FS))
    passo_n = max(1, int(round(passo * FS)))
    rms_ref = float(np.sqrt(np.mean(sinal ** 2) + 1e-30))
    candidatos: list[dict] = []

    for inicio_n in range(0, sinal.size - janela_n + 1, passo_n):
        trecho = sinal[inicio_n:inicio_n + janela_n]
        rms = float(np.sqrt(np.mean(trecho ** 2) + 1e-30))
        if 20.0 * math.log10((rms + 1e-30) / (rms_ref + 1e-30)) < MIN_RMS_REL_DB:
            continue
        try:
            separado = separar_instrumento(trecho, f_min, f_max)
            deteccao = detectar_notas(separado["audio_isolado"], f_min, f_max)
        except Exception:  # noqa: BLE001 - candidato ruim não derruba a triagem
            continue

        cobertura = 100.0 * float(np.mean(deteccao["validas"]))
        if cobertura < MIN_COBERTURA_PCT:
            continue
        harmonico_pct, percussivo_pct, _ = _hp_banda(separado, f_min, f_max)
        estabilidade_pct = estabilidade_notas(deteccao)
        pontuacao = harmonico_pct + 0.15 * estabilidade_pct
        candidatos.append({
            "inicio_s": round(inicio_n / FS, 2),
            "fim_s": round(min(duracao, (inicio_n + janela_n) / FS), 2),
            "pontuacao": round(pontuacao, 2),
            "harmonico_pct": round(harmonico_pct, 1),
            "percussivo_pct": round(percussivo_pct, 1),
            "estabilidade_pct": round(estabilidade_pct, 1),
            "cobertura_pct": round(cobertura, 1),
        })

    # Guloso: melhor pontuação primeiro, sem sobrepor os já escolhidos.
    escolhidos: list[dict] = []
    for candidato in sorted(candidatos, key=lambda c: c["pontuacao"], reverse=True):
        if all(candidato["fim_s"] <= escolhido["inicio_s"]
               or candidato["inicio_s"] >= escolhido["fim_s"]
               for escolhido in escolhidos):
            escolhidos.append(candidato)
        if len(escolhidos) >= n:
            break
    return escolhidos[:n]


def formatar_subtrecho(subtrechos: list[dict], indice: int) -> str:
    if indice >= len(subtrechos):
        return ""
    sub = subtrechos[indice]
    return f"{sub['inicio_s']:.1f}-{sub['fim_s']:.1f}"


# -----------------------------------------------------------------------------
# Triagem de uma faixa
# -----------------------------------------------------------------------------
def gerar_preview(nome: str, resultado: dict, deteccao: dict,
                  f_min: float, f_max: float, destino: Path,
                  subtrechos: list[dict] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f, t = resultado["f"], resultado["t"]
    referencia = float(resultado["S_original"].max())
    f_max_plot = min(FS / 2.0, max(2500.0, 2.0 * f_max))
    melhor = subtrechos[0] if subtrechos else None

    fig = plt.figure(figsize=(12.5, 4.3))
    grade = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.035], wspace=0.08)
    axs = [fig.add_subplot(grade[0, 0]), fig.add_subplot(grade[0, 1])]
    cax = fig.add_subplot(grade[0, 2])

    for ax, matriz, titulo, trilha in (
        (axs[0], resultado["S_original"], "Mistura original", None),
        (axs[1], resultado["S_isolado"], "Isolado (HPSS + banda)", deteccao["freqs"]),
    ):
        imagem = ax.pcolormesh(t, f, matriz, shading="nearest", cmap="magma",
                               vmin=referencia - 70.0, vmax=referencia)
        ax.axhspan(f_min, f_max, color="cyan", alpha=0.07)
        for limite in (f_min, f_max):
            ax.axhline(limite, color="cyan", lw=1.0, ls="--")
        if melhor is not None:
            ax.axvspan(melhor["inicio_s"], melhor["fim_s"], facecolor="gold",
                       alpha=0.20, edgecolor="gold", lw=1.0, ls="--")
        if trilha is not None:
            ax.plot(t, trilha, color="lime", lw=1.2, marker="o", ms=2.8,
                    label="$f_0$ detectado")
            ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Tempo [s]")
        ax.set_ylim(0, f_max_plot)
    axs[0].set_ylabel("Frequência [Hz]")
    axs[1].tick_params(labelleft=False)

    fig.colorbar(imagem, cax=cax, label="Magnitude [dB]")
    titulo = f"{nome} — banda [{f_min:.0f}, {f_max:.0f}] Hz"
    if melhor is not None:
        titulo += (f" — melhor 10 s: {melhor['inicio_s']:.1f}-{melhor['fim_s']:.1f} s"
                   f" (H {melhor['harmonico_pct']:.0f}%)")
    fig.suptitle(titulo, fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.84, bottom=0.14)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def triar_item(item: dict) -> dict:
    """Roda separação, detecta notas, salva áudios/figura e devolve a linha."""
    nome = item["nome"]
    caminho = DIR_AUDIO / f"{nome}.wav"
    f_min, f_max = float(item["f_min"]), float(item["f_max"])

    try:
        sinal = ler_wav(caminho)
    except Exception as exc:  # noqa: BLE001 - mensagem amigável no CSV
        raise ValueError(f"não consegui ler o WAV ({exc})") from exc
    if sinal.size == 0:
        raise ValueError("WAV vazio")

    resultado = separar_instrumento(sinal, f_min, f_max)
    deteccao = detectar_notas(resultado["audio_isolado"], f_min, f_max)
    blocos = resumir_sequencia(deteccao)

    # A STFT usa padding; limita os blocos ao fim real do áudio.
    duracao = sinal.size / FS
    for bloco in blocos:
        bloco["inicio"] = min(bloco["inicio"], duracao)
        bloco["fim"] = min(bloco["fim"], duracao)
    blocos = [bloco for bloco in blocos if bloco["fim"] > bloco["inicio"]]

    # Métricas de energia
    dentro_mix, fora_mix = potencia_faixas(sinal, f_min, f_max)
    dentro_iso, fora_iso = potencia_faixas(resultado["audio_isolado"], f_min, f_max)
    dentro_res, fora_res = potencia_faixas(resultado["audio_residuo"], f_min, f_max)

    energia_removida_db = _razao_db(dentro_mix + fora_mix, dentro_res + fora_res)
    atenuacao_fora_db = _razao_db(fora_mix, fora_iso)
    razao_banda_db = _razao_db(dentro_iso, dentro_mix)

    # Proporção harmônico/percussivo dentro da banda (decomposição HPSS)
    harmonico_pct, percussivo_pct, relacao_hp_db = _hp_banda(resultado, f_min, f_max)
    indice_limpeza_db = razao_banda_db + relacao_hp_db

    # Varredura de 10 s (passo 2 s) para achar os trechos mais limpos
    subtrechos = buscar_subtrechos(sinal, f_min, f_max)
    print(f"  subtrechos icônicos: "
          + (" | ".join(f"{s['inicio_s']:.1f}-{s['fim_s']:.1f} s "
                         f"(H {s['harmonico_pct']:.0f}%, "
                         f"estab. {s['estabilidade_pct']:.0f}%)" for s in subtrechos)
             or "nenhum candidato com cobertura suficiente"))

    # Arquivos para escuta
    DIR_SEPARADOS.mkdir(parents=True, exist_ok=True)
    wavfile.write(DIR_SEPARADOS / f"{nome}_isolado.wav", FS,
                  float_para_pcm16(normalizar_pico(resultado["audio_isolado"])))
    wavfile.write(DIR_SEPARADOS / f"{nome}_residuo.wav", FS,
                  float_para_pcm16(normalizar_pico(resultado["audio_residuo"])))
    gerar_preview(nome, resultado, deteccao, f_min, f_max,
                  DIR_SEPARADOS / f"{nome}_preview.png", subtrechos=subtrechos)

    return {
        "nome": nome,
        "banda_hz": f"{f_min:.0f}-{f_max:.0f}",
        "duracao_s": round(sinal.size / FS, 2),
        "subtrecho_1": formatar_subtrecho(subtrechos, 0),
        "subtrecho_2": formatar_subtrecho(subtrechos, 1),
        "t_ini_sugerido": (f"{subtrechos[0]['inicio_s']:.1f}" if subtrechos else ""),
        "t_fim_sugerido": (f"{subtrechos[0]['fim_s']:.1f}" if subtrechos else ""),
        "energia_removida_db": round(energia_removida_db, 2),
        "atenuacao_fora_banda_db": round(atenuacao_fora_db, 2),
        "razao_energia_banda_db": round(razao_banda_db, 2),
        "harmonico_pct": round(harmonico_pct, 1),
        "percussivo_pct": round(percussivo_pct, 1),
        "relacao_hp_db": round(relacao_hp_db, 2),
        "indice_limpeza_db": round(indice_limpeza_db, 2),
        "sequencia_notas": sequencia_para_texto(blocos),
        "arquivo": str(caminho),
        "erro": "",
        "subtrechos": subtrechos,
    }


def triagem(itens: list[dict]) -> tuple[int, dict[str, list[dict]]]:
    """Avalia as faixas disponíveis e grava CSV + resumo no terminal.

    Devolve (número de faixas que falharam, subtrechos icônicos por faixa).
    """
    registros: list[dict] = []
    ausentes: list[str] = []

    for indice, item in enumerate(itens, start=1):
        nome = item["nome"]
        caminho = DIR_AUDIO / f"{nome}.wav"
        secao(f"[{indice}/{len(itens)}] triagem: {nome}")
        if not caminho.exists():
            print(f"  ausente: {caminho.name} (baixe antes de avaliar)")
            ausentes.append(nome)
            continue
        try:
            registro = triar_item(item)
        except Exception as exc:  # noqa: BLE001 - falha por faixa, segue adiante
            print(f"  FALHOU: {exc}")
            registros.append({
                "nome": nome,
                "banda_hz": f"{float(item['f_min']):.0f}-{float(item['f_max']):.0f}",
                "duracao_s": "",
                "subtrecho_1": "",
                "subtrecho_2": "",
                "t_ini_sugerido": "",
                "t_fim_sugerido": "",
                "energia_removida_db": "",
                "atenuacao_fora_banda_db": "",
                "razao_energia_banda_db": "",
                "harmonico_pct": "",
                "percussivo_pct": "",
                "relacao_hp_db": "",
                "indice_limpeza_db": "",
                "sequencia_notas": "",
                "arquivo": str(caminho),
                "erro": str(exc),
            })
            continue

        registros.append(registro)
        print(f"  energia removida .... {registro['energia_removida_db']:+.1f} dB")
        print(f"  atenuação fora ...... {registro['atenuacao_fora_banda_db']:+.1f} dB")
        print(f"  razão na banda ...... {registro['razao_energia_banda_db']:+.2f} dB")
        print(f"  harmônico/percussivo  {registro['harmonico_pct']:.0f}% / "
              f"{registro['percussivo_pct']:.0f}%")
        print(f"  notas ............... {registro['sequencia_notas']}")

    if not registros:
        print("\nNenhuma faixa avaliada.")
        return 0, {}

    # CSV ordenado pelo índice de limpeza (melhores primeiro)
    sucesso = [r for r in registros if not r["erro"]]
    sucesso.sort(key=lambda r: r["indice_limpeza_db"], reverse=True)
    ordenados = sucesso + [r for r in registros if r["erro"]]
    subtrechos_por_musica = {
        registro["nome"]: registro["subtrechos"]
        for registro in registros if registro.get("subtrechos")
    }

    DIR_AUDIO.mkdir(parents=True, exist_ok=True)
    campos = ["nome", "banda_hz", "duracao_s", "subtrecho_1", "subtrecho_2",
              "t_ini_sugerido", "t_fim_sugerido", "energia_removida_db",
              "atenuacao_fora_banda_db", "razao_energia_banda_db",
              "harmonico_pct", "percussivo_pct", "relacao_hp_db",
              "indice_limpeza_db", "sequencia_notas", "arquivo", "erro"]
    with ARQUIVO_CSV.open("w", encoding="utf-8-sig", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=campos)
        escritor.writeheader()
        for registro in ordenados:
            escritor.writerow({campo: registro.get(campo, "") for campo in campos})

    secao("Resumo da triagem")
    linhas = []
    for registro in ordenados:
        if registro["erro"]:
            linhas.append([registro["nome"], registro["banda_hz"], "ERRO", "-", "-",
                           "-", registro["erro"][:40]])
        else:
            linhas.append([
                registro["nome"],
                registro["banda_hz"],
                f"{registro['energia_removida_db']:+.1f}",
                f"{registro['harmonico_pct']:.0f}/{registro['percussivo_pct']:.0f}",
                f"{registro['atenuacao_fora_banda_db']:+.1f}",
                f"{registro['indice_limpeza_db']:+.1f}",
                registro["sequencia_notas"][:60],
            ])
    imprimir_tabela(["faixa", "banda (Hz)", "removida (dB)", "H/P (%)",
                     "fora (dB)", "índice", "notas"], linhas)

    if subtrechos_por_musica:
        print("\nSubtrechos icônicos (janela de 10 s, passo de 2 s):")
        for nome, lista in subtrechos_por_musica.items():
            partes = [f"{s['inicio_s']:.1f}-{s['fim_s']:.1f} s "
                      f"(H {s['harmonico_pct']:.0f}%, estab. {s['estabilidade_pct']:.0f}%)"
                      for s in lista]
            print(f"  {nome}: " + " | ".join(partes))

    print(f"\nCSV: {ARQUIVO_CSV}")
    print(f"Áudios separados e previews: {DIR_SEPARADOS}")
    if ausentes:
        print(f"Faixas ausentes (não avaliadas): {', '.join(ausentes)}")

    if sucesso:
        print("\nSeparação mais limpa (maior índice = energia da banda preservada "
              "+ dominância harmônica no isolado):")
        for posicao, registro in enumerate(sucesso[:3], start=1):
            print(f"  {posicao}. {registro['nome']}: índice "
                  f"{registro['indice_limpeza_db']:+.1f} dB | "
                  f"banda {registro['razao_energia_banda_db']:+.1f} dB | "
                  f"H/P {registro['harmonico_pct']:.0f}/{registro['percussivo_pct']:.0f} "
                  f"| fora {registro['atenuacao_fora_banda_db']:+.1f} dB")
        print("\nObs.: faixas com muita percussão caem no índice; solos melódicos "
              "sobem. A coluna 'fora (dB)' mostra o quanto do acompanhamento "
              "externo à banda foi removido.")

    return (len([registro for registro in registros if registro["erro"]]),
            subtrechos_por_musica)


# -----------------------------------------------------------------------------
# Linha de comando
# -----------------------------------------------------------------------------
def filtrar_itens(nomes: list[str] | None) -> list[dict]:
    if not nomes:
        return list(CATALOGO)

    disponiveis = {item["nome"] for item in CATALOGO}
    desconhecidos = [nome for nome in nomes if nome not in disponiveis]
    if desconhecidos:
        print(f"Nomes desconhecidos: {', '.join(desconhecidos)}")
        print(f"Disponíveis: {', '.join(sorted(disponiveis))}")
        raise SystemExit(2)
    return [item for item in CATALOGO if item["nome"] in nomes]


def listar_catalogo() -> None:
    imprimir_tabela(
        ["nome", "início (s)", "duração (s)", "banda (Hz)", "busca"],
        [[item["nome"], f"{item['inicio_s']:.1f}", f"{item['duracao_s']:.1f}",
          f"{item['f_min']:.0f}-{item['f_max']:.0f}",
          item.get("url") or item["busca"]] for item in CATALOGO],
    )


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Baixa e prepara áudios reais de teste para o projeto P3.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--apenas", nargs="+", metavar="NOME",
        help="processa somente as faixas com esses nomes (veja --lista)")
    parser.add_argument(
        "--sobrescrever", action="store_true",
        help="refaz o download mesmo que o WAV já exista")
    parser.add_argument(
        "--avaliar", action="store_true",
        help="roda a separação HPSS + banda e a triagem nos WAVs")
    parser.add_argument(
        "--sem-download", action="store_true",
        help="não baixa nada; apenas avalia os WAVs já presentes")
    parser.add_argument(
        "--lista", action="store_true",
        help="lista o catálogo de faixas e sai")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)

    if args.lista:
        listar_catalogo()
        return 0

    itens = filtrar_itens(args.apenas)
    if not itens:
        print("Nenhuma faixa selecionada.")
        return 1

    print(f"Diretório de trabalho: {DIR_AUDIO}")
    falhas_download: list[tuple[str, str]] = []
    erros_triagem = 0
    subtrechos: dict[str, list[dict]] = {}

    if not args.sem_download:
        falhas_download = preparar_audios(itens, args.sobrescrever)
    else:
        print("--sem-download: pulando a etapa de download.")

    if args.avaliar:
        erros_triagem, subtrechos = triagem(itens)
    elif not args.sem_download:
        print("\nDownload concluído. Rode com --avaliar para a triagem de PDS.")

    atualizar_catalogo(itens, args.sobrescrever, subtrechos)

    if falhas_download:
        secao("Faixas que falharam no download")
        for nome, erro in falhas_download:
            print(f"  {nome}: {erro}")
    return 1 if (falhas_download or erros_triagem) else 0


if __name__ == "__main__":
    sys.exit(main())
