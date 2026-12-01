"""Gera `demo_notas_melodia.html`: áudio, espectrograma e notas em um arquivo.

Os dados vêm de `resultados_p3.json` (notas, métricas, validação) e dos WAVs de
`audios_teste/`. O HTML final é autocontido: áudio em base64, espectrograma como
matriz de bytes e nenhuma dependência externa, então abre direto do disco.

Uso:
    .venv/Scripts/python.exe gerar_demo_html.py
"""
from __future__ import annotations

import base64
import io
import json

import wave
from pathlib import Path

import numpy as np
from scipy import signal

RAIZ = Path(__file__).resolve().parent
FS = 16000

TEMPLATE = RAIZ / "demo_notas_template.html"
SAIDA = RAIZ / "demo_notas_melodia.html"
RESULTADOS = RAIZ / "resultados_p3.json"

#: Faixas da demo: trecho do JSON, limite de frequência da imagem e resolução.
FAIXAS = [
    {
        "nome": "fur_elise_piano",
        "rotulo": "Für Elise — mão direita",
        "f_hi": 2600.0,
        "bins": 220,
        "hop_imagem": 400,
    },
    {
        "nome": "pink_panther_sax",
        "rotulo": "Pink Panther — sax",
        "f_hi": 1600.0,
        "bins": 200,
        "hop_imagem": 400,
    },
]

PISO_DB = -70.0


def ler_wav(caminho: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(caminho)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{caminho}: esperado mono 16 bits")
        fs = w.getframerate()
        bruto = w.readframes(w.getnframes())
    dados = np.frombuffer(bruto, dtype="<i2").astype(np.float64) / 32768.0
    return dados, fs


def recortar(nome: str, inicio: float, fim: float) -> np.ndarray:
    dados, fs = ler_wav(RAIZ / "audios_teste" / f"{nome}.wav")
    if fs != FS:
        raise SystemExit(f"{nome}: fs {fs} != {FS}")
    seg = dados[int(round(inicio * fs)):int(round(fim * fs))].copy()
    seg -= seg.mean()
    pico = float(np.max(np.abs(seg))) or 1.0
    return seg / pico * 0.9


def wav_base64(seg: np.ndarray, fs: int = FS) -> str:
    pcm = np.round(np.clip(seg, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def matriz_espectro(seg: np.ndarray, n_win: int, n_fft: int, f_hi: float,
                    bins: int, hop: int) -> np.ndarray:
    """STFT -> matriz (bins x frames) em uint8, normalizada no pico (0 dB)."""
    f, t, Z = signal.stft(
        seg, fs=FS, window="hann", nperseg=n_win, noverlap=n_win - hop,
        nfft=n_fft, detrend=False, boundary="zeros", padded=True,
    )
    db = 20.0 * np.log10(np.abs(Z) + 1e-12)
    db -= db.max()

    duracao = seg.size / FS
    frames = int(np.searchsorted(t, duracao + 1e-9))
    frames = max(1, min(frames, t.size))
    db = db[:, :frames]

    bordas = np.linspace(0.0, f_hi, bins + 1)
    saida = np.zeros((bins, frames), dtype=np.uint8)
    escala = 255.0 / -PISO_DB
    for b in range(bins):
        idx = np.where((f >= bordas[b]) & (f < bordas[b + 1]))[0]
        if idx.size == 0:
            centro = 0.5 * (bordas[b] + bordas[b + 1])
            idx = np.array([int(np.argmin(np.abs(f - centro)))])
        bloco = db[idx, :].max(axis=0)
        saida[b] = np.clip((bloco - PISO_DB) * escala, 0, 255).astype(np.uint8)
    return saida


def campo(dicionario: dict, *nomes, origem: str):
    for nome in nomes:
        if nome in dicionario:
            return dicionario[nome]
    raise SystemExit(f"{origem}: nenhum de {nomes} em {sorted(dicionario)}")


def montar_faixa(cfg: dict, resultados: dict) -> dict:
    nome = cfg["nome"]
    bloco = resultados[nome]
    preset = bloco["preset"]
    inicio, fim = (float(v) for v in bloco["trecho_s"])
    seg = recortar(nome, inicio, fim)
    duracao = seg.size / FS

    matriz = matriz_espectro(seg, preset["n_win"], preset["n_fft"],
                             cfg["f_hi"], cfg["bins"], cfg["hop_imagem"])

    notas = [{
        "t0": float(n["t_inicio_s"]),
        "t1": float(n["t_fim_s"]),
        "midi": int(n["midi"]),
        "f": float(n["freq_mediana_hz"]),
        "cifra": n["nota_cifra"],
        "pt": n["nota_pt"],
        "eCal": float(n["erro_cents"]),
        "e440": float(n["erro_cents_440"]),
    } for n in bloco["notas"]]

    midis = [n["midi"] for n in notas] or [60]
    f0 = [[round(float(tt), 3), round(float(ff), 2)]
          for tt, ff, _ in bloco["curva_f0"] if ff is not None]

    resumo = bloco["metricas"]
    metricas = {
        "n_notas": int(campo(resumo, "n_notas", origem=nome)),
        "cobertura_pct": float(campo(resumo, "cobertura_pct", origem=nome)),
        "desvio_440": float(campo(resumo, "desvio_medio_abs_cents_440", origem=nome)),
        "desvio_calib": float(campo(resumo, "desvio_medio_abs_cents", origem=nome)),
        "estabilidade": float(campo(resumo, "estabilidade_pct", origem=nome)),
        "energia_db": float(campo(resumo, "energia_removida_db", origem=nome)),
    }

    validacao = None
    if bloco.get("validacao"):
        v = bloco["validacao"]
        validacao = {
            "percentual": float(v["percentual"]),
            "recuperadas": int(v["recuperadas"]),
            "total_esperado": int(v["total_esperado"]),
            "faltando": v.get("faltando") or [],
        }

    df_imagem = cfg["f_hi"] / cfg["bins"]
    dur_janela = 1000.0 * preset["n_win"] / FS
    legendas = {
        "espectro": (
            f'Espectrograma do trecho de {duracao:.2f} s: STFT Hann com janela de '
            f'<code>{preset["n_win"]}</code> amostras ({dur_janela:.0f} ms) e '
            f'zero-padding para <code>{preset["n_fft"]}</code> '
            f'(Δf = {FS / preset["n_fft"]:.2f} Hz), imagem com hop de '
            f'{1000.0 * cfg["hop_imagem"] / FS:.0f} ms e {cfg["bins"]} faixas de '
            f'{df_imagem:.1f} Hz. Os traços horizontais pontilhados marcam a banda '
            f'analisada e a linha vertical é o instante do áudio. As curvas claras que '
            f'acompanham a melodia são o pente harmônico h·f0 da máscara (h = 1 até '
            f'{preset["n_harmonicos"]}); no trecho da nota ativa elas ficam sólidas e o '
            f'quadrado branco marca o bin mantido.'
        ),
        "geral": (
            f'Fonte do áudio: {bloco.get("referencia_formatada", "—")} '
            f'As notas, a curva <code>f0</code> e as métricas vêm do detector '
            f'(seção 4.6 do notebook); a síntese usa seno + 2º harmônico com envelope '
            f'de 15 ms, como no notebook.'
        ),
    }

    return {
        "nome": nome,
        "rotulo": cfg["rotulo"],
        "descricao": cfg.get("descricao", ""),
        "duracao": round(duracao, 4),
        "fs": FS,
        "inicio_s": inicio,
        "fim_s": fim,
        "banda": [float(v) for v in bloco["banda_hz"]],
        "harmonicos": int(preset["n_harmonicos"]),
        "a4": float(bloco["a4_estimado_hz"]),
        "metricas": metricas,
        "validacao": validacao,
        "midi": [min(midis) - 2, max(midis) + 2],
        "notas": notas,
        "f0": f0,
        "espectro": {
            "bins": int(matriz.shape[0]),
            "frames": int(matriz.shape[1]),
            "f_lo": 0.0,
            "f_hi": float(cfg["f_hi"]),
            "b64": base64.b64encode(matriz.tobytes()).decode("ascii"),
        },
        "audio_b64": wav_base64(seg),
        "legenda_espectro": legendas["espectro"],
        "legenda_geral": legendas["geral"],
    }


def main() -> None:
    resultados = json.loads(RESULTADOS.read_text(encoding="utf-8"))
    casos = []
    for cfg in FAIXAS:
        caso = montar_faixa(cfg, resultados)
        casos.append(caso)
        e = caso["espectro"]
        print(f'{caso["nome"]}: {len(caso["notas"])} notas | '
              f'espectro {e["bins"]}×{e["frames"]} | '
              f'áudio {len(caso["audio_b64"]) / 1024:.0f} kB b64')

    dados = {
        "gerado_em": "2026-11-30",
        "equipe": "Equipe 4 — PDS (EECP0018) — UFMA",
        "casos": casos,
    }
    payload = json.dumps(dados, ensure_ascii=False,
                         separators=(",", ":")).replace("</", "<\\/")

    html = TEMPLATE.read_text(encoding="utf-8")
    if html.count("__DADOS__") != 1:
        raise SystemExit("template sem exatamente um marcador __DADOS__")
    html = html.replace("__DADOS__", payload)
    SAIDA.write_text(html, encoding="utf-8")
    print(f"gravado {SAIDA.name}: {SAIDA.stat().st_size / 1048576:.2f} MB")


if __name__ == "__main__":
    main()
