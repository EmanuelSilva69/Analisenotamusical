"""Gera `demo_notas_melodia.html`: áudio, espectrograma e notas em um arquivo.

Os dados vêm de `resultados_p3.json` (notas, métricas, validação) e dos WAVs de
`audios_teste/`. A demo cobre a faixa inteira (35 s e 40 s); o trecho avaliado
com gabarito aparece destacado. O HTML final é autocontido: áudio em base64,
espectrograma como matriz de bytes e nenhuma dependência externa, então abre
direto do disco.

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

#: Faixas da demo: bloco completo do JSON, trecho destacado e resolução da imagem.
FAIXAS = [
    {
        "nome": "fur_elise_piano",
        "bloco": "fur_elise_piano_completa",
        "trecho": "fur_elise_piano",
        "rotulo": "Für Elise — 35 s",
        "f_hi": 2600.0,
        "bins": 220,
        "hop_imagem": 640,
    },
    {
        "nome": "pink_panther_sax",
        "bloco": "pink_panther_sax_completa",
        "trecho": None,
        "rotulo": "Pink Panther — 40 s",
        "f_hi": 1600.0,
        "bins": 200,
        "hop_imagem": 640,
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


def carregar(nome: str) -> np.ndarray:
    dados, fs = ler_wav(RAIZ / "audios_teste" / f"{nome}.wav")
    if fs != FS:
        raise SystemExit(f"{nome}: fs {fs} != {FS}")
    dados = dados - dados.mean()
    pico = float(np.max(np.abs(dados))) or 1.0
    return dados / pico * 0.9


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


def montar_faixa(cfg: dict, resultados: dict, completas: dict) -> dict:
    nome = cfg["nome"]
    bloco = resultados[cfg["bloco"]]
    preset = bloco["preset"]
    seg = carregar(nome)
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

    linha = next(r for r in completas if r["musica"] == nome)
    metricas = {
        "n_notas": int(linha["n_notas"]),
        "cobertura_pct": float(linha["cobertura_pct"]),
        "desvio_440": float(linha["desvio_440_cents"]),
        "desvio_calib": float(linha["desvio_calibrado_cents"]),
        "estabilidade": float(linha["estabilidade_pct"]),
        "energia_db": float(linha["energia_removida_db"]),
    }

    destaque = None
    if cfg["trecho"]:
        trecho = resultados[cfg["trecho"]]
        val = trecho["validacao"]
        destaque = {
            "inicio": float(trecho["trecho_s"][0]),
            "fim": float(trecho["trecho_s"][1]),
            "rotulo": f'{trecho["trecho_s"][0]:.0f}–{trecho["trecho_s"][1]:.0f} s',
            "lcs_pct": float(val["percentual"]),
            "recuperadas": int(val["recuperadas"]),
            "total": int(val["total_esperado"]),
        }

    df_imagem = cfg["f_hi"] / cfg["bins"]
    dur_janela = 1000.0 * preset["n_win"] / FS
    legenda_espectro = (
        f'Espectrograma dos {duracao:.1f} s completos: STFT Hann com janela de '
        f'<code>{preset["n_win"]}</code> amostras ({dur_janela:.0f} ms) e '
        f'zero-padding para <code>{preset["n_fft"]}</code> '
        f'(Δf = {FS / preset["n_fft"]:.2f} Hz); imagem com hop de '
        f'{1000.0 * cfg["hop_imagem"] / FS:.0f} ms e {cfg["bins"]} faixas de '
        f'{df_imagem:.1f} Hz. Os traços pontilhados marcam a banda analisada e a '
        f'linha vertical é o instante do áudio. As curvas claras são o pente '
        f'harmônico h·f0 da máscara (h = 1 até {preset["n_harmonicos"]}); o trecho '
        f'mais claro ao fundo é a janela avaliada com gabarito.'
    )

    legenda_geral = (
        f'Fonte do áudio: {bloco.get("referencia_formatada", "—")} '
        f'As notas, a curva <code>f0</code> e as métricas vêm do detector '
        f'(seção 7.5 do notebook), rodado no arquivo inteiro sem trocar preset; '
        f'a síntese usa seno + 2º harmônico com envelope de 15 ms.'
    )

    return {
        "nome": nome,
        "rotulo": cfg["rotulo"],
        "descricao": "",
        "duracao": round(duracao, 4),
        "fs": FS,
        "inicio_s": 0.0,
        "fim_s": round(duracao, 4),
        "banda": [float(v) for v in bloco["banda_hz"]],
        "harmonicos": int(preset["n_harmonicos"]),
        "a4": float(bloco["a4_estimado_hz"]),
        "metricas": metricas,
        "destaque": destaque,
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
        "legenda_espectro": legenda_espectro,
        "legenda_geral": legenda_geral,
    }


def main() -> None:
    resultados = json.loads(RESULTADOS.read_text(encoding="utf-8"))
    completas = resultados["faixas_completas"]
    casos = []
    for cfg in FAIXAS:
        caso = montar_faixa(cfg, resultados, completas)
        casos.append(caso)
        e = caso["espectro"]
        print(f'{caso["nome"]}: {len(caso["notas"])} notas | '
              f'{caso["duracao"]:.1f} s | espectro {e["bins"]}×{e["frames"]} | '
              f'áudio {len(caso["audio_b64"]) / 1024:.0f} kB b64')

    dados = {
        "gerado_em": "2026-12-01",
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
