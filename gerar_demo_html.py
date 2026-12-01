"""Gera a demo enxuta de 15 s: `demo_notas_melodia.html`.

Para cada faixa o recorte é reanalisado com o detector do notebook (seções 4.6),
sem alterar o notebook: o script lê as células de definição, roda `dn_processar`
sobre o recorte e embute no HTML o áudio original, a reconstrução da máscara
harmônica por IFFT (`nota_em_foco`, fundo a −18 dB) e o espectrograma.

Uso:
    .venv/Scripts/python.exe gerar_demo_html.py
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import wave
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from scipy import signal

RAIZ = Path(__file__).resolve().parent
FS = 16000

TEMPLATE = RAIZ / "demo_notas_template.html"
SAIDA = RAIZ / "demo_notas_melodia.html"
NOTEBOOK = RAIZ / "P3_Equipe4_NotasMelodia.ipynb"

#: Recorte de 15 s por faixa. `destaque` usa tempo relativo ao recorte.
FAIXAS = [
    {
        "nome": "fur_elise_piano",
        "rotulo": "Für Elise · 15 s",
        "inicio": 5.0,
        "fim": 20.0,
        "f_hi": 2600.0,
        "bins": 220,
        "hop_imagem": 640,
        "destaque": {"inicio": 0.0, "fim": 10.0,
                     "rotulo": "gabarito · 5–15 s",
                     "rotulo_curto": "gabarito",
                     "legenda": "gabarito oficial de 5–15 s da gravação",
                     "janela_gabarito": True},
    },
    {
        "nome": "pink_panther_sax",
        "rotulo": "Pink Panther · 15 s",
        "inicio": 22.0,
        "fim": 37.0,
        "f_hi": 1600.0,
        "bins": 200,
        "hop_imagem": 640,
        "destaque": {"inicio": 2.0, "fim": 12.0,
                     "rotulo": "solo · 24–34 s",
                     "rotulo_curto": "solo",
                     "legenda": "solo de saxofone, 24–34 s da gravação",
                     "janela_gabarito": False},
    },
]

PISO_DB = -70.0


def carregar_detector() -> dict:
    """Executa as células de definição do notebook em um namespace isolado."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    fontes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    def achar(marca: str) -> str:
        for fonte in fontes:
            if marca in fonte:
                return fonte
        raise SystemExit(f"célula do notebook com {marca!r} não encontrada")

    g: dict = {"__name__": "dn_demo"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(achar("Parâmetros globais do projeto"), g)      # seção 2
        exec(achar("def dn_processar"), g)                   # seção 4.6
        exec(achar("GABARITO_FUR_ELISE = ["), g)             # seção 7.1
    for chave in ("dn_processar", "dn_perfil", "dn_lcs_pares",
                  "GABARITO_FUR_ELISE", "metadados_musica",
                  "formatar_referencia", "plt"):
        if chave not in g:
            raise SystemExit(f"namespace do notebook sem {chave!r}")
    return g


def ler_wav(caminho: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(caminho)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{caminho}: esperado mono 16 bits")
        fs = w.getframerate()
        bruto = w.readframes(w.getnframes())
    return np.frombuffer(bruto, dtype="<i2").astype(np.float64) / 32768.0, fs


def carregar(nome: str) -> np.ndarray:
    """Mesmo pré-tratamento do notebook: média zero e pico em 0,95."""
    dados, fs = ler_wav(RAIZ / "audios_teste" / f"{nome}.wav")
    if fs != FS:
        raise SystemExit(f"{nome}: fs {fs} != {FS}")
    dados = dados - dados.mean()
    pico = float(np.max(np.abs(dados))) or 1.0
    return dados / pico * 0.95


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


def montar_faixa(cfg: dict, g: dict) -> dict:
    nome = cfg["nome"]
    inteiro = carregar(nome)
    ini = int(round(cfg["inicio"] * FS))
    fim = int(round(cfg["fim"] * FS))
    trecho = inteiro[ini:fim].copy()
    duracao = trecho.size / FS

    preset = g["dn_perfil"](nome)
    preset["inicio"] = cfg["inicio"]
    preset["fim"] = cfg["fim"]
    res = g["dn_processar"](trecho, FS, preset, rotulo=cfg["rotulo"])
    g["plt"].close(res["figura"])

    resumo = res["resumo"]
    metricas = {
        "n_notas": int(campo(resumo, "n_notas", origem=nome)),
        "cobertura_pct": float(campo(resumo, "cobertura_pct", origem=nome)),
        "desvio_440": float(campo(resumo, "desvio_medio_abs_cents_440", origem=nome)),
        "desvio_calib": float(campo(resumo, "desvio_medio_abs_cents", origem=nome)),
        "estabilidade": float(campo(resumo, "estabilidade_pct", origem=nome)),
        "energia_db": float(campo(resumo, "energia_removida_db", origem=nome)),
    }

    notas = [{
        "t0": float(n["t_inicio"]),
        "t1": float(n["t_fim"]),
        "midi": int(n["midi"]),
        "f": float(n["freq_mediana_hz"]),
        "cifra": n["nota_cifra"],
        "pt": n["nota_pt"],
        "eCal": float(n["erro_cents"]),
        "e440": float(n["erro_cents_440"]),
    } for n in res["notas"]]

    midis = [n["midi"] for n in notas] or [60]
    f0 = [[round(float(t), 3), round(float(v), 2)]
          for t, v in zip(res["t"], res["f0"]) if np.isfinite(v)]

    destaque = None
    if cfg["destaque"]:
        d = dict(cfg["destaque"])
        d["lcs_pct"] = None
        d["recuperadas"] = None
        d["total"] = None
        if d.pop("janela_gabarito"):
            janela = [n["nota_cifra"] for n in res["notas"]
                      if n["t_inicio"] < d["fim"]]
            gabarito = g["GABARITO_FUR_ELISE"]
            alinhadas = g["dn_lcs_pares"](janela, gabarito)
            d["lcs_pct"] = 100.0 * len(alinhadas) / len(gabarito)
            d["recuperadas"] = len(alinhadas)
            d["total"] = len(gabarito)
        destaque = d

    matriz = matriz_espectro(trecho, preset["n_win"], preset["n_fft"],
                             cfg["f_hi"], cfg["bins"], cfg["hop_imagem"])

    meta = g["metadados_musica"](nome)
    referencia = g["formatar_referencia"](meta, nome)

    dur_janela = 1000.0 * preset["n_win"] / FS
    df_imagem = cfg["f_hi"] / cfg["bins"]
    trecho_txt = f'{cfg["inicio"]:.0f}–{cfg["fim"]:.0f} s da gravação'

    legenda_espectro = (
        f'Espectrograma do recorte de {duracao:.1f} s ({trecho_txt}): STFT Hann '
        f'com janela de <code>{preset["n_win"]}</code> amostras '
        f'({dur_janela:.0f} ms) e zero-padding para <code>{preset["n_fft"]}</code> '
        f'(Δf = {FS / preset["n_fft"]:.2f} Hz); imagem com hop de '
        f'{1000.0 * cfg["hop_imagem"] / FS:.0f} ms e {cfg["bins"]} faixas de '
        f'{df_imagem:.1f} Hz. Os traços pontilhados marcam a banda analisada e a '
        f'linha vertical é o instante do áudio. As curvas claras são o pente '
        f'harmônico h·f0 da máscara (h = 1 até {preset["n_harmonicos"]}).'
    )
    if destaque:
        legenda_espectro += (
            f' A faixa mais clara ao fundo é o {destaque["legenda"]}.'
        )

    legenda_geral = (
        f'Recorte de {trecho_txt}, {duracao:.1f} s. Fonte: {referencia} '
        f'As notas, a curva <code>f0</code> e as métricas vêm do detector da '
        f'seção 4.6 do notebook, reexecutado sobre este recorte. A opção '
        f'"Nota em foco (IFFT)" é a ISTFT da máscara harmônica com o fundo a '
        f'−18 dB; a síntese usa seno + 2º harmônico com envelope de 15 ms.'
    )

    return {
        "nome": nome,
        "rotulo": cfg["rotulo"],
        "duracao": round(duracao, 4),
        "fs": FS,
        "recorte": {"inicio": cfg["inicio"], "fim": cfg["fim"],
                    "texto": trecho_txt},
        "banda": [float(preset["f_min"]), float(preset["f_max"])],
        "harmonicos": int(preset["n_harmonicos"]),
        "a4": float(res["a4"]),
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
        "audio_b64": wav_base64(trecho),
        "foco_b64": wav_base64(res["sinais"]["nota_em_foco"]),
        "legenda_espectro": legenda_espectro,
        "legenda_geral": legenda_geral,
    }


def main() -> None:
    g = carregar_detector()
    casos = []
    for cfg in FAIXAS:
        caso = montar_faixa(cfg, g)
        casos.append(caso)
        e = caso["espectro"]
        m = caso["metricas"]
        print(f'{caso["nome"]}: {m["n_notas"]} notas | cobertura '
              f'{m["cobertura_pct"]:.1f} % | A4 {caso["a4"]:.2f} Hz | '
              f'espectro {e["bins"]}×{e["frames"]} | '
              f'áudio {len(caso["audio_b64"]) / 1024:.0f} kB + '
              f'foco {len(caso["foco_b64"]) / 1024:.0f} kB')

    dados = {
        "gerado_em": "2026-12-01",
        "equipe": "Equipe 4 · PDS (EECP0018) · UFMA",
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
