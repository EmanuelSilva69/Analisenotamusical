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
    {
        "nome": "dizi_flute_chinese",
        "rotulo": "Dizi · Flauta Chinesa · 15 s",
        "inicio": 6.0,
        "fim": 21.0,
        "f_hi": 2200.0,
        "bins": 220,
        "hop_imagem": 640,
        "destaque": {"inicio": 0.0, "fim": 10.0,
                     "rotulo": "primeira frase · 6–16 s",
                     "rotulo_curto": "primeira frase",
                     "legenda": "primeira frase da flauta, 6–16 s da gravação",
                     "janela_gabarito": False},
    },
    {
        "nome": "mo_li_hua_guzheng",
        "rotulo": "Mo Li Hua · Guzheng · 15 s",
        "inicio": 20.0,
        "fim": 35.0,
        "f_hi": 1400.0,
        "bins": 200,
        "hop_imagem": 640,
        "destaque": None,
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


def wav_base64(seg: np.ndarray, fs: int = FS, bits: int = 16) -> str:
    if bits == 8:
        pcm = np.round(np.clip(seg, -1.0, 1.0) * 127.0 + 128.0).astype(np.uint8)
        largura = 1
    else:
        pcm = np.round(np.clip(seg, -1.0, 1.0) * 32767.0).astype("<i2")
        largura = 2
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(largura)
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


def montar_faixa(cfg: dict, g: dict, bits_foco: int = 16) -> dict:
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
    midis_sequencia = [int(n["midi"]) for n in res["notas"]]
    deltas = (np.abs(np.diff(midis_sequencia))
              if len(midis_sequencia) > 1 else np.array([0.0]))
    metricas = {
        "n_notas": int(campo(resumo, "n_notas", origem=nome)),
        "cobertura_pct": float(campo(resumo, "cobertura_pct", origem=nome)),
        "desvio_440": float(campo(resumo, "desvio_medio_abs_cents_440", origem=nome)),
        "desvio_calib": float(campo(resumo, "desvio_medio_abs_cents", origem=nome)),
        "estabilidade": float(campo(resumo, "estabilidade_pct", origem=nome)),
        "energia_db": float(campo(resumo, "energia_removida_db", origem=nome)),
        "saltos7_pct": float(100.0 * np.mean(deltas >= 7)),
        "saltos12_pct": float(100.0 * np.mean(deltas >= 12)),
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
        "foco_b64": wav_base64(res["sinais"]["nota_em_foco"], bits=bits_foco),
        "legenda_espectro": legenda_espectro,
        "legenda_geral": legenda_geral,
    }


def main() -> None:
    g = carregar_detector()
    # Com quatro faixas o foco em 16 bits passaria de 5 MB; 8 bits no áudio
    # processado (original permanece em 16 bits) mantém o HTML abaixo de 4,5 MB.
    bits_foco = 8 if len(FAIXAS) >= 4 else 16
    casos = []
    for cfg in FAIXAS:
        caso = montar_faixa(cfg, g, bits_foco=bits_foco)
        e = caso["espectro"]
        m = caso["metricas"]
        resumo = (f'{caso["nome"]}: {m["n_notas"]} notas | cobertura '
                  f'{m["cobertura_pct"]:.1f} % | A4 {caso["a4"]:.2f} Hz | '
                  f'estab. {m["estabilidade"]:.1f} % | desvio '
                  f'{m["desvio_calib"]:.2f} cents | saltos >= 12 '
                  f'{m["saltos12_pct"]:.1f} % | espectro '
                  f'{e["bins"]}×{e["frames"]} | áudio '
                  f'{len(caso["audio_b64"]) / 1024:.0f} kB + foco '
                  f'{len(caso["foco_b64"]) / 1024:.0f} kB')
        if cfg["nome"] == "mo_li_hua_guzheng":
            aprovada = (m["estabilidade"] >= 85.0
                        and m["desvio_calib"] <= 10.0
                        and m["saltos12_pct"] < 10.0)
            if not aprovada:
                print(resumo)
                print("  -> fora da demo: não atingiu estabilidade >= 85 %, "
                      "desvio <= 10 cents e saltos de oitava < 10 %.")
                continue
            print(resumo)
            print("  -> incluída na demo: critérios de estabilidade, "
                  "afinação e saltos de oitava atendidos.")
        else:
            print(resumo)
        casos.append(caso)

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
