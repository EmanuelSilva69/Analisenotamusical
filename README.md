# Análise de notas musicais — PDS (EECP0018)

Projeto final do Tema 8 — *Notas de uma melodia curta*: FFT em janelas sucessivas (STFT), separação espectral por máscara na FFT com reconstrução via IFFT e detecção automática de notas, além de separação de fonte no espectrograma (HPSS + máscara tempo-frequência) para isolar o instrumento-alvo.

**Instituição:** Universidade Federal do Maranhão (UFMA) — Engenharia da Computação
**Disciplina:** Processamento Digital de Sinais (EECP0018) — Turma 24N34, semestre 2026.2
**Professor:** Renan Sousa Freire
**Equipe:** Equipe 4

| Integrante | Matrícula |
| :--- | :--- |
| Diogo Brasil da Silva | 20260001114 |
| Emanuel Lopes Silva | 20250071189 |
| Josuel Pinheiro Barros Junior | 20250071240 |
| Matheus Costa Alves | 20260001150 |
| Thales Aymar Fortes de Souza | 2021018145 |

## Notebook principal

[`P3_Equipe4_NotasMelodia.ipynb`](P3_Equipe4_NotasMelodia.ipynb) — executa de ponta a ponta no Google Colab apenas com `numpy`, `scipy`, `matplotlib`, `IPython.display`, `json` e biblioteca padrão (sem instalação extra).

Roteiro: parâmetros globais e conferência da TDF de 8 pontos → funções de PDS (STFT, máscara, ISTFT, detector pico/HPS) → detector/isolador aprimorado (`n_win`/`n_fft`, HPSS, saliência com ênfase de ataque, anti-subharmônico, rejeição de borda, calibração de `A4`, máscara harmônica dinâmica) → cenários sintéticos → dois casos reais (Für Elise supervisionado e Pink Panther multi-instrumento) → tabela comparativa de 4 faixas → **faixa inteira (35 s e 40 s)** → teste de limitação com interferente na mesma banda → compromisso tempo-frequência → exportação.

Os WAVs são carregados de `audios_teste/`; quando ausentes (por exemplo, no Colab), o notebook baixa a cópia raw deste repositório (`main/audios_teste/<nome>.wav`) e, em último caso, gera um sinal sintético avisando que as métricas não representam a gravação.

## Demo interativa

[`demo_notas_melodia.html`](demo_notas_melodia.html) — arquivo único de 3,6 MB, sem dependências: abre com duplo clique e toca a faixa completa — 35 s de Für Elise e 40 s de Pink Panther — com o áudio embutido em base64. O cursor acompanha o áudio sobre o espectrograma, o piano roll acende as 127 (ou 77) notas detectadas, o pente harmônico `h·f0` mostra a máscara que isola a melodia e a barra de leitura exibe nota, frequência e desvio em cents. A janela avaliada com gabarito (`5–15 s`) aparece destacada no gráfico. Há alternância entre **áudio original** e **síntese das notas**, seleção de faixa, navegação por clique, barra de progresso, chips de nota e teclado (espaço, setas).

Para regerar depois de mexer no catálogo ou nos WAVs:

```bash
.venv/Scripts/python.exe gerar_demo_html.py
```

O gerador lê `resultados_p3.json` (notas, métricas, validação) e os WAVs de `audios_teste/`, recalcula o espectrograma de imagem e injeta tudo no template `demo_notas_template.html`.

## Estrutura

| Caminho | Conteúdo |
| :--- | :--- |
| `P3_Equipe4_NotasMelodia.ipynb` | notebook principal (autocontido) |
| `demo_notas_melodia.html` | demo interativa autocontida (espectrograma animado, piano roll, máscara, áudio) |
| `demo_notas_template.html` + `gerar_demo_html.py` | template e gerador da demo |
| `audios_teste/` | WAVs de 16 kHz usados no notebook, catálogo de metadados e stems do experimento de separação |
| `figuras_p3/` | figuras exportadas a 300 dpi |
| `resultados_p3.json` | exportação consolidada (metadados, métricas, notas, curvas `f0`, espectrogramas decimados) |
| `detecção de nota/detectar_e_focar_nota.py` | módulo autônomo de detecção/isolamento, origem do código da seção 4.6, com saídas por faixa |
| `separar_stems_experimento.py` | experimento auxiliar PDS clássico × NMF × Demucs |
| `stems_separados/` | saídas desse experimento (comparativos, stems e resumos) |
| `preparar_audios_teste.py` | script que converte os trechos públicos para WAV mono 16 kHz |
| `relatório_emanuel.pdf` | relatório em PDF |

## Ambiente

O notebook não precisa de ambiente local. Para reproduzir os scripts auxiliares:

```bash
python -m venv .venv
.venv/Scripts/pip install numpy scipy matplotlib soundfile demucs
```

(`.venv/` fica fora do controle de versão.)

## Resultados principais

| Faixa | Notas | Cobertura | Desvio 440 → calibrado | Estabilidade | Energia removida |
| :--- | --: | --: | :-- | --: | --: |
| Für Elise (5–15 s) | 47 | 98,2 % (LCS 25/27 = 92,6 %) | 6,4 → 3,6 cents | 86,3 % | 6,0 dB |
| Pink Panther (24–34 s) | 24 | 80,0 % | 15,2 → 11,6 cents | 92,2 % | 4,0 dB |
| Für Elise (35 s completos) | 127 | 84,3 % (LCS da janela 5–15 s: 25/27) | 6,4 → 3,4 cents | 85,5 % | 5,9 dB |
| Pink Panther (40 s completos) | 77 | 52,6 % | 12,5 → 9,0 cents | 91,8 % | 4,9 dB |
| Dizi (6–16 s) | 8 | 78,1 % | 12,1 → 8,7 cents | 97,6 % | 0,3 dB |
| Mo Li Hua (20–30 s) | 38 | 97,0 % | 29,6 → 5,4 cents | 78,6 % | 5,2 dB |

No caso supervisionado de Für Elise, o detector básico de pico/HPS na banda larga acerta 51,9 % do gabarito (LCS) contra 92,6 % do pipeline com preset de piano.

## Créditos dos áudios

Os trechos são de vídeos públicos do YouTube, convertidos para WAV mono 16 kHz apenas para uso acadêmico; as referências completas estão no notebook (seção 7.4) e em `resultados_p3.json`.
