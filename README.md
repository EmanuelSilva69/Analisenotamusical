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

[`demo_notas_melodia.html`](demo_notas_melodia.html) — arquivo único de 4,2 MB, sem dependências: abre com duplo clique e toca um recorte de 15 s de cada faixa (`5–20 s` da Für Elise, `22–37 s` do Pink Panther, `6–21 s` da Dizi e `20–35 s` do Mo Li Hua), com o áudio embutido em base64. O eixo mostra sempre `0–15 s`; o recorte original aparece no subtítulo. O cursor acompanha o áudio, o piano roll acende as 69, 35, 22 ou 40 notas, o pente harmônico `h·f0` mostra a máscara e a barra de leitura exibe nota, frequência e desvio em cents. O áudio processado (foco IFFT) usa PCM 8 bits para manter o arquivo abaixo de 4,5 MB; o original permanece em 16 bits.

O seletor de áudio tem três fontes: **áudio original**, **nota em foco (IFFT)** — a ISTFT da máscara harmônica com o fundo a −18 dB — e **síntese das notas** (seno + 2º harmônico, envelope de 15 ms, gerada no Web Audio). Trocar de fonte durante a reprodução preserva a posição do cursor e o botão **Início** leva à primeira nota. Só a Für Elise tem janela supervisionada: o gabarito (`5–15 s` da gravação, `0–10 s` na demo) fica destacado com `LCS 92,6 % · 25/27`. No Pink Panther o destaque é o solo `24–34 s`; na Dizi, a primeira frase `6–16 s`; no Mo Li Hua não há gabarito, só o recorte corrigido `20–35 s`.

Para regerar depois de mexer no catálogo ou nos WAVs:

```bash
.venv/Scripts/python.exe gerar_demo_html.py
```

O gerador lê as células de definição do notebook, reexecuta `dn_processar` sobre cada recorte de 15 s, calcula a ISTFT da máscara (para o modo "nota em foco"), monta o espectrograma de imagem e injeta tudo no template `demo_notas_template.html`. O notebook não é alterado.

Resultados dos recortes da demo: Für Elise `5–20 s` com 69 notas, cobertura 98,8 %, A4 441,25 Hz, desvio 3,4 cents, LCS 25/27; Pink Panther `22–37 s` com 35 notas, cobertura 75,3 %, A4 436,18 Hz, desvio 10,1 cents, estabilidade 91,9 %; Dizi `6–21 s` com 22 notas, cobertura 84,0 %, A4 437,54 Hz, desvio 9,5 cents, estabilidade 94,9 %; Mo Li Hua `20–35 s` com 40 notas, cobertura 98,4 %, A4 447,54 Hz, desvio 3,6 cents, estabilidade 87,6 % e 2,6 % de saltos de oitava.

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
| Mo Li Hua (20–35 s, 380–920 Hz + DP) | 40 | 98,4 % | 30,4 → 3,6 cents | 87,6 % | 5,2 dB |

A tabela usa as janelas do notebook. A demo HTML usa `6–21 s` da Dizi (22 notas, estabilidade 94,9 %) porque o trecho validado de `6–16 s` termina em pausa e rende só 8 notas; para o Mo Li Hua a janela é a mesma do notebook (`20–35 s`).

No caso supervisionado de Für Elise, o detector básico de pico/HPS na banda larga acerta 51,9 % do gabarito (LCS) contra 92,6 % do pipeline com preset de piano.

## Créditos dos áudios

Os trechos são de vídeos públicos do YouTube, convertidos para WAV mono 16 kHz apenas para uso acadêmico; as referências completas estão no notebook (seção 7.4) e em `resultados_p3.json`.
