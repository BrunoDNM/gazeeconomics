# Resultados efetivamente calculados

Execução de software em 04/11/2026. Não foram coletados dados humanos, usados vídeos faciais ou medida a precisão física da webcam.

## Testes

Baseline: 40 testes aprovados no ambiente virtual existente. A execução final está em `reports/test_results.txt`. O Python do sistema não tinha pytest; não houve alteração nesse Python.

## Benchmark exclusivamente sintético

Python 3.12.14; tela de 1440 × 900 pixels lógicos; gerador `build_demo_calibration(seed=2026)`, 198 amostras em nove alvos de treino e 56 em quatro alvos distintos de teste. Não há câmera, iluminação ou participante. Características artificiais contêm relação quase linear com os alvos. O benchmark verifica software, não estima desempenho humano.

| Modelo | CV no treino, média por alvo (px) | Teste: média (px) | Mediana (px) | P90 (px) | Acerto AOI esquerda | Acerto AOI direita |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ridge | 31.97 | 36.72 | 38.74 | 61.66 | 96.4% | 96.4% |
| polynomial_ridge | 59.09 | 48.51 | 45.64 | 77.91 | 100.0% | 92.9% |
| random_forest | 366.34 | 153.93 | 145.49 | 232.84 | 39.3% | 25.0% |

Selecionado somente pela CV do treino: **ridge**. Parâmetros fixos, sem tuning no teste. AOIs deste benchmark: esquerda [.05,.20,.45,.80], direita [.55,.20,.95,.80]. São 28 frames correlacionados por lado; porcentagens não são estimativas populacionais e não têm IC por observação independente. Nenhum alvo central no holdout: desempenho central não estimado. Resultados completos, erros individuais, regiões e faixas de pose estão em `reports/synthetic_benchmark.json`.

## Suavização: replay sintético

| Método | Erro médio espacial (px) | Dispersão RMS dentro do alvo (px) | Atraso de degrau a 90% (ms) |
| --- | ---: | ---: | ---: |
| raw | 36.72 | 36.85 | 0.0 |
| exponential_tau_100ms | 24.68 | 18.72 | 200.0 |
| kalman | 28.46 | 26.17 | 166.7 |
| one_euro | 24.93 | 15.61 | 133.3 |

Replay reinicia filtro a cada alvo e usa timestamps sintéticos a 30 Hz. Degrau sem ruído .2→.8 em ambos os eixos. O atraso é apenas algorítmico, com resolução de um frame, sem câmera ou display físicos. A redução do erro nesse cenário estacionário artificial não comprova melhora da acurácia espacial em pessoas ou durante sacadas. Dispersão e erro espacial são grandezas separadas.

## Estatística e verificações de integração

Testes executam logísticas econômicas e com olhar sobre uma tabela artificial de 8 participantes × 24 tentativas, com folds por participante e IC por bootstrap; outro teste artificial exercita interceptos individuais em 30 participantes × 20 tentativas. Esses testes verificam execução, isolamento de participantes e formato dos relatórios. Não são resultados de economia comportamental e seus coeficientes não são apresentados como achados.

Integração verifica fluxo de escolhas/timeout/repetição na UI, associação da calibração e configuração por tentativa, migração v1→v2, persistência/reabertura, exclusão em cascata, CSV/proveniência e separação real/sintético. Análise sem coorte real retorna insuficiência de dados.

## Não medido

Erro de gaze real, classificação de AOIs em humanos, latência física, sensibilidade real a movimento da cabeça, validade de fixações, drift, efeitos econômicos e causalidade. Não houve inferência nativa com o arquivo oficial e webcam; o teste de MediaPipe usa opções e imagens da instalação com a inferência simulada. Parquet não foi exercitado porque pyarrow não está instalado. Aprovação ética não foi obtida por este trabalho.

Reprodução: comandos em `METHODOLOGY.md`; ambiente em `reports/environment.txt`. Reexecutar o benchmark pode alterar tempos computacionais, que dependem do ambiente.
