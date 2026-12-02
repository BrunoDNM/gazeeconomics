# Metodologia — GazeEconomics 0.2

Estado: instrumento de piloto em desenvolvimento, sem validação física ou autorização institucional de pesquisa. Recompensas hipotéticas. Núcleo Python/PySide6/OpenCV/MediaPipe/scikit-learn, armazenamento local SQLite.

## Auditoria e correções

A suíte inicial passou 40 testes no `.venv`; o Python do sistema não tinha pytest. Não havia histórico Git neste diretório. Foram mantidos os módulos e fluxos existentes.

| Tema | Constatação e intervenção |
| --- | --- |
| MediaPipe | API Tasks `FaceLandmarker`, VIDEO e RGB já correta. Teste novo usa a API instalada para construir opções/imagens, simulando somente a inferência; verifica RGB e timestamps estritamente crescentes. |
| Geometria | Íris projetadas em eixos oculares em pixels, normalizadas pela largura/altura; 17 características oculares e faciais, incluindo pose aproximada. Testes de translação, escala e rotação. Pose ausente agora reduz qualidade abaixo do limiar de coleta/predição. |
| Cabeça | Pose e deslocamento facial entram na regressão; extrapolação superior a seis desvios de treino nas características de cabeça suspende a predição. Intrínsecos e face 3D genéricos; isso não resolve deslocamentos arbitrários ou mudanças de distância. |
| Calibração | Escalas ajustadas somente em treino. Rejeita alvos coincidentes (tolerância 1e-6) e vetores duplicados em treino/validação, mesmo com IDs diferentes. Grupos da validação cruzada são coordenadas de alvo. Quatro frames de um único alvo não contam como quatro alvos. |
| Erro espacial | Avaliação usa predição sem clipping. Predições fora da tela são preservadas como estimativas brutas, têm confiança zero e não entram como coordenadas utilizáveis. Clipping fica restrito à apresentação limitada à tela. |
| Sincronização | Relógio monotônico comum. Timestamp após retorno da captura; processamento e entrega à UI registrados. Início após repaint/layout e antes de habilitar resposta. Amostras anteriores ao início, duplicadas ou posteriores ao término são descartadas. |
| Tracking | Perdas explícitas; não interpolar lacunas >150 ms. Filtros reiniciam em perda, troca do modelo, reversão temporal e lacuna >350 ms. |
| Persistência | Migração SQLite v1→v2, gravação transacional, chaves estrangeiras, modelo JSON sem pickle. Tentativas apontam para calibração e preservam protocolo/configuração/hash/semente. Registros antigos não recebem retrospectivamente a calibração atual. |
| Segurança | Banco com permissão 0600 em POSIX e secure_delete; exportação de pesquisa com diretório 0700, arquivos 0600 e proteção de fórmulas no CSV. Não há criptografia do banco nem autenticação independente do usuário do sistema. |

## Modelos e conjuntos

Modelo desktop preservado: Ridge alpha=1, ponderada por qualidade geométrica. Comparação offline: Ridge; polinômio grau 2 com Ridge alpha=10; Random Forest com 100 árvores, profundidade máxima 12 e folha mínima 5. Padronização e expansão polinomial são ajustadas dentro de cada fold. Parâmetros fixados antes do teste.

Seleção por média do erro por alvo em até cinco folds agrupados nos alvos de treino. Relatório independente usa quatro alvos distintos, nunca usados para fitting. Todos os modelos são reportados, mas a escolha é feita exclusivamente pela validação cruzada do treino. A comparação offline não muda automaticamente o modelo desktop. Não houve ajuste PyTorch: não há coorte humana independente; frames adjacentes não justificam uma rede.

Botão “Validar modelo fixo”: coleta 12 alvos novos, disjuntos dos nove de treino e dos quatro de calibração, sem reajustar coeficientes. São necessários cinco frames válidos em cada alvo. Execuções completas e incompletas são preservadas; a tentativa usa a validação mais recente da calibração, inclusive se falhou. Sem validação adicional, usa o holdout original, identificado como tal. Cancelamento não constitui uma validação concluída.

Relatório: média, mediana, P90, RMSE normalizado, distribuição completa/quantis, erros por alvo e região, matriz de confusão de AOI, dispersão RMS dentro do alvo, fração fora da tela e erro por faixas da norma da pose. Frames de um mesmo alvo são correlacionados. O campo `mae_px` é distância euclidiana média em pixels lógicos do Qt; não são graus visuais nem necessariamente pixels físicos.

## Suavização

Replay compara estimativa bruta, exponencial tau=100 ms, Kalman de velocidade constante e One Euro. Reinicia em mudanças de alvo. Reporta erro espacial e dispersão separadamente. A latência algorítmica é medida em degrau sintético .2→.8, 30 Hz, até atingir 90% da transição. Isso não mede latência end-to-end. Fixações do painel legado usam suavização; análises primárias de pesquisa são recalculadas das coordenadas brutas.

## Análise econômica e estatística

Protocolo e exclusões em `EXPERIMENT_PROTOCOL.md` e `src/protocol.py`. Comparar logística econômica versus econômica + olhar na mesma amostra elegível. Covariáveis: diferença de valor esperado, variância arriscada, probabilidade, posição e índice da tentativa; acrescentar proporção de dwell na alternativa arriscada e diferença de fixações arriscada−segura. Regularização logística L2 C=1; escalas ajustadas só no treino.

GroupKFold separa todas as sessões de cada participante. Nenhum participante pode aparecer em treino e teste. O estimando é generalização a novos participantes do mesmo conjunto de estímulos. Reportar log loss, Brier, AUC, acurácia, bins de calibração, condição/rank da matriz e avisos de convergência. Análises exigem ao menos cinco participantes e ambas as escolhas, mas esse piso computacional não é justificativa de poder estatístico.

Com ≥30 participantes e ≥20 tentativas elegíveis por pessoa, acrescentar interceptos individuais regularizados; participantes novos recebem ajuste individual zero. Não é um modelo Bayesiano hierárquico nem estima variância populacional de efeitos. As 12 escolhas padrão por pessoa não atingem esse requisito: exigir blocos adicionais pré-planejados para essa extensão.

IC95% por bootstrap de participantes: refitting para coeficientes em unidades originais, diferenças pareadas de log loss das predições fora da amostra. Intervalos de predição são condicionais aos folds fixos e não incorporam toda a dependência de treinos sobrepostos. Sem testes de significância confirmatórios automáticos. Sensibilidades repetem a análise para cobertura mínima de 50%, 70% e 85%; nunca escolher a especificação pelo melhor resultado.

Olhar durante uma decisão pode refletir preferência em formação. Predição fora da amostra não identifica causalidade e não equivale a prever uma escolha antes de todo o período de decisão.

## Reprodução

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m src.research_cli benchmark-demo --output reports/synthetic_benchmark.json
.venv/bin/python -m src.research_cli benchmark-db --db /caminho/banco.sqlite3 --calibration-id cal_ID --output reports/webcam.json
.venv/bin/python -m src.research_cli export --db /caminho/banco.sqlite3 --output /caminho/export
.venv/bin/python -m src.research_cli analyze --db /caminho/banco.sqlite3 --output reports/choices.json --bootstrap 200
```

Export/analyze selecionam apenas sessões reais por padrão. `--synthetic` seleciona somente sintéticas. Mistura é rejeitada. Parquet opcional exige `requirements-research.txt` e `export --parquet`. O ambiente efetivamente usado está em `reports/environment.txt`.

## Verificações presenciais necessárias

Carregar o modelo oficial e executar inferência real; câmera/iluminação/óculos/piscadas, mudanças de cabeça e distância; múltiplas pessoas/sessões; Retina/escala/monitores; drift antes/depois de blocos; erro espacial por AOI e bordas; fixações contra referência externa; latência física com referência comum (LED/fotodiodo/câmera de alta velocidade). Medir dropout e cobertura temporal por condição. Não aprovar pesquisa formal apenas com testes sintéticos.
