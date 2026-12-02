# Protocolo prospectivo de piloto — attention-risk-1.0

Pergunta: Does visual attention predict risky economic choices beyond expected value and risk characteristics?

Este documento é uma proposta para pré-especificação, não um registro público nem uma aprovação ética. Congelar código, hash do protocolo, estímulos, exclusões e plano de análise antes de coletar a coorte. Alterações posteriores devem gerar nova versão; não reclassificar silenciosamente registros anteriores.

## Hipóteses

H1 primária: acrescentar dwell relativo e diferença de fixações melhora o log loss em participantes não vistos, além das covariáveis econômicas. Métrica: log loss econômico menos log loss econômico+olhar; valores positivos indicam melhora. IC95% agrupado por participante.

H2 secundária: dwell relativamente maior na alternativa arriscada se associa a maior probabilidade de escolhê-la, condicionando nas características econômicas. Coeficiente associacional; inferência penalizada descritiva.

H3 de robustez: relatar H1 em todos os limiares de qualidade pré-especificados, inclusive se o sinal mudar ou não houver dados suficientes. Não selecionar pelo melhor desempenho.

## Participantes e procedimento

Antes do recrutamento, definir população adulta, critérios de elegibilidade, número de participantes, número de blocos, regra de parada, remuneração (se houver), condições de acessibilidade e plano de simulação de poder/precisão. O código não oferece tamanho amostral cientificamente justificado. Dados próprios iniciais testam funcionamento; voluntários exigem consentimento e enquadramento institucional apropriado.

Consentimento antes da câmera; pseudônimo estável entre sessões; manter chave de identificação separada, se existir. Informar ausência de vídeo persistido, natureza hipotética das loterias, riscos de privacidade/fadiga, voluntariedade, retirada e destino/retensão dos dados. O checkbox atual registra ciência para piloto local e não substitui TCLE aprovado.

Padronizar monitor, resolução/escala, iluminação, distância, posição e correção visual. Registrar essas condições em caderno de laboratório; o sistema ainda não coleta automaticamente todo esse contexto. Não mudar de tela ou escala durante a sessão. Calibração de nove alvos, quatro holdouts, seguida preferencialmente por validação adicional de 12 alvos com modelo fixo. Não repetir validações até obter um resultado favorável. Definir previamente limite de recalibrações e preservar todas as execuções. Revalidar após mudanças e entre blocos para avaliar drift.

Cada bloco padrão contém 12 escolhas: probabilidades .25/.50/.75 × prêmio 80/160 × razão EV segura/arriscada .8/1.2. Exatamente seis favorecem EV arriscado e seis EV seguro. Todos veem todas as células; ordem embaralhada por semente salva. Seis alternativas seguras aparecem à esquerda e seis à direita; posição é independente da ordem. Não há garantia de contrabalanceamento exato de cada célula entre participantes: pré-planejar pares de sementes/atribuições para estudos que o exijam.

Fixação central de 750 ms, escolha por setas ou clique, limite 20 s; intervalo de registro até a resposta. Sem marcador de gaze nas escolhas e sem feedback monetário. Não há sanção por não responder. O realce de hover e o tipo de resposta devem ser padronizados em pesquisa; preferir teclado para reduzir confusão entre mouse e atenção.

EV = p×valor; variância = p×(1−p)×valor², resultado alternativo zero. Guardar loteria, posição, ordem, RT, timestamps, AOIs efetivamente exibidas e qualidade. Padrões completos de dwell e fixações são derivados das estimativas sem suavização. Sem imputar ausência de tracking como ausência de atenção.

## Exclusões prévias, independentes da escolha

As exclusões de qualidade não consultam escolha observada nem se o olhar “concorda” com a escolha. Conservar todas as tentativas e razões de sinalização.

- Duração entre 0,30 e 20 s.
- Cobertura temporal integrada de amostras brutas utilizáveis ≥70%; sensibilidade em 50% e 85%.
- Maior intervalo sem cobertura ≤500 ms, incluindo início/fim.
- Validação independente: mediana ≤7,5% da diagonal; pelo menos dois alvos por AOI; acerto por AOI ≥80%, recalculado com os retângulos apresentados.
- P95 da latência de entrega pós-captura ≤250 ms. Sem medição disponível: inválida para a análise principal.
- Proveniência completa: calibração identificada e hash do protocolo corrente. Registros antigos sem esses campos são sinalizados.
- Ao menos algum dwell observado em alternativas para definir o preditor; sem atribuir preferências a tracking faltante.

Os limiares são heurísticas de piloto, ainda sem validação externa. O acerto agregado de frames não fornece certeza estatística devido à autocorrelação. Timeouts ficam registrados e fora dos modelos binários de escolha; não imputar escolha. Participantes com poucas tentativas válidas devem ser reportados, sem substituir silenciosamente por novos participantes conforme seus resultados. Definir antes do estudo um mínimo por participante e tratar falha técnica como dado ausente, não como comportamento.

## Análise e extensão causal

Folds por participante; comparar os dois modelos no mesmo conjunto elegível; reportar exclusões e desequilíbrios por condição/participante. Tratar desempenho incremental e sinais de coeficientes como evidência preditiva/associacional. Efeitos individuais somente no limiar amostral documentado em METHODOLOGY.md. Relações entre gaze, RT e escolha podem ter causalidade reversa e confundimento.

Extensão causal proposta, ainda não implementada: randomizar um cue breve, visualmente equivalente, direcionado à alternativa esquerda ou direita; incluir controle neutro. Contrabalancear lado, ordem, EV e risco; fixar duração, luminância, layout e tempo total de apresentação entre braços. Pré-especificar efeito primário por intenção de tratar sobre escolha arriscada e efeito do cue sobre atenção como verificação de manipulação. Excluir somente por critérios prévios; não condicionar análise principal à atenção observada após randomização. Cues podem ter efeitos diretos sobre saliência/valor percebido: efeito da manipulação não prova mediação exclusiva pela atenção. Requer protocolo próprio e avaliação ética antes de coleta.
