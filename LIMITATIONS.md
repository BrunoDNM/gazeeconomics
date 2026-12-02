# Limitações e trabalho pendente

Este software não foi validado como eye tracker científico. Nenhum teste executado mede olhar humano real; a aplicação permanece um instrumento de piloto. Uma webcam comum não equivale a equipamento de referência validado.

- Precisão física, AOI em pessoas reais, drift, sensibilidade a óculos/iluminação/tons de pele e acessibilidade não foram medidos. Não há demonstração de validade entre participantes, dispositivos ou sessões.
- Pose usa câmera/face genéricas. Distância à tela e intrínsecos não são calibrados; o vetor não inclui uma medição física de distância. A rejeição por extrapolação de cabeça é conservadora e heurística, sem garantir compensação de movimento.
- Timestamps são de software após captura, com fila até a UI. Não medir latência de câmera/exposição ou refresh físico. Falhas durante desligamento nativo/dispositivo ocupado exigem teste presencial.
- Pixels são lógicos Qt. Escala, DPR e alinhamento devem ser conferidos fisicamente. Não há calibração confiável para troca de monitor em sessão.
- Modelos não detectam olhar fora do monitor de forma validada. Coordenada bruta fora do intervalo é extrapolação, não evidência de olhar fora da tela.
- Dispersão e filtragem não equivalem a acurácia. Fixações I-DT em coordenadas webcam são aproximações, sem limiar em graus visuais. Inferência nativa MediaPipe com modelo oficial/webcam não foi exercitada nesta entrega.
- Holdout de quatro alvos é pequeno; os 12 adicionais melhoram cobertura, mas frames correlacionados não substituem repetições/sessões independentes. Seleção repetida por validação favorável invalida estimativas. Não há conjunto humano externo.
- A Random Forest foi comparada em dados artificiais gerados para relação quase linear; a vantagem sintética de Ridge não estabelece ranking em pessoas. Nenhuma rede neural foi treinada.
- O painel conserva métricas suavizadas para compatibilidade; exportação de pesquisa recalcula dados brutos. Registros antigos sem dados brutos/proveniência não são utilizáveis na análise primária.
- Identificação depende de pseudônimos estáveis; se uma pessoa usar IDs diferentes, o código não consegue garantir separação por pessoa. Folds generalizam a pessoas novas do mesmo conjunto de estímulos, não a novas loterias.
- Poucos participantes, classes raras, separação e colinearidade comprometem inferência. O mínimo de execução não é cálculo amostral. Bootstrap penalizado e intervalos condicionais aos folds têm limites; não há estimador causal.
- Efeitos individuais são interceptos regularizados, não um modelo hierárquico completo. Habilitam somente em amostras maiores; não executados em humanos.
- Balanceamento por célula entre participantes, política de recalibração, número de blocos, retenção, poder e monitoramento de drift devem ser definidos antes de pesquisa formal.
- Banco local não criptografado; acesso segue a conta do sistema. Exportações/backups não são apagados automaticamente com a sessão. secure_delete/VACUUM não garantem apagamento forense em SSD.
- MySQL/PHP não foram introduzidos: não há necessidade demonstrada de coleta distribuída, e expor dados em servidor exigiria autenticação, autorização, TLS, auditoria e política operacional. SQLite local preserva a operação existente. Parquet é opcional e não foi exercitado sem pyarrow instalado.
- Coleta própria/voluntária não dispensa automaticamente avaliação ética. A proposta causal de cue randomizado exige protocolo e aprovação próprios.
