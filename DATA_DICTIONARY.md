# Dicionário dos dados

Banco SQLite schema 2; FKs e exclusão em cascata. Horários UTC ISO; tempos de processo monotônicos em segundos. Coordenadas normalizadas [0,1] referem-se à tela lógica de calibração. NULL significa indisponível; zero só é zero observado.

| Tabela/campos | Definição |
| --- | --- |
| sessions.session_id / participant_id | UUID de sessão e pseudônimo informado; o mesmo participante deve manter pseudônimo em todas as sessões. |
| sessions.started_at / ended_at | Início/fim UTC. |
| sessions.is_synthetic / app_version / screen_width / screen_height | Proveniência, versão e dimensões lógicas. |
| sessions.consent_json | Versão, instante e escopo de ciência local; NULL em sessões legadas, sem consentimento inferido. |
| calibration_runs.calibration_id / session_id / active | Histórico de calibração; uma ativa para uso futuro. |
| calibration_runs.model_json | Coeficientes Ridge, interceptos, médias/escalas, nomes das características, alpha, tamanho da tela, data e métricas; formato JSON versão 1. |
| calibration_runs.train_count / validation_count / validation_kind | Quantidades de frames e modalidade de avaliação; CV não equivale a holdout independente. |
| calibration_runs.validation_* | Distâncias euclidianas em pixels lógicos, fração da diagonal e rótulo heurístico. |
| calibration_samples.split / point_index / target_x / target_y | Papel treino/validação, ID do alvo e coordenadas esperadas. |
| calibration_samples.features_json / quality / timestamp | 17 características, qualidade geométrica heurística e tempo monotônico da captura recebida. |
| calibration_samples.predicted_x / predicted_y | Predição bruta no holdout; pode ultrapassar tela. |
| validation_runs.validation_id / calibration_id / created_at | Validação adicional associada ao modelo fixo, data UTC. |
| validation_runs.samples_json / report_json | Alvos novos e características; erro medido/condições ou falha explícita. Última execução concluída prevalece, não a de melhor erro. |
| trials.trial_id / session_id / trial_index | UUID e ordem sequencial dentro da sessão, incluindo blocos repetidos. |
| trials.safe_amount / risky_amount / risky_probability | Recompensas em reais hipotéticos e chance; resultado alternativo zero. |
| trials.left_kind / right_kind / safe_on_left | Posição efetivamente mostrada, não preferência. |
| trials.chosen_kind / chosen_side / status | Escolha segura/arriscada, lado, completed/timeout; timeout tem escolha NULL. |
| trials.decision_time_s / duration_s | RT de escolha (NULL em timeout); duração observada inclui timeout. |
| trials.started_at / ended_at | UTC; não usar para substituir relógio monotônico. |
| trials.left_rect_json / right_rect_json | AOIs realmente exibidas, [x0,y0,x1,y1] normalizados. |
| trials.*_dwell_s / *_fixations | Agregados legados do fluxo suavizado para painel, em segundos/contagens; não são os preditores primários brutos. |
| trials.sample_count / valid_gaze_samples / usable_samples / high_quality_samples / face_missing_samples | Contagens de frames; não equivalem a cobertura temporal. |
| trials.mean_quality / usable_quality_ratio / high_quality_ratio / quality_label / notes_json / dominant_region | Heurísticas e avisos de qualidade, sem interpretação probabilística. |
| trials.calibration_id | Modelo exato utilizado; NULL para registros legados. Não substituir pela calibração atualmente ativa. |
| trials.research_metadata_json | Protocolo e hash, semente, versões, estímulo, hash de modelo, tela/DPR, início/fim monotônicos, origem temporal, avaliação de validação e método de suavização. |
| gaze_points.trial_id / t_offset_s | Tentativa e segundos desde apresentação de software. |
| gaze_points.x / y / quality / region | Estimativa suavizada utilizável ou NULL, qualidade final heurística e região. |
| gaze_points.raw_x / raw_y | Estimativa anterior a clipping/suavização, incluindo extrapolações finitas; NULL se indisponível. |
| gaze_points.processing_latency_s | Final do processamento − retorno de captura, não latência interna da câmera. |
| gaze_points.delivery_latency_s | Recebimento pela UI − retorno de captura, inclui fila/processamento. |
| gaze_points.head_pose_json / invalid_reason | Yaw/pitch/roll aproximados em graus e motivo de invalidade. |

Características em ordem: left_iris_h/v, right_iris_h/v, iris_h_mean, iris_v_mean, iris_h_convergence, iris_v_convergence, left_eye_open, right_eye_open, head_yaw/pitch/roll (divididos por 45 graus), nose_offset_x/y (divididos pela distância interocular), face_offset_x/y (centro normalizado no frame). Não armazenar frames ou landmarks completos.

## Exportação de pesquisa

`trials.csv`: IDs de participante/sessão/tentativa/calibração, sintético, escolha 0=segura/1=arriscada, status, RT/duração; EV segura/arriscada e diferença arriscada−segura; variâncias em R$² hipotéticos, probabilidade, lado e ordem; dwell e contagens/durações de fixação brutas por lado; `risky_dwell_share` = dwell arriscado/(arriscado+seguro); `fixation_difference` = arriscado−seguro; `temporal_coverage`, maior lacuna, latência P95, elegibilidade e razões separadas por ponto e vírgula.

`gaze.csv`: observações derivadas, com ID da tentativa. `sessions.csv`: pseudônimos e modo. `calibrations.json`, `validation_runs.json`, `trial_provenance.json`: modelos, amostras de calibração/validação e configuração por tentativa. `manifest.json`: hash dos arquivos, protocolo e versões. Parquet opcional preserva tipos e NULL; CSV serializa campos ausentes como vazio. Exportações devem receber os mesmos controles de acesso/retenção do banco.

Relatório estatístico JSON: IDs dos folds e predições fora da amostra, coeficientes padronizados/originais, bootstrap, métricas, exclusões, sensibilidades, estado `computed` ou insuficiência explícita. Não há resultados humanos incluídos neste repositório.
