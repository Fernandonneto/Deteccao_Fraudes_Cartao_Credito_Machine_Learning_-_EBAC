# Banco_previsao_fraude_-_EBAC

INTRODUÇÃO...

Projeto final da EBAC, para desenvolver todos o processos de um cientista de dados. Base escolhida de um banco para a dectação de fraude... Os maiores desafios da base são: o grande desbalanceamento dela, onde o numero de fraudes é de 0,173%...

OBJETIVOS...

Desenvolver um modelo que minimize falsos positivos e negativos, garantindo a eficácia na detecção de fraudes. 

**Melhores experimentos dos modelos da base de dados original tratada**
- DO MODELO DE REGRESSÃO LOGISTICA O EXPERIMENTO QUE MAIS SE DESTACOU FOI O "III. Experimento C — Penalização de peso das classes"
- DO MODELO DE RANDOM FOREST O EXPERIMENTO QUE MAIS SE DESTACOU FOI O "II. Experimento B — SMOTE (Ele conseguiu recuperar o maior número de fraudes (71 de 95) mantendo uma precisão alta (0,90), com apenas 8 bloqueios indevidos em mais de 56 mil transações.), o segundo melhor é "Experimento C — Penalização de peso das classes" (Se o banco tiver tolerância zero para incomodar clientes legítimos, este é o melhor modelo.)
- DO MODELO DE XGBOOST O EXPERIMENTO QUE MAIS SE DESTACOU FOI O "Experimento C (Penalização de peso das classes com scale_pos_weight=10) foi indiscutivelmente o melhor modelo da série do XGBoost. Ele venceu em todas as métricas principais de equilíbrio e capacidade de generalização, atendendo diretamente ao objetivo do stakeholder de minimizar simultaneamente falsos positivos e falsos negativos."

**Melhores experimentos dos modelos da base com engenharia de atributos**
- DO MODELO DE REGRESSÃO LOGISTICA O EXPERIMENTO QUE MAIS SE DESTACOU FOI O "III. Experimento C — Penalização de peso das classes"
-  DO MODELO DE RANDOM FOREST O EXPERIMENTO QUE MAIS SE DESTACOU FOI O "II. Experimento B — SMOTE"
- DO MODELO DE XGBOOST O EXPERIMENTO QUE MAIS SE DESTACOU FOI O "Experimento C (Penalização de peso das classes com scale_pos_weight=10), ele alcançou o melhor equilíbrio entre a captura de fraudes reais e a proteção contra bloqueios indevidos de clientes legítimos, superando todas as outras abordagens em PR-AUC e empatando na liderança do F1-Score.