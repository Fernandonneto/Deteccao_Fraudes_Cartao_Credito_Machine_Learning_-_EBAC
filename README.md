# 🧠 Detecção de Fraudes em Cartões de Crédito com Machine Learning

## 📌 Sobre o Projeto

Projeto desenvolvido como trabalho final da formação em Ciência de Dados da EBAC, com o objetivo de aplicar, de forma integrada, as competências desenvolvidas ao longo do curso na resolução de um problema real de negócio utilizando Ciência de Dados e Machine Learning.

A partir da escolha de uma das três bases disponibilizadas no desafio, foi identificada uma oportunidade de projeto relacionada à detecção de fraudes em transações com cartões de crédito. Para o desenvolvimento, foi utilizada a base pública [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data), composta por transações financeiras classificadas entre legítimas e fraudulentas.

O problema de negócio consiste em desenvolver um modelo capaz de identificar operações fraudulentas, considerando o elevado desbalanceamento entre as classes — aproximadamente 0,17% das transações são fraudulentas. O desafio envolve maximizar a detecção de fraudes sem provocar bloqueios indevidos de transações legítimas, equilibrando os impactos dos falsos positivos e falsos negativos.

O projeto contempla um fluxo completo de Ciência de Dados, desde a definição do problema de negócio e da variável-alvo (`Class`), passando pela higienização, preparação e análise exploratória dos dados, até a engenharia de atributos, treinamento, comparação e otimização de modelos de classificação binária. Também foram aplicadas estratégias de balanceamento, validação e calibração do limiar de decisão (Threshold Tuning), com atenção à prevenção de vazamento de dados (Data Leakage).

Foram avaliados três algoritmos de classificação: Regressão Logística, Random Forest e XGBoost, considerando diferentes estratégias de preparação dos dados e tratamento do desbalanceamento das classes. A avaliação priorizou métricas adequadas ao contexto, como Precision, Recall, F1-Score, Average Precision (PR-AUC), além da análise de falsos positivos e falsos negativos.

Ao final, o **XGBoost com penalização da classe minoritária (scale_pos_weight=10)**, treinado sobre a base original tratada, foi selecionado como modelo definitivo. A escolha considerou não apenas os resultados métricos, mas também sua interpretação em relação ao problema de negócio e aos impactos operacionais de cada tipo de erro.

Mais do que aplicar algoritmos, o projeto busca demonstrar a capacidade de conduzir um processo completo de Ciência de Dados, utilizando julgamento técnico para identificar oportunidades, estruturar soluções, avaliar resultados e transformar dados em informações relevantes para a tomada de decisão.

## 🗂️ Base de Dados

O projeto utiliza uma base de dados de transações realizadas com cartões de crédito, composta por 284.807 registros e 31 colunas.

As variáveis disponíveis incluem informações temporais, valores financeiros e componentes resultantes da aplicação de Análise de Componentes Principais (PCA).

**Principais variáveis**

| Variável | Descrição | 
| --- | --- | 
`Time` | Segundos decorridos desde o início do monitoramento 
`V1` a `V28` | Componentes numéricos resultantes da transformação PCA
`Amount` | Valor da transação
`Class` | Variável-alvo: 0 para transações legítimas e 1 para fraudulentas

Os componentes `V1` a `V28` possuem nomes e significados originais desconhecidos, provavelmente em razão de questões de confidencialidade dos dados.

**Distribuição da variável-alvo**

A base original apresenta um desbalanceamento extremo:

- Transações legítimas: aproximadamente 99,83%.
- Transações fraudulentas: aproximadamente 0,17%.

Após a identificação e remoção de 1.081 registros duplicados, a base passou a conter:

- 283.253 transações legítimas.
- 473 transações fraudulentas.
- 473 transações fraudulentas.

Esse cenário exige atenção especial à avaliação dos modelos, pois a acurácia isolada pode transmitir uma percepção equivocada de desempenho.

## ⚙️ Etapas do Projeto

#### 1. Tratamento e Preparação dos Dados

##### 1.1. Carregamento e diagnóstico

Inicialmente, foi realizada a importação da base de dados e a análise de sua estrutura.

Foram avaliados:

- Dimensões e tipos de dados.
- Distribuição das variáveis.
- Valores ausentes.
- Registros duplicados.
- Distribuição da variável-alvo.
- Presença e comportamento de valores extremos.

A base não apresentou valores ausentes nem inconsistências aparentes nos tipos de dados.

##### 1.2. Investigação e tratamento de duplicatas

Foram identificados 1.081 registros duplicados, considerando linhas integralmente iguais em todas as colunas.

Após a investigação, verificou-se que as duplicatas pertenciam a grupos de transações legítimas e fraudulentas, sem divergências de classificação entre registros com características idênticas.

Dessa forma, foram removidas as ocorrências excedentes, preservando a primeira ocorrência de cada grupo.

##### 1.3. Análise de outliers

Foram utilizados gráficos de distribuição e boxplots para investigar os valores extremos das variáveis.

A variável `Amount` apresentou forte assimetria à direita, com transações legítimas superiores a $25.000.

Já os componentes PCA apresentaram valores extremos em ambas as extremidades das distribuições.

Considerando que comportamentos atípicos podem representar informações relevantes para a identificação de fraudes, optou-se por preservar inicialmente esses valores, evitando exclusões que pudessem eliminar padrões importantes.

#### 2. Análise Exploratória de Dados (EDA)

A análise exploratória buscou identificar padrões financeiros, temporais e estatísticos capazes de contribuir para a diferenciação entre transações legítimas e fraudulentas.

##### 2.1. Distribuição dos valores das transações

A variável `Amount` apresentou forte concentração de operações em valores baixos, enquanto transações legítimas de valores elevados apareceram como ocorrências menos frequentes.

Na comparação entre as classes, observou-se que as fraudes não se concentram necessariamente nos maiores valores financeiros, apresentando uma distribuição mais contida e concentrada em valores baixos e intermediários.

##### 2.2. Comportamento temporal das transações

A variável `Time` representa os segundos acumulados desde o início do monitoramento, abrangendo um período de aproximadamente 48 horas.

A análise identificou um comportamento cíclico na movimentação das transações legítimas, com períodos de maior atividade e vales de menor movimentação.

Em contrapartida, a distribuição proporcional das fraudes apresentou elevações em determinados períodos de menor atividade legítima.

Esse comportamento motivou a criação de variáveis temporais cíclicas na etapa de engenharia de atributos.

##### 2.3. Relação entre valor e tempo

A análise conjunta das variáveis `Time` e `Amount` demonstrou que as fraudes não estão concentradas em uma única faixa de valor ou período específico.

As operações fraudulentas aparecem distribuídas ao longo do período monitorado, reforçando a necessidade de modelos capazes de identificar padrões combinados entre diferentes atributos.

##### 2.4. Incidência de fraudes por faixa de valor

A análise por faixas de valor identificou uma distribuição de risco com comportamento semelhante a uma curva em formato de U.

As maiores proporções relativas de fraude foram observadas em transações de valores muito baixos, especialmente até $1,00, e em determinadas faixas superiores, incluindo valores acima de $59,90 e $203,38.

Esse padrão sugere a existência de operações de teste de cartão e transações de extração de saldo, embora a interpretação desses comportamentos deva ser considerada uma hipótese baseada nos padrões observados.

##### 2.5. Correlação e componentes PCA

A matriz de correlação permitiu identificar associações entre os componentes PCA e a variável-alvo `Class`.

As variáveis com maior associação linear observada foram:

| Variável | Correlação com Class | 
| --- | --- | 
V17 | -0,31
V14 | -0,29
V12 | -0,25
V11 | 0,15

Os boxplots dessas variáveis também evidenciaram diferenças nas distribuições entre transações legítimas e fraudulentas.

Esses componentes foram priorizados na interpretação dos modelos, mas mantidos inicialmente no conjunto de dados para evitar exclusões prematuras de informações potencialmente relevantes.

##### 2.6. Principais descobertas da EDA

- Desbalanceamento extremo entre as classes.
- Forte assimetria na distribuição dos valores financeiros.
- Presença de fraudes em diferentes faixas de valor.
- Variações temporais na concentração proporcional de transações fraudulentas.
- Diferenças relevantes entre as distribuições dos componentes PCA.
- Destaque para `V17`, `V14`, `V12` e `V11` na análise exploratória.

#### 3. Engenharia de Atributos

Com base nos padrões identificados durante a análise exploratória, foi desenvolvida uma etapa de engenharia de atributos para representar melhor os comportamentos temporais e financeiros das transações.

##### 3.1. Transformação cíclica da variável `Time`

A variável original `Time` representa segundos sequenciais e não a hora real do relógio.

Para capturar o comportamento cíclico identificado na EDA, foram criadas as seguintes variáveis:

- `Time_Hour`: representação da hora relativa, entre 0 e 23.
- `Time_Sin`: transformação senoidal da hora.
- `Time_Cos`: transformação cossenoidal da hora.

A utilização das funções seno e cosseno permite representar a natureza circular do tempo, evitando que o modelo interprete os horários 23 e 0 como períodos distantes.

##### 3.2. Engenharia da variável `Amount`

Também foram criadas variáveis para representar características específicas da distribuição financeira:

- `Amount_Micro`: identificação de transações de valores muito baixos.
- `Amount_Alto`: identificação de transações de valores elevados.

O objetivo foi permitir que os modelos identificassem padrões específicos relacionados à assinatura financeira das operações fraudulentas.

##### 3.3. Componentes PCA

Os componentes `V1` a `V28` foram preservados.

As variáveis `V17`, `V14`, `V12` e `V11` receberam atenção especial durante a interpretação e análise de importância dos atributos, considerando os padrões identificados na EDA.

##### 3.4. Bases utilizadas na modelagem

Foram estruturadas duas versões dos dados:

- **Base original tratada**: dados após limpeza e remoção de duplicatas.
- **Base com engenharia de atributos**: base tratada acrescida das novas variáveis temporais e financeiras.

Essa organização permitiu comparar o impacto da engenharia de atributos no desempenho dos algoritmos.

#### 4. Preparação para Machine Learning

##### 4.1. Separação entre variáveis preditoras e alvo

A variável `Class` foi definida como alvo da classificação.

- X: conjunto de variáveis preditoras.
- y: variável-alvo `Class`.

Os dados foram divididos em conjuntos de treinamento e teste, utilizando divisão estratificada para preservar a proporção original das classes.

##### 4.2. Padronização

Foi utilizada uma estratégia de padronização considerando as características de cada variável:

- `V1` a `V28`: componentes PCA já transformados e escalonados.
- `Amount`: aplicação de RobustScaler, devido à presença de valores extremos.
- `Time`: aplicação de StandardScaler.

Essa abordagem buscou manter escalas compatíveis sem permitir que os valores extremos de `Amount` distorcessem excessivamente a transformação.

##### 4.3. Estratégias de balanceamento

Foram estruturadas quatro frentes experimentais para comparar diferentes abordagens:

| Experimento | Estratégia | 
| --- | --- | 
A | Sem balanceamento — Baseline
B | Balanceamento utilizando SMOTE
C | Penalização por peso das classes
D | Abordagem combinada: SMOTE + penalizaçã

O SMOTE foi aplicado exclusivamente aos dados de treinamento, preservando os conjuntos de validação e teste para avaliações sem reamostragem artificial.

#### 5. Treinamento dos Modelos

Foram utilizados três algoritmos de classificação supervisionada.

##### 5.1. Regressão Logística

Adotada como modelo de referência (baseline), permitindo estabelecer uma comparação inicial e avaliar a capacidade de um modelo linear na identificação de padrões de fraude.

Foram avaliados os quatro experimentos:

- A — Sem balanceamento.
- B — SMOTE.
- C — Penalização de peso das classes.
- D — SMOTE + penalização.

A penalização otimizada de class_weight={0: 1, 1: 5} apresentou o melhor equilíbrio entre as métricas da Regressão Logística.

##### 5.2. Random Forest

Modelo baseado em conjuntos de árvores de decisão, utilizado para capturar relações não lineares e interações entre as variáveis.

Foram avaliadas as quatro estratégias experimentais, tanto na base original tratada quanto na base com engenharia de atributos.

O Experimento B, utilizando SMOTE na base com engenharia de atributos, destacou-se pelo equilíbrio entre precisão e capacidade de detecção.

##### 5.3. XGBoost

Algoritmo de Gradient Boosting baseado em árvores de decisão, utilizado para identificar relações complexas e padrões não lineares.

Também foram avaliados os quatro experimentos nas duas versões da base.

O Experimento C, com scale_pos_weight=10 na base original tratada, apresentou o melhor equilíbrio operacional entre as configurações de XGBoost avaliadas.

#### 6. Avaliação Comparativa dos Modelos

Devido ao desbalanceamento extremo da base, a acurácia global não foi utilizada isoladamente como critério de seleção.

As principais métricas consideradas foram:

- **Precision**: proporção de previsões de fraude que realmente eram fraudulentas.
- **Recall**: proporção de fraudes reais identificadas pelo modelo.
- **F1-Score**: média harmônica entre Precision e Recall.
- **Average Precision (PR-AUC)**: avaliação do desempenho da curva Precision-Recall.
- **Falsos Positivos (FP)**: transações legítimas classificadas como fraudulentas.
- **Falsos Negativos (FN)**: transações fraudulentas classificadas como legítimas.

##### 6.1. Comparação dos melhores experimentos

A tabela apresenta os melhores resultados de cada algoritmo e versão da base, conforme a avaliação comparativa realizada no notebook.

| Algoritmo e Base | Experimento | Precision | Recall | F1-Score | PR-AUC | FP | FN | 
| --- | --- | --- | --- | --- | --- | --- | --- |
Regressão Logística — Original | C | 0,83 | 0,75 | 0,78 | 0,6983 | 15 | 24 |
Regressão Logística — Eng. Atributos | C | 0,83 | 0,76 | 0,79 | 0,7125 | 15 | 23 |
Random Forest — Original | B | 0,90 | 0,75 | 0,82 | 0,8175 | 8 | 24 |
Random Forest — Eng. Atributos | B | 0,92 | 0,75 | 0,83 | 0,8206 | 6 | 24 |
XGBoost — Original | C | 0,94 | 0,76 | 0,84 | 0,8059 | 5 | 23 |
XGBoost — Eng. Atributos | C | 0,92 | 0,76 | 0,83 | 0,7994 | 6 | 23 |

Os resultados demonstraram a superioridade das abordagens baseadas em árvores para este problema, especialmente Random Forest e XGBoost.

A penalização por peso das classes e o SMOTE apresentaram resultados mais equilibrados do que o treinamento sem balanceamento ou a combinação indiscriminada das duas estratégias.

##### 6.2. Seleção dos modelos finalistas

Após a comparação geral, foram selecionados dois modelos para uma etapa adicional de refinamento:

1. **XGBoost — Experimento C**: scale_pos_weight=10, na base original tratada.
2. **Random Forest — Experimento B**: SMOTE, na base com engenharia de atributos.

A escolha permitiu aprofundar a comparação entre duas abordagens que apresentaram bons resultados na detecção de fraudes.

#### 7. Otimização de Hiperparâmetros — Tuning

Para aprimorar os modelos finalistas, foi utilizado o RandomizedSearchCV, permitindo explorar diferentes combinações de hiperparâmetros sem testar todas as possibilidades de uma busca exaustiva.

A métrica utilizada como critério de otimização foi average_precision, especialmente relevante para problemas com classes altamente desbalanceadas.

##### 7.1. XGBoost — Experimento C

O modelo foi otimizado considerando parâmetros relacionados à complexidade das árvores, taxa de aprendizado, amostragem, regularização e peso da classe minoritária.

Entre os parâmetros avaliados:

- n_estimators
- max_depth
- learning_rate
- min_child_weight
- subsample
- colsample_bytree
- gamma
- reg_alpha
- reg_lambda
- scale_pos_weight

O modelo otimizado apresentou, no conjunto de teste:

- **Precision**: 0,96.
- **Recall**: 0,77.
- **F1-Score**: 0,85.
- **Average Precision**: 0,8198.
- **Falsos positivos**: 3.
- **Falsos negativos**: 22.

##### 7.2. Random Forest — Experimento B

A otimização considerou parâmetros relacionados à quantidade de árvores, profundidade, tamanho mínimo das folhas e divisão dos nós.

Entre os parâmetros avaliados:

- n_estimators
- max_depth
- min_samples_split
- min_samples_leaf
- max_features

O melhor conjunto de hiperparâmetros identificado na etapa final de tuning foi:

| Hiperparâmetro | Valor |
| --- | --- |
n_estimators | 200 | 
max_depth | 20 |
min_samples_split | 10 |
min_samples_leaf | 4
max_features | sqrt

O modelo apresentou, no conjunto de teste:

- **Precision**: 0,89.
- **Recall**: 0,79.
- **F1-Score**: 0,84.
- **Average Precision**: 0,8151.
- **Falsos positivos**: 9.
- **Falsos negativos**: 20.

#### 8. Calibração do Limiar de Decisão — Threshold Tuning

Após a otimização dos hiperparâmetros, foi realizada a calibração do limiar de decisão dos dois modelos finalistas.

O objetivo foi investigar como diferentes limiares influenciam a relação entre Precision, Recall e F1-Score, permitindo ajustar a quantidade de falsos positivos e falsos negativos.

Para evitar utilizar o conjunto de teste na escolha do limiar, foi separado um conjunto de validação a partir dos dados de treinamento.

##### 8.1. XGBoost — Experimento C

O melhor limiar identificado na validação foi:

Threshold = 0.69

Resultados obtidos na validação:

- Precision: 0,9701.
- Recall: 0,8553.
- F1-Score: 0,9091.

Na avaliação do conjunto de teste com o limiar ajustado:

- Precision: 0,9726.
- Recall: 0,7474.
- F1-Score: 0,8452.
- Average Precision: 0,8246.
- Falsos positivos: 2.
- Falsos negativos: 24.

##### 8.2. Random Forest — Experimento B

O melhor limiar identificado na validação foi:

Threshold = 0.68

Resultados obtidos na validação:

- Precision: 0,9412.
- Recall: 0,8421.
- F1-Score: 0,8889.

Na avaliação do conjunto de teste com o limiar ajustado:

- Precision: 0,9429.
- Recall: 0,6947.
- F1-Score: 0,8000.
- Average Precision: 0,8082.
- Falsos positivos: 4.
- Falsos negativos: 29.

##### 8.3. Comparação dos limiares

A comparação entre o limiar padrão de 0,50 e os limiares ajustados demonstrou que aumentar o limiar pode elevar a precisão e reduzir os falsos positivos, mas também pode diminuir a capacidade de identificar fraudes.

| Modelo | Threshold | Precision | Recall | F1-Score | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
XGBoost | 0,50 | 0,9481 | 0,7684 | 0,8488 | 4 | 22 |
XGBoost | 0,69 | 0,9726 | 0,7474 | 0,8452 | 2 | 24 |
Random Forest | 0,50 | 0,8588 | 0,7684 | 0,8111 | 12 | 22 |
Random Forest | 0,68 | 0,9429 | 0,6947 | 0,8000 | 4 | 29 |

Considerando o objetivo do projeto de manter um equilíbrio entre a detecção de fraudes e a prevenção de bloqueios indevidos, foi mantido o limiar padrão de 0,50 como configuração principal do modelo definitivo.

#### 9. Modelo Final — XGBoost

Após as etapas de experimentação, comparação, otimização e calibração, o modelo selecionado como solução final foi:

**XGBoost — Experimento C (scale_pos_weight=10) na base original tratada.**

A escolha foi fundamentada no equilíbrio entre precisão, recall, F1-Score e quantidade de falsos positivos e falsos negativos.

**Resultados finais**

| Métrica | Resultado |
| --- | --- |
Threshold | 0,50 |
Precision | 94,81% |
Recall | 76,84% |
F1-Score | 0,8488 |
Average Precision | 0,8246 |
Falsos positivos | 4 |
Falsos negativos | 22 |
Fraudes identificadas | 73 de 95 |

O modelo conseguiu identificar 73 das 95 transações fraudulentas presentes no conjunto de teste, gerando apenas quatro falsos positivos entre as transações legítimas.

**Matriz de confusão**

|  | Previsto legítimo | Previsto fraude |
| --- | --- | --- |
Real legítimo | 56.647 | 4 |
Real fraude |  22 | 73 |

**Importância das variáveis**

A análise de importância das variáveis destacou a componente `V14`, responsável por aproximadamente 50,88% da importância estimada pelo modelo, seguida por `V10`, `V17` e `V12`.

Esses resultados reforçam a relevância dos componentes PCA na identificação de padrões associados às transações fraudulentas

**📊 Visualizações do modelo final**

![Print da tela](Pictures/Resultados%20modelo%20definitivo.png)

![Print da tela](Pictures/Curva%20Precision-Recall%20modelo%20definitivo.png)

| | Variavel | Importancia |
| --- | --- | --- |
14 | V14 | 0.508801
10 | V10 | 0.065978
17	| V17 | 0.047793
12	| V12	| 0.043284
4	| V4	| 0.033715
7	| V7	| 0.021384
8	| V8	| 0.015604
19	| V19	| 0.015484
11	| V11	| 0.015064
18	| V18	| 0.014852
1	| V1	| 0.013852
13	| V13	| 0.013781
16	| V16	| 0.013383
3	| V3	| 0.012947
23	| V23	| 0.012900
20	| V20	| 0.012810
29	| Amount	| 0.011937
21	| V21	| 0.011136
5	| V5	| 0.011026
22	| V22	| 0.010890
15	| V15	| 0.010697
2	| V2	| 0.010582
28	| V28	| 0.010470
26	| V26	| 0.010371
6	| V6	| 0.009765
9	| V9	| 0.009591
27	| V27	| 0.009166
0	| Time | 0.007890
24	| V24	| 0.007742
25	| V25	| 0.007106

#### 10. Salvamento e Documentação do Modelo

Após a seleção do modelo definitivo, foram preparados arquivos para preservar o classificador e seus principais parâmetros.

Arquivos gerados:

- modelo_final_xgboost_fraude.ubj: modelo XGBoost salvo em seu formato nativo.
- metadados_modelo_xgboost.json: informações sobre o algoritmo, experimento, hiperparâmetros, variáveis e métricas.
- resultados_teste_xgboost.csv: resultados das previsões no conjunto de teste, incluindo classe real, probabilidade estimada de fraude e classe prevista.

Essa etapa permite manter o modelo documentado e facilita sua utilização em futuras etapas de validação e desenvolvimento.

## 🔎 Principais Insights

- **Desbalanceamento extremo**: a proporção de fraudes de aproximadamente 0,17% exige métricas específicas e estratégias de modelagem adequadas.
- **Importância dos componentes PCA**: V14, V17, V12 e V11 apresentaram diferenças relevantes entre as classes durante a EDA.
- **Engenharia de atributos**: as transformações temporais e financeiras permitiram representar padrões adicionais, embora a base original tenha apresentado o melhor resultado final com XGBoost.
- **Estratégias de balanceamento**: SMOTE e penalização de pesos apresentaram resultados distintos, demonstrando que o balanceamento artificial nem sempre melhora todas as métricas.
- **Modelos baseados em árvores**: Random Forest e XGBoost apresentaram desempenho superior à Regressão Logística nas abordagens comparadas.
- **Threshold Tuning**: o ajuste do limiar demonstrou que aumentar a precisão pode implicar perda de recall, exigindo uma decisão alinhada ao custo operacional dos erros.
- **Seleção do modelo**: o XGBoost com scale_pos_weight=10 e limiar de 0,50 apresentou o equilíbrio escolhido para a solução final.

## 🛠️ Tecnologias e Bibliotecas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Logistic Regression
- Random Forest
- SMOTE
- StandardScaler
- RobustScaler
- GridSearchCV
- RandomizedSearchCV
- StratifiedKFold
- Precision-Recall Curve
- Jupyter Notebook
- Git e GitHub

## 🧠 Competências Desenvolvidas

- Data Cleaning
- Data Wrangling
- Exploratory Data Analysis (EDA)
- Análise de distribuições e outliers
- Análise de correlação
- Feature Engineering
- Transformação cíclica de variáveis temporais
- Pré-processamento de dados
- Padronização e escalonamento
- Tratamento de classes desbalanceadas
- SMOTE
- Class Weight Optimization
- Supervised Machine Learning
- Classificação binária
- Regressão Logística
- Random Forest
- XGBoost
- Hyperparameter Tuning
- GridSearchCV
- RandomizedSearchCV
- Cross-Validation
- Precision, Recall e F1-Score
- Average Precision (PR-AUC)
- Confusion Matrix
- Threshold Tuning
- Feature Importance
- Avaliação e comparação de modelos
- Salvamento e documentação de modelos

## ⚠️ Limitações e Próximos Passos

Apesar dos resultados obtidos, o modelo ainda deve ser considerado uma solução experimental.

Antes de uma eventual utilização em ambiente operacional, são necessárias etapas adicionais, como:

- Validação com dados transacionais atuais e representativos.
- Avaliação do desempenho em diferentes períodos.
- Monitoramento de mudanças no comportamento das fraudes.
- Acompanhamento de Precision, Recall, PR-AUC e taxas de falsos positivos.
- Reavaliação periódica do limiar de decisão.
- Implementação de mecanismos de monitoramento e atualização do modelo.

## ✅ Conclusão

O projeto desenvolveu um fluxo completo de Ciência de Dados aplicado à detecção de fraudes em cartões de crédito, abrangendo desde a compreensão e preparação dos dados até a construção, otimização e seleção de um modelo preditivo.

A comparação entre Regressão Logística, Random Forest e XGBoost, associada às diferentes estratégias de balanceamento, permitiu identificar as abordagens mais adequadas para lidar com o desbalanceamento extremo da base.

Após a avaliação comparativa e o refinamento dos modelos finalistas, o **XGBoost — Experimento C (scale_pos_weight=10)** na base original tratada foi selecionado como modelo definitivo.

Com o limiar padrão de 0,50, alcançou Precision de 94,81%, Recall de 76,84%, F1-Score de 0,8488 e Average Precision de 0,8246, identificando corretamente 73 das 95 fraudes do conjunto de teste e gerando apenas quatro falsos positivos.

O trabalho reforçou a importância de combinar análise exploratória, engenharia de atributos, estratégias de balanceamento, otimização de hiperparâmetros e avaliação por múltiplas métricas para desenvolver modelos de classificação em cenários de alta complexidade e desbalanceamento.

Projeto final desenvolvido como parte da formação em Ciência de Dados da EBAC.