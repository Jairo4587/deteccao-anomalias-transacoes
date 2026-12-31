# Detecção de Anomalias em Transações Financeiras

Desafio de projeto — Bootcamp Santander Dados com Python e IA (DIO).
Notebook que carrega uma base real de transações de cartão de crédito,
trata o desbalanceamento, treina e compara modelos e explica o que levou
uma transação a ser marcada como fraude.

## O problema, e por que o desbalanceamento muda a avaliação

A base `creditcard.csv` tem 284.807 transações, das quais só 0,17%
(492) são fraude. Um modelo que respondesse "não é fraude" para tudo
acertaria 99,83% — e não pegaria nenhuma fraude. Por isso a acurácia
não serve aqui: a decisão é por **recall, precisão e F1 da classe de
fraude**, além das curvas ROC e de precisão-recall.

## O que foi feito na preparação dos dados

- Base lida direto pelo link, com `pd.read_csv`, sem baixar o arquivo
  (ele passa de 100 MB e não vai para o repositório).
- `Amount` virou `log1p(Amount)`, para comprimir a cauda de valores altos.
- `Time` saiu do modelo: é só o instante da transação.
- Padronização com `StandardScaler` e separação treino/teste com
  `stratify`, mantendo a proporção de fraudes nos dois conjuntos.

## Comparação entre os modelos (base de teste, limiar 0,5)

| Modelo | ROC AUC | PR AUC | Recall (fraude) | Precisão (fraude) | F1 (fraude) |
|---|---|---|---|---|---|
| Random Forest | 0,9466 | 0,8245 | 0,7635 | 0,9339 | **0,8401** |
| Regressão logística | 0,9566 | 0,7095 | 0,6149 | 0,8585 | 0,7165 |
| XGBoost | 0,9702 | 0,7819 | 0,8311 | 0,4624 | 0,5942 |

O Random Forest é o mais equilibrado (melhor F1 e melhor PR AUC).
O XGBoost encontra mais fraudes (recall 0,83), mas com precisão de
0,46 — quase metade dos alertas seriam falsos.

## Limiar de decisão e SHAP

- **Limiar 0,5 → 0,3 no Random Forest:** recall de 0,76 para 0,82,
  precisão de 0,93 para 0,83. É a troca certa quando o objetivo é
  pegar mais fraudes.
- **Pipeline com GridSearchCV, escolhendo por recall:**
  `max_depth=10`, `min_samples_split=2`, `n_estimators=100`.
  O modelo final, com limiar 0,3, chega a recall de 0,84.
- **SHAP:** as variáveis que mais pesam na decisão são V12, V14 e V4,
  seguidas de V10, V11 e V3. Como V1–V28 são transformações por PCA,
  não dá para traduzir cada uma num comportamento de compra, mas o
  notebook mostra o SHAP de uma transação sinalizada como fraude,
  com o que pesou naquela decisão.

## O que mudei em relação ao que a Expert fez

- Comparei os três modelos numa mesma tabela de métricas da classe
  de fraude.
- Rodei o GridSearchCV numa amostra estratificada de 60 mil linhas do
  treino, para o ajuste caber no tempo do Colab gratuito, e treinei o
  modelo final na base completa.
- Usei `scale_pos_weight` no XGBoost para pesar a classe rara.

## Como executar

Abra `deteccao-anomalias-transacoes.ipynb` no Google Colab ou no
Jupyter e rode do início ao fim. O notebook já vem com as saídas
salvas (tabelas e curvas). Dependências em `requirements.txt`.
