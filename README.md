# Series-Temporais-G5

FGV EMAp · Séries Temporais 2026/2. Séries diárias da loja M5 `CA_1`: `store_total`, `FOODS`, `HOBBIES`.

- Task 1: diagnóstico, baselines e ARIMA/SARIMA. Enunciado: [`docs/enunciado-task1.md`](docs/enunciado-task1.md)
- Task 2: features de `covariaveis.csv`, `linear` (estratégia direta ou recursiva, colunas e OLS, Lasso ou Ridge escolhidos por série; lags e médias de lags padronizados), `boosting` e `rede` (MLP/RNN/LSTM em PyTorch), estes dois com previsão recursiva. Enunciado: [`docs/enunciado-task2.md`](docs/enunciado-task2.md)

## Como reproduzir

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py && python run_task2.py                       # ~40 min: Task 1 (baselines, SARIMA) + Task 2 (linear, boosting, rede)
python checks/check_task2.py --submission . --ate rede     # confere os critérios
```

`run.py` grava as linhas da Task 1, e `run_task2.py` acrescenta `linear`, `boosting` e `rede` às mesmas
tabelas, sem tocar nas linhas da Task 1. Rodar só `run.py` deixa `metricas.csv` sem as linhas da Task 2.

`run.py` e `run_task2.py` ajustam tudo **só no treino** (até 2016-03-27) e avaliam nos 28 dias de validação
(2016-03-28 a 2016-04-24). O holdout não é usado.

## Fonte da análise

[`analise_task2.ipynb`](analise_task2.ipynb) documenta a Task 2: colunas usadas, estratégia (direta ou recursiva), escolha de
hiperparâmetros na validação interna (dentro do treino: três origens, 2016-01-03, 2016-01-31 e 2016-02-28, para o `linear` e a `rede`; origem 2016-02-28 para o `boosting`),
visualizações e a comparação de cada classe com o naive sazonal e o SARIMA. Nas células do `linear`, o notebook
importa as funções de [`run_task2.py`](run_task2.py) (features, padronização, escolha e ajuste do linear, previsão
direta e recursiva) em vez de reimplementá-las, e só **confere** as previsões e métricas contra `previsoes_validacao.csv` e
`metricas.csv`, que quem grava é o `run_task2.py`. Rode `python run.py && python run_task2.py` antes do notebook.

[`analise_task1.ipynb`](analise_task1.ipynb) é o documento principal da Task 1: diagnóstico (série, tendência,
sazonalidade, zeros, ACF/PACF, ADF/KPSS), baselines e SARIMA, com o texto que justifica cada decisão
e a comparação com os baselines. Execute-o a partir da raiz, depois de rodar `python run.py`
(as células de conferência comparam o notebook com `metricas.csv`).

## Saídas do `run.py` e `run_task2.py`

| Arquivo | Conteúdo |
|---|---|
| `metricas.csv` | MAE, RMSE, MASE por série e modelo (`media`, `naive`, `naive_sazonal`, `drift`, `sarima`, `linear`, `boosting`, `rede`) |
| `previsoes_validacao.csv` | `date, series, modelo, yhat` |
| `saidas/ordens_sarima.csv` | ordem SARIMA escolhida por série, com AIC/BIC |
| `saidas/diagnostico_testes.csv` | zeros de calendário, ADF e KPSS |
| `figuras/diagnostico_<serie>.png` | série + média móvel, ACF e PACF no treino |
| `figuras/acf_pacf_diferenciada_<serie>.png` | ACF/PACF após a diferenciação escolhida (diff sazonal(7); d=0 nas três séries) |
| `figuras/previsoes_validacao.png` | previsões vs. real na validação |
| `saidas/escolhas_task2.csv` | `run_task2.py`: estratégia, colunas, modelo linear (OLS/Lasso/Ridge) e alpha, árvore e rede escolhidos por série, com MAE da validação interna |
| `modelo_<serie>.pkl`, `modelo_arvore_<serie>.pkl`, `modelo_rede_<serie>.pkl` | `run_task2.py`: modelos linear, boosting e rede ajustados até 2016-03-27 |

## Estrutura

```
analise_task1.ipynb   notebook da Task 1 (diagnóstico, baselines, SARIMA)
analise_task2.ipynb   notebook da Task 2 (features, linear, boosting, rede)
run.py                pipeline da Task 1: metricas.csv, previsoes e figuras
run_task2.py          pipeline da Task 2: acrescenta linear, boosting e rede
src/ts_utils.py       baselines, métricas e carregamento (usado por run.py e pelo notebook)
dados/                treino, validação e datas do holdout (sem y)
figuras/, saidas/     saídas geradas por run.py e run_task2.py
checks/               script de verificação do professor
docs/                 enunciado
AI_USAGE.md           uso de IA
```