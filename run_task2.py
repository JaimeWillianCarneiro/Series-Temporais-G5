#!/usr/bin/env python3
"""Task 2 — linear (OLS/Lasso/Ridge), árvore (boosting) e rede (MLP/RNN/LSTM), a partir de dados/.

Roda depois de `run.py` (Task 1), que grava as linhas de baselines e SARIMA em
metricas.csv / previsoes_validacao.csv. Este script acrescenta `linear`, `boosting`
e `rede` sem tocar nas linhas da Task 1 e copia as duas tabelas para saidas/.

Mesma lógica de analise_task2.ipynb:
  - features: lags 1, 7, 14, 28 do próprio y; médias dos últimos 7 e 28 dias; dia da
    semana; snap_CA; dummies de event_name_1/2 e event_type_1/2; os três preços semanais
    padronizados com média/desvio do treino (na validação interna, do treino até a origem);
  - linear: estratégia direta (28 modelos, um por horizonte) ou recursiva, conjunto de
    colunas (best subset de lags, de lags + médias, ou conjunto completo) e OLS / Lasso /
    Ridge com alpha, tudo escolhido por série pelo MAE médio em três origens internas
    (2016-01-03, 2016-01-31 e 2016-02-28);
  - árvore: RandomForest / GradientBoosting / HistGradientBoosting com hiperparâmetros
    fixos, escolha por MAE na origem interna 2016-02-28 (prevê 2016-02-29..2016-03-27);
  - rede: grade MLP / RNN / LSTM escolhida pelo MAE médio nas mesmas três origens internas;
  - boosting e rede são recursivos: a previsão de t+1 volta como lag. O y da validação
    nunca entra; os 28 dias de validação só publicam.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import time
from itertools import product, combinations
from pathlib import Path

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
import warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ts_utils import RAIZ, SERIES, calcular_metricas, carregar_dados  # noqa: E402



ORIGEM = pd.Timestamp("2016-03-27")
ORIGENS_INTERNAS = [
    pd.Timestamp("2016-01-03"),
    pd.Timestamp("2016-01-31"),
    pd.Timestamp("2016-02-28"),
]
ORIGEM_INTERNA = ORIGENS_INTERNAS[-1]
LAGS = [1, 7, 14, 28]
ALPHAS_LASSO = [0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]
ALPHAS_RIDGE = [0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]
# Era 100000: com alpha pequeno o Lasso não converge e ia até o limite em cada um dos 672 ajustes
# (8 alphas x 3 origens x 28 horizontes). Os avisos de não convergência são silenciados abaixo.
LASSO_MAX_ITER = 10000
COLS_NAO_FEATURE = ["store_total", "FOODS", "HOBBIES", "date", "preco_store_total", "preco_FOODS", "preco_HOBBIES"]
CANDIDATOS_ARVORE = {
    "RandomForest": lambda: RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=1),
    "GradientBoosting": lambda: GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42
    ),
    "HistGradientBoosting": lambda: HistGradientBoostingRegressor(
        max_iter=300, max_depth=6, learning_rate=0.05, random_state=42
    ),
}

SEQ_LEN = 7
GRID_HIDDEN_SIZE = [16, 32]
GRID_NUM_LAYERS = [1, 2]
GRID_LR = [0.001, 0.005]
GRID_WEIGHT_DECAY = [0, 1e-4]
DROPOUT_RATE = 0.2

MEDIAS_LAGS = [7, 28]
COLS_LAGS = [f"lag_{l}" for l in LAGS]
COLS_MEDIAS = [f"media_lag_{w}" for w in MEDIAS_LAGS]
COLS_LAGS_MEDIAS = COLS_LAGS + COLS_MEDIAS

# processos usados na grade de redes (cada candidato é independente); sobrescreva com N_JOBS=...
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))

_T0 = time.perf_counter()


def log(msg, nivel=0):
    """Print com tempo decorrido desde o início do script ([mm:ss]) e indentação por nível."""
    t = int(time.perf_counter() - _T0)
    print(f"[{t // 60:02d}:{t % 60:02d}] {'    ' * nivel}{msg}", flush=True)


def set_seeds(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout_rate=0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)

    def forward(self, x):
        out = self.dropout(self.relu(self.fc1(x)))
        out = self.relu(self.fc2(out))
        return self.fc3(out)


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.RNN(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        self.rnn.flatten_parameters()
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, _ = self.rnn(x, h0)
        return self.fc(out[:, -1, :])


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        self.lstm.flatten_parameters()
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def torch_pandas_decorator(funcao):
    def wrapper(*args, **kwargs):
        if (
            funcao.__name__ == "fit"
            and len(args) > 1
            and hasattr(args[0], "feature_names_in_")
            and isinstance(args[1], pd.DataFrame)
        ):
            args[0].feature_names_in_ = args[1].columns.tolist()

        novos_args = tuple(
            torch.tensor(arg.astype("float32").values, dtype=torch.float32)
            if isinstance(arg, (pd.DataFrame, pd.Series))
            else arg
            for arg in args
        )
        novos_kwargs = {
            k: (
                torch.tensor(v.astype("float32").values, dtype=torch.float32)
                if isinstance(v, (pd.DataFrame, pd.Series))
                else v
            )
            for k, v in kwargs.items()
        }
        resultado = funcao(*novos_args, **novos_kwargs)
        if isinstance(resultado, torch.Tensor):
            resultado = resultado.to("cpu").detach().numpy()
            if resultado.ndim == 2 and resultado.shape[1] == 1:
                resultado = resultado.flatten()
        return resultado

    return wrapper


class TorchAdapter:
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        seq_len: int = SEQ_LEN,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.seq_len = seq_len
        self.is_rnn = hasattr(self.model, "rnn") or hasattr(self.model, "lstm")
        self.feature_names_in_: list = None
        self.x_mean = None
        self.x_std = None
        self.y_mean = None
        self.y_std = None
        self.raw_x_tail = None

    @torch_pandas_decorator
    def fit(self, X: torch.Tensor, y: torch.Tensor, epochs: int = 150, batch_size: int = 64) -> "TorchAdapter":
        X = X.to(self.device)
        y = y.to(self.device)

        # Guarda as últimas (seq_len - 1) linhas brutas até a origem para iniciar a janela sequencial sem vazamento
        if self.is_rnn and self.seq_len > 1:
            self.raw_x_tail = X[-(self.seq_len - 1) :].detach().cpu().numpy().copy()

        self.x_mean = torch.zeros((1, X.shape[1]), dtype=torch.float32, device=self.device)
        self.x_std = torch.ones((1, X.shape[1]), dtype=torch.float32, device=self.device)
        idx_lags = [i for i, col in enumerate(self.feature_names_in_) if str(col).startswith("lag_")]
        self.x_mean[:, idx_lags] = X[:, idx_lags].mean(dim=0, keepdim=True)
        self.x_std[:, idx_lags] = X[:, idx_lags].std(dim=0, keepdim=True) + 1e-8
        X = (X - self.x_mean) / self.x_std

        if y.dim() == 1 or (y.dim() == 2 and y.shape[1] != 1):
            y = y.view(-1, 1)

        self.y_mean = y.mean(dim=0, keepdim=True)
        self.y_std = y.std(dim=0, keepdim=True)
        self.y_std[self.y_std == 0] = 1.0
        y = (y - self.y_mean) / self.y_std

        # Monta janelas temporais reais (batch, seq_len, n_features) para RNN/LSTM; MLP permanece 2D
        if self.is_rnn and X.dim() == 2:
            X = X.unfold(dimension=0, size=self.seq_len, step=1).permute(0, 2, 1)
            y = y[self.seq_len - 1 :]

        # Lotes por fatiamento direto: mesmos lotes do DataLoader(shuffle=False), sem o custo de
        # indexar amostra a amostra e reempilhar a cada passo
        n = X.shape[0]
        self.model.train()
        for _ in range(epochs):
            # o DataLoader sorteia uma semente a cada época (mesmo com shuffle=False); repetir o sorteio
            # mantém o mesmo estado do gerador para o dropout, e os resultados ficam idênticos à versão anterior
            torch.empty((), dtype=torch.int64).random_()
            for ini in range(0, n, batch_size):
                bx = X[ini : ini + batch_size]
                by = y[ini : ini + batch_size]
                output = self.model(bx)
                loss = self.criterion(output, by)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return self

    @torch_pandas_decorator
    def predict(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.device)
        x_mean = self.x_mean.to(self.device)
        x_std = self.x_std.to(self.device)
        y_mean = self.y_mean.to(self.device)
        y_std = self.y_std.to(self.device)

        X = (X - x_mean) / x_std
        if self.is_rnn and X.dim() == 2:
            if X.shape[0] == self.seq_len:
                X = X.unsqueeze(0)
            else:
                X = X.unfold(dimension=0, size=self.seq_len, step=1).permute(0, 2, 1)

        self.model.eval()
        with torch.no_grad():
            previsao_normalizada = self.model(X)
        return (previsao_normalizada * y_std) + y_mean


def criar_adaptador(input_size, classe_rede, is_recorrente, h, l, taxa_lr, wd, crit, seq_len=SEQ_LEN):
    set_seeds(42)
    if is_recorrente:
        modelo = classe_rede(
            input_size=input_size, hidden_size=h, num_layers=l, output_size=1, dropout_rate=DROPOUT_RATE
        )
    else:
        modelo = classe_rede(input_size=input_size, hidden_size=h, output_size=1, dropout_rate=DROPOUT_RATE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = modelo.to(device)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa_lr, weight_decay=wd)
    return TorchAdapter(modelo, crit, otimizador, seq_len=seq_len)


def montar_candidatos_rede(input_size):
    criterions = [("L1", nn.L1Loss()), ("MSE", nn.MSELoss())]
    wd = 1e-4
    candidatos = {}

    for h, taxa_lr, (nome_c, crit) in product(GRID_HIDDEN_SIZE, GRID_LR, criterions):
        nome = f"MLP_h{h}_lr{taxa_lr}_wd{wd}_{nome_c}"
        candidatos[nome] = lambda h=h, taxa_lr=taxa_lr, crit=crit: criar_adaptador(
            input_size, MLP, False, h, 1, taxa_lr, wd, crit
        )

    for nome_arq, classe_arq in [("RNN", RNN), ("LSTM", LSTM)]:
        for h, l, taxa_lr, (nome_c, crit) in product(GRID_HIDDEN_SIZE, GRID_NUM_LAYERS, GRID_LR, criterions):
            nome = f"{nome_arq}_h{h}_l{l}_lr{taxa_lr}_wd{wd}_{nome_c}"
            candidatos[nome] = lambda c=classe_arq, h=h, l=l, taxa_lr=taxa_lr, crit=crit: criar_adaptador(
                input_size, c, True, h, l, taxa_lr, wd, crit
            )

    return candidatos

def _avaliar_rede(nome, ctor, folds, epochs):
    """Treina um candidato em cada origem interna e devolve os MAEs (roda num processo separado)."""
    t0 = time.perf_counter()
    maes = []
    for X_o, y_o, h_o, y_alvo_o, cov_o_fut in folds:
        m = ctor().fit(X_o, y_o, epochs=epochs)
        maes.append(mean_absolute_error(y_alvo_o, prever_recursivo(m, h_o, cov_o_fut)))
    return nome, maes, time.perf_counter() - t0


def escolher_rede(treino, cov, serie, candidatos_rede, origens=ORIGENS_INTERNAS, epochs=120):
    """Avalia cada arquitetura da grade nas múltiplas origens internas (sem vazamento) pelo MAE médio.

    Os candidatos rodam em paralelo (N_JOBS processos); cada um fixa a própria semente em
    criar_adaptador, então o resultado é o mesmo da execução sequencial.
    """
    folds = []
    for o in origens:
        cov_o, _ = padronizar_precos(cov, o)
        hist_o = treino[treino["date"] <= o]
        alvo_o = treino[(treino["date"] > o) & (treino["date"] <= o + pd.Timedelta(days=28))]
        cov_o_fut = cov_o[cov_o["date"].isin(alvo_o["date"])].sort_values("date")
        X_o, y_o = montar_treino(hist_o, cov_o, serie)
        folds.append((X_o, y_o, hist_o[serie].to_numpy(), alvo_o[serie].to_numpy(), cov_o_fut))

    total = len(candidatos_rede)
    log(
        f"Rede: grade de {total} arquiteturas x {len(folds)} origens x {epochs} épocas "
        f"({N_JOBS} processos em paralelo)",
        2,
    )
    erros_medios = {}
    erros_detalhe = {}
    resultados = Parallel(n_jobs=N_JOBS, return_as="generator")(
        delayed(_avaliar_rede)(nome, ctor, folds, epochs) for nome, ctor in candidatos_rede.items()
    )
    for k, (nome, maes_o, dt) in enumerate(resultados, 1):
        erros_medios[nome] = float(np.mean(maes_o))
        erros_detalhe[nome] = maes_o
        log(f"[{k:2d}/{total}] {nome:<34} MAE médio={erros_medios[nome]:>10,.1f}  ({dt:.0f}s)", 3)

    vencedor = min(erros_medios, key=erros_medios.get)
    log(f"Rede vencedora: {vencedor} (MAE médio={erros_medios[vencedor]:,.1f})", 2)
    return vencedor, erros_medios, erros_detalhe


def montar_linear(estimador, cols_num=None):
    """Padroniza colunas numéricas contínuas (lags e médias de lags) no treino do ajuste."""
    if cols_num is None:
        cols_num = COLS_LAGS_MEDIAS
    cols_pad = [c for c in cols_num if c in COLS_LAGS_MEDIAS]
    if not cols_pad:
        return Pipeline([("reg", estimador)])
    pre = ColumnTransformer(
        [("num", StandardScaler(), cols_pad)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline([("pre", pre), ("reg", estimador)])


def carregar_covariaveis():
    cov = pd.read_csv(RAIZ / "dados" / "covariaveis.csv", parse_dates=["date"])
    cov["dia_semana"] = cov["date"].dt.dayofweek
    return pd.get_dummies(cov, columns=["dia_semana", "event_name_1", "event_type_1", "event_name_2", "event_type_2"])


def padronizar_precos(cov, ate):
    """Padroniza preco_<serie> com média/desvio só das datas <= ate (Timestamp ou máscara booleana)."""
    cov = cov.copy()
    stats = {}
    ref = ate if isinstance(ate, pd.Series) else cov["date"] <= ate
    for s in SERIES:
        m, d = cov.loc[ref, f"preco_{s}"].mean(), cov.loc[ref, f"preco_{s}"].std()
        stats[s] = (m, d)
        cov[f"preco_{s}_padronizada"] = (cov[f"preco_{s}"] - m) / d
    return cov, stats

def montar_treino(df_y, cov, serie, h=1):
    """Lags reais de y (lags >= h) + médias móveis de lags até a origem + covariáveis do dia."""
    d = df_y[["date", serie]].sort_values("date").copy()
    for lag in LAGS:
        if lag >= h:
            d[f"lag_{lag}"] = d[serie].shift(lag)
    for w in MEDIAS_LAGS:
        d[f"media_lag_{w}"] = d[serie].shift(h).rolling(w).mean()
    d = d.dropna().merge(cov, on="date", how="inner")
    return d.drop(columns=COLS_NAO_FEATURE, errors="ignore"), d[serie]

def prever_recursivo(modelo, y_hist, cov_fut, X_hist=None):
    """Previsão recursiva de 1 passo à frente (suporta lags e médias móveis de lags)."""
    feats = list(modelo.feature_names_in_)
    base = cov_fut.reset_index(drop=True).reindex(columns=feats, fill_value=0).astype(float)
    ys = list(map(float, y_hist))
    preds = []

    is_seq_torch = getattr(modelo, "is_rnn", False) and getattr(modelo, "seq_len", 1) > 1
    if is_seq_torch:
        seq_len = modelo.seq_len
        if X_hist is not None:
            hist_tail = X_hist[feats].iloc[-(seq_len - 1) :].to_numpy(dtype=float)
        else:
            hist_tail = np.asarray(modelo.raw_x_tail, dtype=float)

    for i in range(len(base)):
        linha = base.iloc[[i]].copy()
        for lag in LAGS:
            if f"lag_{lag}" in feats:
                linha[f"lag_{lag}"] = ys[-lag]
        for w in MEDIAS_LAGS:
            if f"media_lag_{w}" in feats:
                linha[f"media_lag_{w}"] = np.mean(ys[-w:])

        if is_seq_torch:
            janela_np = np.vstack([hist_tail, linha[feats].to_numpy(dtype=float)])
            janela_df = pd.DataFrame(janela_np, columns=feats)
            p = float(modelo.predict(janela_df)[0])
            hist_tail = janela_np[1:]
        else:
            p = float(modelo.predict(linha[feats])[0])

        preds.append(p)
        ys.append(p)
    return np.array(preds)


def _estimador_linear(tipo, alpha):
    if tipo == "OLS":
        return LinearRegression()
    if tipo == "Lasso":
        return Lasso(alpha=alpha, max_iter=LASSO_MAX_ITER)
    if tipo == "Ridge":
        return Ridge(alpha=alpha)
    raise ValueError(tipo)


def ajustar_linear(tipo, alpha, X, y, cols=None, estrategia="recursiva", df_y_hist=None, cov_hist=None, serie=None):
    """Ajusta o modelo linear vencedor (recursivo = 1 pipeline; direto = lista de 28 modelos)."""
    if estrategia == "recursiva":
        cols_uso = list(cols) if cols is not None else list(X.columns)
        return montar_linear(_estimador_linear(tipo, alpha), cols_uso).fit(X[cols_uso], y)

    modelos_h = []
    for h in range(1, 29):
        Xh, yh = montar_treino(df_y_hist, cov_hist, serie, h=h)
        cols_h = [c for c in cols if c in Xh.columns] if cols is not None else list(Xh.columns)
        if not cols_h:
            m_h = DummyRegressor(strategy="mean").fit(np.zeros((len(yh), 1)), yh)
            m_h.feature_names_in_ = np.array([], dtype=object)
        else:
            m_h = montar_linear(_estimador_linear(tipo, alpha), cols_h).fit(Xh[cols_h], yh)
        modelos_h.append(m_h)
    return modelos_h


def prever_direto(modelos_por_h, y_hist, cov_fut):
    """Previsão direta: usa o modelo específico de cada horizonte h (1..28) sem realimentar erros."""
    ys = list(map(float, y_hist))
    cov_reset = cov_fut.reset_index(drop=True)
    preds = []
    for idx, modelo in enumerate(modelos_por_h):
        h = idx + 1
        feats = list(modelo.feature_names_in_)
        if not feats:
            preds.append(float(modelo.predict(np.zeros((1, 1)))[0]))
            continue
        linha = cov_reset.iloc[[idx]].reindex(columns=feats, fill_value=0).astype(float).copy()
        for lag in LAGS:
            if lag >= h and f"lag_{lag}" in feats:
                linha[f"lag_{lag}"] = ys[h - 1 - lag]
        for w in MEDIAS_LAGS:
            if f"media_lag_{w}" in feats:
                linha[f"media_lag_{w}"] = np.mean(ys[-w:])
        preds.append(float(modelo.predict(linha[feats])[0]))
    return np.array(preds)

def prever_linear(pacote_ou_modelo, y_hist, cov_fut):
    """Wrapper único para prever tanto estratégia recursiva quanto direta."""
    if isinstance(pacote_ou_modelo, dict):
        if pacote_ou_modelo.get("estrategia") == "direta":
            return prever_direto(pacote_ou_modelo["modelo"], y_hist, cov_fut)
        return prever_recursivo(pacote_ou_modelo["modelo"], y_hist, cov_fut)
    if isinstance(pacote_ou_modelo, list):
        return prever_direto(pacote_ou_modelo, y_hist, cov_fut)
    return prever_recursivo(pacote_ou_modelo, y_hist, cov_fut)
def escolher_linear(treino, cov, serie, origens=ORIGENS_INTERNAS):
    """Compara no treino (3 origens internas):
    1) Estratégia recursiva vs. direta (começando pelo OLS);
    2) Conjuntos de colunas: so_lags (best subset), lags_medias (best subset) e completo (OLS, Lasso, Ridge).
    """
    folds = []
    for o in origens:
        cov_o, _ = padronizar_precos(cov, o)
        hist = treino[treino["date"] <= o].sort_values("date")
        alvo = treino[(treino["date"] > o) & (treino["date"] <= o + pd.Timedelta(days=28))].sort_values("date")
        fut = cov_o[cov_o["date"].isin(alvo["date"])].sort_values("date")
        X_rec, y_rec = montar_treino(hist, cov_o, serie, h=1)
        folds.append((hist, cov_o, X_rec, y_rec, hist[serie].to_numpy(), alvo[serie].to_numpy(), fut))

    # 1. Comparação Direta vs. Recursiva (OLS no conjunto completo)
    log(f"Linear 1/3: OLS recursivo vs. direto (28 modelos) em {len(folds)} origens internas", 2)
    maes_rec_ols, maes_dir_ols = [], []
    for hist, cov_o, X_rec, y_rec, h_vals, y_alvo, fut in folds:
        m_rec = ajustar_linear("OLS", None, X_rec, y_rec, estrategia="recursiva")
        maes_rec_ols.append(mean_absolute_error(y_alvo, prever_recursivo(m_rec, h_vals, fut)))

        m_dir = ajustar_linear("OLS", None, None, None, estrategia="direta", df_y_hist=hist, cov_hist=cov_o, serie=serie)
        maes_dir_ols.append(mean_absolute_error(y_alvo, prever_direto(m_dir, h_vals, fut)))

    mae_ols_rec = float(np.mean(maes_rec_ols))
    mae_ols_dir = float(np.mean(maes_dir_ols))
    estrategia_vencedora = "direta" if mae_ols_dir < mae_ols_rec else "recursiva"
    log(
        f"MAE recursiva={mae_ols_rec:,.1f} | direta={mae_ols_dir:,.1f} -> estratégia: {estrategia_vencedora}",
        3,
    )

    def avaliar_candidato(tipo, alpha, cols, est=estrategia_vencedora):
        maes = []
        for hist, cov_o, X_rec, y_rec, h_vals, y_alvo, fut in folds:
            m = ajustar_linear(
                tipo, alpha, X_rec, y_rec, cols=cols, estrategia=est, df_y_hist=hist, cov_hist=cov_o, serie=serie
            )
            yhat = prever_direto(m, h_vals, fut) if est == "direta" else prever_recursivo(m, h_vals, fut)
            maes.append(mean_absolute_error(y_alvo, yhat))
        return float(np.mean(maes)), float(np.std(maes, ddof=1))

    # 2. Best Subset nos conjuntos pequenos (so_lags e lags_medias)
    subsets_lags = [list(c) for k in range(1, len(COLS_LAGS) + 1) for c in combinations(COLS_LAGS, k)]
    subsets_lm = [list(c) for k in range(1, len(COLS_LAGS_MEDIAS) + 1) for c in combinations(COLS_LAGS_MEDIAS, k)]
    log(
        f"Linear 2/3: best subset OLS ({estrategia_vencedora}) — {len(subsets_lags)} subconjuntos de lags "
        f"+ {len(subsets_lm)} de lags/médias",
        2,
    )
    best_so_lags = min(((*avaliar_candidato("OLS", None, sub), sub) for sub in subsets_lags), key=lambda x: x[0])
    log(f"so_lags     melhor={best_so_lags[2]}  MAE={best_so_lags[0]:,.1f}", 3)
    best_lags_medias = min(((*avaliar_candidato("OLS", None, sub), sub) for sub in subsets_lm), key=lambda x: x[0])
    log(f"lags_medias melhor={best_lags_medias[2]}  MAE={best_lags_medias[0]:,.1f}", 3)

    # 3. Conjunto completo: OLS vs. Lasso vs. Ridge
    cols_full = list(folds[0][2].columns)
    log(
        f"Linear 3/3: conjunto completo ({len(cols_full)} colunas) — OLS + {len(ALPHAS_LASSO)} alphas Lasso "
        f"+ {len(ALPHAS_RIDGE)} alphas Ridge",
        2,
    )
    mae_full_ols, std_full_ols = avaliar_candidato("OLS", None, cols_full)
    erros_lasso = {a: avaliar_candidato("Lasso", a, cols_full) for a in ALPHAS_LASSO}
    erros_ridge = {a: avaliar_candidato("Ridge", a, cols_full) for a in ALPHAS_RIDGE}

    best_a_lasso = min(erros_lasso, key=lambda a: erros_lasso[a][0])
    best_a_ridge = min(erros_ridge, key=lambda a: erros_ridge[a][0])
    log(
        f"OLS MAE={mae_full_ols:,.1f} | Lasso(a={best_a_lasso}) MAE={erros_lasso[best_a_lasso][0]:,.1f} | "
        f"Ridge(a={best_a_ridge}) MAE={erros_ridge[best_a_ridge][0]:,.1f}",
        3,
    )

    opcoes = [
        ("OLS", None, "so_lags", best_so_lags[2], best_so_lags[0], best_so_lags[1]),
        ("OLS", None, "lags_medias", best_lags_medias[2], best_lags_medias[0], best_lags_medias[1]),
        ("OLS", None, "completo", cols_full, mae_full_ols, std_full_ols),
        ("Lasso", best_a_lasso, "completo", cols_full, *erros_lasso[best_a_lasso]),
        ("Ridge", best_a_ridge, "completo", cols_full, *erros_ridge[best_a_ridge]),
    ]
    tipo, alpha, conj_vencedor, cols_vencedoras, mae_vencedor, desvio_vencedor = min(opcoes, key=lambda x: x[4])
    log(f"Linear vencedor: {tipo} (a={alpha}), conjunto={conj_vencedor}, MAE={mae_vencedor:,.1f}", 2)

    return {
        "estrategia": estrategia_vencedora,
        "mae_ols_recursiva": mae_ols_rec,
        "mae_ols_direta": mae_ols_dir,
        "conjunto": conj_vencedor,
        "cols": cols_vencedoras,
        "tipo": tipo,
        "alpha": alpha,
        "mae": mae_vencedor,
        "desvio": desvio_vencedor,
        "mae_so_lags": best_so_lags[0],
        "cols_so_lags": best_so_lags[2],
        "mae_lags_medias": best_lags_medias[0],
        "cols_lags_medias": best_lags_medias[2],
        "mae_ols": mae_full_ols,
        "erros_lasso": {a: v[0] for a, v in erros_lasso.items()},
        "erros_ridge": {a: v[0] for a, v in erros_ridge.items()},
    }


def main():
    log("Carregando dados (treino, validação e covariáveis)")
    treino, val = carregar_dados()
    treino = treino.sort_values("date").reset_index(drop=True)
    assert treino["date"].max() == ORIGEM and len(val) == 28
    cov = carregar_covariaveis()

    # validação interna (dentro do treino)
    cov_int, _ = padronizar_precos(cov, ORIGEM_INTERNA)
    hist_int = treino[treino["date"] <= ORIGEM_INTERNA]
    alvo_int = treino[treino["date"] > ORIGEM_INTERNA]
    cov_int_fut = cov_int[cov_int["date"].isin(alvo_int["date"])].sort_values("date")

    cov_fin, stats = padronizar_precos(cov, ORIGEM)
    cov_val = cov_fin[cov_fin["date"].isin(val["date"])].sort_values("date")
    assert (cov_val["date"].to_numpy() == val["date"].to_numpy()).all()

    X_exemplo, _ = montar_treino(hist_int, cov_int, SERIES[0])
    candidatos_rede = montar_candidatos_rede(X_exemplo.shape[1])

    log(
        f"Treino até {ORIGEM.date()} ({len(treino)} dias) | validação: {len(val)} dias | "
        f"{X_exemplo.shape[1]} features | {len(candidatos_rede)} redes candidatas"
    )

    escolhas, linhas = [], []
    for i_s, s in enumerate(SERIES, 1):
        t_serie = time.perf_counter()
        log("=" * 70)
        log(f"Série {i_s}/{len(SERIES)}: {s}")
        X_int, y_int = montar_treino(hist_int, cov_int, s)
        y_alvo = alvo_int[s].to_numpy()
        h_int = hist_int[s].to_numpy()

        # --- Validação Interna: Linear (direta vs recursiva, colunas, OLS/Lasso/Ridge) ---
        log("[1/5] Validação interna — modelo linear", 1)
        esc_linear = escolher_linear(treino, cov, s)
        tipo_linear, alpha_linear, mae_linear = esc_linear["tipo"], esc_linear["alpha"], esc_linear["mae"]
        est_linear, conj_linear, cols_linear = esc_linear["estrategia"], esc_linear["conjunto"], esc_linear["cols"]

        # --- Validação Interna: Árvore ---
        log(f"[2/5] Validação interna — árvores (origem {ORIGEM_INTERNA.date()})", 1)
        mae_arv = {}
        for n, c in CANDIDATOS_ARVORE.items():
            t0 = time.perf_counter()
            mae_arv[n] = mean_absolute_error(y_alvo, prever_recursivo(c().fit(X_int, y_int), h_int, cov_int_fut))
            log(f"{n:<22} MAE={mae_arv[n]:>10,.1f}  ({time.perf_counter() - t0:.0f}s)", 2)
        arvore = min(mae_arv, key=mae_arv.get)
        log(f"Árvore vencedora: {arvore}", 2)

        # --- Validação Interna: Rede ---
        log("[3/5] Validação interna — redes neurais", 1)
        rede, erros_rede, _ = escolher_rede(treino, cov, s, candidatos_rede)
        mae_rede_vencedor = erros_rede[rede]

        escolhas.append({
            "series": s,
            "estrategia_linear": est_linear,
            "mae_ols_recursiva": esc_linear["mae_ols_recursiva"],
            "mae_ols_direta": esc_linear["mae_ols_direta"],
            "conjunto_linear": conj_linear,
            "n_cols_linear": len(cols_linear),
            "cols_linear": ",".join(cols_linear),
            "tipo_linear": tipo_linear,
            "alpha_linear": alpha_linear,
            "mae_int_linear": mae_linear,
            "desvio_int_linear": esc_linear["desvio"],
            "arvore": arvore,
            "rede": rede,
            "mae_int_rede": mae_rede_vencedor,
            **{f"mae_int_{n}": v for n, v in mae_arv.items()},
        })
        log(
            f"Resumo {s}: linear={tipo_linear} (a={alpha_linear}) | árvore={arvore} | rede={rede}", 1
        )
        log(
            f"MAE int: linear={mae_linear:,.1f} | rede={mae_rede_vencedor:,.1f} | "
            f"árvores={ {n: round(v, 1) for n, v in mae_arv.items()} }",
            1,
        )

        # --- Ajuste definitivo em todo o treino ---
        log(f"[4/5] Ajuste final dos vencedores em todo o treino (até {ORIGEM.date()})", 1)
        X, y = montar_treino(treino, cov_fin, s)

        t0 = time.perf_counter()
        clf_linear = ajustar_linear(
            tipo_linear, alpha_linear, X, y, cols=cols_linear,
            estrategia=est_linear, df_y_hist=treino, cov_hist=cov_fin, serie=s
        )
        log(f"linear   ({tipo_linear}, {est_linear}) ajustado ({time.perf_counter() - t0:.0f}s)", 2)
        t0 = time.perf_counter()
        modelo_arvore = CANDIDATOS_ARVORE[arvore]().fit(X, y)
        log(f"boosting ({arvore}) ajustado ({time.perf_counter() - t0:.0f}s)", 2)
        t0 = time.perf_counter()
        modelo_rede = candidatos_rede[rede]().fit(X, y)
        log(f"rede     ({rede}, 150 épocas) ajustada ({time.perf_counter() - t0:.0f}s)", 2)
        modelos = {"linear": clf_linear, "boosting": modelo_arvore, "rede": modelo_rede}

        log(f"[5/5] Salvando modelos (.pkl) e prevendo os {len(cov_val)} dias de validação", 1)
        pacote_linear = {
            "modelo": clf_linear,
            "estrategia": est_linear,
            "conjunto": conj_linear,
            "cols": cols_linear,
            "tipo_modelo": tipo_linear,
            "alpha": alpha_linear,
            "lags": LAGS,
            "medias_lags": MEDIAS_LAGS,
            "stats_precos": stats,
        }
        joblib.dump(pacote_linear, RAIZ / f"modelo_{s}.pkl")
        joblib.dump(
            {"modelo": modelos["boosting"], "nome": arvore, "lags": LAGS, "stats_precos": stats},
            RAIZ / f"modelo_arvore_{s}.pkl",
        )
        joblib.dump(
            {"modelo": modelos["rede"], "arquitetura_vencedora": rede, "lags": LAGS, "stats_precos": stats},
            RAIZ / f"modelo_rede_{s}.pkl",
        )
        
        for nome, m in modelos.items():
            if nome == "linear":
                yhat = prever_linear(pacote_linear, treino[s].to_numpy(), cov_val)
            else:
                yhat = prever_recursivo(m, treino[s].to_numpy(), cov_val)
            linhas += [
                {"date": d.strftime("%Y-%m-%d"), "series": s, "modelo": nome, "yhat": v}
                for d, v in zip(cov_val["date"], yhat)
            ]
        log(f"Série {s} concluída em {(time.perf_counter() - t_serie) / 60:.1f} min", 1)

    log("=" * 70)
    log("Gravando previsões e métricas (acrescentando às linhas da Task 1)")
    novos = pd.DataFrame(linhas)
    (RAIZ / "saidas").mkdir(exist_ok=True)
    pd.DataFrame(escolhas).to_csv(RAIZ / "saidas" / "escolhas_task2.csv", index=False)

    # acrescenta às tabelas da Task 1 (gravadas por run.py) sem mexer nas linhas dela
    prev = pd.read_csv(RAIZ / "previsoes_validacao.csv")
    prev = prev[~prev["modelo"].isin(novos["modelo"].unique())]
    assert {"naive_sazonal", "sarima"} <= set(prev["modelo"]), "rode python run.py antes"
    prev = pd.concat([prev, novos], ignore_index=True)

    met = pd.read_csv(RAIZ / "metricas.csv")
    met = met[~met["modelo"].isin(novos["modelo"].unique())]
    novas_met = []
    for s in SERIES:
        for nome in novos["modelo"].unique():
            p = novos[(novos.series == s) & (novos.modelo == nome)]
            j = val[["date", s]].assign(date=val["date"].dt.strftime("%Y-%m-%d")).merge(p, on="date")
            assert len(j) == 28
            mae, rmse, mase = calcular_metricas(treino[s].to_numpy(), j[s].to_numpy(), j["yhat"].to_numpy())
            novas_met.append({"series": s, "modelo": nome, "mae": mae, "rmse": rmse, "mase": mase})
    met = pd.concat([met, pd.DataFrame(novas_met)], ignore_index=True)

    for pasta in (RAIZ, RAIZ / "saidas"):
        prev.to_csv(pasta / "previsoes_validacao.csv", index=False)
        met.to_csv(pasta / "metricas.csv", index=False)
    print(met.round(3).to_string(index=False))
    log("Concluído: metricas.csv, previsoes_validacao.csv (raiz e saidas/), saidas/escolhas_task2.csv")

if __name__ == "__main__":
    main()