# Atividade 1 - MLP do zero (Sigmoid + Softmax + Cross-Entropy + Backpropagation)
# Comparação com MLPClassifier (scikit-learn) e PyTorch nos datasets Iris e MNIST

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, fetch_openml, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import torch
import torch.nn as nn


# ------------------------------------------------------------------
# Funções auxiliares
# ------------------------------------------------------------------
def Sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def Softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)  # estabilidade numérica
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def OneHot(y, n_classes):
    m = np.zeros((len(y), n_classes))
    m[np.arange(len(y)), y] = 1
    return m


def CrossEntropy(y_onehot, probs):
    return -np.mean(np.sum(y_onehot * np.log(probs + 1e-12), axis=1))


# ------------------------------------------------------------------
# MLP do zero
# ------------------------------------------------------------------
class MLPDoZero:
    def __init__(self, n_entradas, n_ocultos, n_classes, taxa_aprendizado=0.1, seed=42):
        rng = np.random.default_rng(seed)
        # inicialização de Xavier/Glorot (a mesma ideia usada pelo sklearn)
        lim1 = np.sqrt(6 / (n_entradas + n_ocultos))
        lim2 = np.sqrt(6 / (n_ocultos + n_classes))
        self.W1 = rng.uniform(-lim1, lim1, (n_entradas, n_ocultos))
        self.b1 = np.zeros((1, n_ocultos))
        self.W2 = rng.uniform(-lim2, lim2, (n_ocultos, n_classes))
        self.b2 = np.zeros((1, n_classes))
        self.n_classes = n_classes
        self.lr = taxa_aprendizado
        self.historico_loss = []

    def Forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = Sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = Softmax(self.z2)
        return self.a2

    def Backward(self, X, y_onehot):
        m = X.shape[0]
        # derivada de Softmax + Cross-Entropy: (y_pred - y_real)
        dz2 = (self.a2 - y_onehot) / m
        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        # volta para a camada oculta (derivada da sigmoid = a(1-a))
        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.a1 * (1 - self.a1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        # gradiente descendente
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def Fit(self, X, y, epocas=100, batch_size=None, seed=42):
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        batch_size = n if batch_size is None else batch_size
        Y = OneHot(y, self.n_classes)
        for ep in range(epocas):
            idx = rng.permutation(n)
            perdas = []
            for i in range(0, n, batch_size):
                lote = idx[i:i + batch_size]
                probs = self.Forward(X[lote])
                perdas.append(CrossEntropy(Y[lote], probs) * len(lote))
                self.Backward(X[lote], Y[lote])
            self.historico_loss.append(np.sum(perdas) / n)
        return self

    def Predict(self, X):
        return np.argmax(self.Forward(X), axis=1)


# ------------------------------------------------------------------
# Modelos de biblioteca com a mesma configuração
# ------------------------------------------------------------------
def TreinarSklearn(X, y, n_ocultos, lr, epocas, batch_size):
    modelo = MLPClassifier(hidden_layer_sizes=(n_ocultos,), activation="logistic",
                           solver="sgd", learning_rate_init=lr, learning_rate="constant",
                           momentum=0.0, nesterovs_momentum=False, alpha=0.0,
                           batch_size=batch_size if batch_size else X.shape[0],
                           max_iter=epocas, tol=0.0, n_iter_no_change=epocas + 1,
                           random_state=42)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # aviso de "não convergiu" ao atingir max_iter
        modelo.fit(X, y)
    return modelo, modelo.loss_curve_


def TreinarPyTorch(X, y, n_entradas, n_ocultos, n_classes, lr, epocas, batch_size):
    torch.manual_seed(42)
    modelo = nn.Sequential(nn.Linear(n_entradas, n_ocultos), nn.Sigmoid(),
                           nn.Linear(n_ocultos, n_classes))  # Softmax fica dentro da CrossEntropyLoss
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.SGD(modelo.parameters(), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    n = len(Xt)
    batch_size = n if batch_size is None else batch_size
    historico = []
    for ep in range(epocas):
        idx = torch.randperm(n)
        soma = 0.0
        for i in range(0, n, batch_size):
            lote = idx[i:i + batch_size]
            otimizador.zero_grad()
            loss = criterio(modelo(Xt[lote]), yt[lote])
            loss.backward()
            otimizador.step()
            soma += loss.item() * len(lote)
        historico.append(soma / n)
    return modelo, historico


def PredictPyTorch(modelo, X):
    with torch.no_grad():
        return modelo(torch.tensor(X, dtype=torch.float32)).argmax(dim=1).numpy()


def Metricas(nome, tempo, y_true, y_pred):
    return {"Modelo": nome, "Tempo (s)": round(tempo, 3),
            "Acurácia": round(accuracy_score(y_true, y_pred), 4),
            "Precisão": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "Recall": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "F1-Score": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4)}


# ------------------------------------------------------------------
# Experimento completo para um dataset
# ------------------------------------------------------------------
def RodarExperimento(nome_dataset, X, y, n_ocultos, lr, epocas, batch_size=None):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    n_entradas = X_tr.shape[1]
    n_classes = len(np.unique(y))
    print(f"\n===== {nome_dataset} | entradas={n_entradas} ocultos={n_ocultos} classes={n_classes} "
          f"lr={lr} épocas={epocas} batch={batch_size or 'full'} =====")

    resultados, curvas = [], {}

    t = time.time()
    mlp = MLPDoZero(n_entradas, n_ocultos, n_classes, lr).Fit(X_tr, y_tr, epocas, batch_size)
    resultados.append(Metricas("MLP do zero", time.time() - t, y_te, mlp.Predict(X_te)))
    curvas["MLP do zero"] = mlp.historico_loss

    t = time.time()
    sk, loss_sk = TreinarSklearn(X_tr, y_tr, n_ocultos, lr, epocas, batch_size)
    resultados.append(Metricas("sklearn MLPClassifier", time.time() - t, y_te, sk.predict(X_te)))
    curvas["sklearn MLPClassifier"] = loss_sk

    t = time.time()
    pt, loss_pt = TreinarPyTorch(X_tr, y_tr, n_entradas, n_ocultos, n_classes, lr, epocas, batch_size)
    resultados.append(Metricas("PyTorch", time.time() - t, y_te, PredictPyTorch(pt, X_te)))
    curvas["PyTorch"] = loss_pt

    print(pd.DataFrame(resultados).to_string(index=False))

    plt.figure(figsize=(7, 4))
    for nome, c in curvas.items():
        plt.plot(range(1, len(c) + 1), c, label=nome)
    plt.xlabel("Época")
    plt.ylabel("Loss (Cross-Entropy)")
    plt.title(f"Curvas de perda - {nome_dataset}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"loss_{nome_dataset.lower()}.png", dpi=120)


def CarregarMNIST(n_amostras=20000):
    try:
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="auto")
        y = y.astype(int)
        nome = "MNIST"
    except Exception as e:
        print(f"Não foi possível baixar o MNIST ({e}). Usando o Digits (8x8) como substituto.")
        X, y = load_digits(return_X_y=True)
        nome = "Digits"
    # usa um subconjunto para o treino não demorar demais
    if len(X) > n_amostras:
        idx = np.random.default_rng(0).choice(len(X), n_amostras, replace=False)
        X, y = X[idx], y[idx]
    return nome, X.astype(float), y


if __name__ == "__main__":
    # "aquecimento" do PyTorch: a primeira chamada é lenta e distorceria a medição de tempo
    TreinarPyTorch(np.zeros((4, 2)), np.array([0, 1, 0, 1]), 2, 2, 2, 0.1, 1, None)

    # Iris: gradiente descendente em lote completo
    iris = load_iris()
    RodarExperimento("Iris", iris.data, iris.target, n_ocultos=10, lr=0.1, epocas=500)

    # MNIST: mini-lotes para acelerar a convergência (mesma configuração nas 3 abordagens)
    nome, X, y = CarregarMNIST()
    RodarExperimento(nome, X, y, n_ocultos=64, lr=0.1, epocas=20, batch_size=128)

    plt.show()