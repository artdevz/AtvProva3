# Atividade 3 - SVM Linear de margem rígida pela formulação DUAL (scipy.optimize)
# Comparação com LogisticRegression (scikit-learn)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ------------------------------------------------------------------
# Resolvedor de Programação Quadrática com scipy.optimize (SLSQP)
#   min 1/2 z'Pz + q'z   s.a.  Gz <= h,  Az = b,  limites (bounds)
# ------------------------------------------------------------------
def ResolverQP(P, q, G=None, h=None, A=None, b=None, bounds=None, z0=None):
    restricoes = []
    if G is not None:
        restricoes.append({"type": "ineq", "fun": lambda z: h - G @ z, "jac": lambda z: -G})
    if A is not None:
        restricoes.append({"type": "eq", "fun": lambda z: A @ z - b, "jac": lambda z: A})
    z0 = np.zeros(len(q)) if z0 is None else z0
    res = minimize(lambda z: 0.5 * z @ P @ z + q @ z, z0, jac=lambda z: P @ z + q,
                   method="SLSQP", bounds=bounds, constraints=restricoes,
                   options={"maxiter": 2000, "ftol": 1e-12})
    return res.x


# ------------------------------------------------------------------
# Gerador de dados linearmente separáveis
# ------------------------------------------------------------------
def GerarDados(n_amostras=200, d=2, margem=1.0, proporcao_teste=0.3, seed=0):
    """Cria pontos separados pelo hiperplano w_real.x = 0 com uma faixa vazia de largura 'margem'."""
    rng = np.random.default_rng(seed)
    w_real = rng.normal(size=d)
    w_real /= np.linalg.norm(w_real)
    X = rng.normal(size=(n_amostras, d)) * 2
    y = np.where(X @ w_real >= 0, 1.0, -1.0)
    X = X + np.outer(y * margem / 2, w_real)  # empurra cada classe para o seu lado
    idx = rng.permutation(n_amostras)
    n_teste = int(n_amostras * proporcao_teste)
    te, tr = idx[:n_teste], idx[n_teste:]
    return X[tr], X[te], y[tr], y[te]


# ------------------------------------------------------------------
# SVM dual:  max  sum(a) - 1/2 sum_ij a_i a_j y_i y_j x_i.x_j
#            s.a. a_i >= 0  e  sum(a_i y_i) = 0
# O resolvedor minimiza, então usamos:  min 1/2 a'Pa - 1'a
# ------------------------------------------------------------------
class SVMDual:
    def Fit(self, X, y):
        n = X.shape[0]
        P = np.outer(y, y) * (X @ X.T) + 1e-8 * np.eye(n)  # pequeno termo para estabilidade
        q = -np.ones(n)
        limites = [(0, None)] * n      # a_i >= 0
        A = y.reshape(1, -1)           # sum(a_i y_i) = 0
        b = np.zeros(1)
        alphas = ResolverQP(P, q, A=A, b=b, bounds=limites)

        # vetores de suporte: alpha_i > 0
        self.idx_suporte = np.where(alphas > 1e-5)[0]
        self.alphas = alphas[self.idx_suporte]
        self.vetores_suporte = X[self.idx_suporte]
        y_sv = y[self.idx_suporte]
        # recupera w e b a partir dos alphas
        self.w = np.sum((self.alphas * y_sv)[:, None] * self.vetores_suporte, axis=0)
        self.b = np.mean(y_sv - self.vetores_suporte @ self.w)
        return self

    def Predict(self, X):
        return np.sign(X @ self.w + self.b)

    def Margem(self):
        return 2 / np.linalg.norm(self.w)


def MargemGeometrica(w, b, X, y):
    """Largura da faixa livre (2x a distância do ponto mais próximo ao hiperplano)."""
    return 2 * np.min(y * (X @ w + b)) / np.linalg.norm(w)


# ------------------------------------------------------------------
# Experimentos
# ------------------------------------------------------------------
def Comparar(dimensoes, margens, n_amostras=200):
    linhas = []
    for d in dimensoes:
        for m in margens:
            X_tr, X_te, y_tr, y_te = GerarDados(n_amostras, d, m, seed=d)
            svm = SVMDual().Fit(X_tr, y_tr)
            lr = LogisticRegression(C=1.0, max_iter=5000).fit(X_tr, y_tr)
            linhas.append({
                "d": d, "Margem real": m,
                "Acc SVM": accuracy_score(y_te, svm.Predict(X_te)),
                "Acc LogReg": accuracy_score(y_te, lr.predict(X_te)),
                "Margem SVM": round(svm.Margem(), 4),
                "Margem LogReg": round(MargemGeometrica(lr.coef_[0], lr.intercept_[0], X_tr, y_tr), 4),
                "Nº vetores suporte": len(svm.idx_suporte),
            })
    print("\n===== SVM Dual x Regressão Logística =====")
    print(pd.DataFrame(linhas).to_string(index=False))
    print("Obs.: a margem do SVM é sempre >= à da LogReg nos dados de treino, pois o SVM maximiza "
          "exatamente essa grandeza.\n"
          "      Margem LogReg negativa = a LogReg (regularizada, C=1) errou algum ponto de treino.")


def PlotarCaso2D(margem=1.0, n_amostras=100):
    X_tr, X_te, y_tr, y_te = GerarDados(n_amostras, 2, margem, seed=7)
    svm = SVMDual().Fit(X_tr, y_tr)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(X_tr, y_tr)

    print("\nAlphas dos vetores de suporte (caso 2D):", np.round(svm.alphas, 4))

    plt.figure(figsize=(7, 6))
    plt.scatter(X_tr[:, 0], X_tr[:, 1], c=y_tr, cmap="bwr", s=25, label="treino")
    plt.scatter(X_te[:, 0], X_te[:, 1], c=y_te, cmap="bwr", s=25, marker="x", label="teste")
    plt.scatter(svm.vetores_suporte[:, 0], svm.vetores_suporte[:, 1], s=160,
                facecolors="none", edgecolors="k", linewidths=1.5, label="vetores de suporte")

    xs = np.linspace(X_tr[:, 0].min() - 1, X_tr[:, 0].max() + 1, 200)

    def Reta(w, b, c=0):  # pontos onde w.x + b = c
        return (c - b - w[0] * xs) / w[1]

    plt.plot(xs, Reta(svm.w, svm.b), "k-", label="SVM dual")
    plt.plot(xs, Reta(svm.w, svm.b, 1), "k--", lw=0.8)
    plt.plot(xs, Reta(svm.w, svm.b, -1), "k--", lw=0.8)
    plt.plot(xs, Reta(lr.coef_[0], lr.intercept_[0]), "g-", label="Regressão Logística")
    plt.ylim(X_tr[:, 1].min() - 1, X_tr[:, 1].max() + 1)
    plt.title(f"SVM Dual (margem={svm.Margem():.3f}) x LogReg (d=2)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("svm_dual_2d.png", dpi=120)


if __name__ == "__main__":
    Comparar(dimensoes=[2, 5, 10, 50], margens=[0.1, 0.5, 1.0])
    PlotarCaso2D()
    plt.show()