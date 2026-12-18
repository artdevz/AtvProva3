# Atividade 4 - SVM de Margem Suave (Soft-Margin) pela formulação DUAL com Kernels
# Kernels: Linear, Polinomial e RBF. Comparação com SVC (scikit-learn)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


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
# Kernels (mesmas fórmulas do sklearn)
# ------------------------------------------------------------------
def KernelLinear(A, B, **kw):
    return A @ B.T


def KernelPolinomial(A, B, gamma=1.0, grau=3, coef0=1.0, **kw):
    return (gamma * (A @ B.T) + coef0) ** grau


def KernelRBF(A, B, gamma=1.0, **kw):
    dist2 = np.sum(A ** 2, axis=1)[:, None] + np.sum(B ** 2, axis=1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * dist2)


KERNELS = {"linear": KernelLinear, "poly": KernelPolinomial, "rbf": KernelRBF}


# ------------------------------------------------------------------
# SVM soft-margin dual:
#   min 1/2 a'Pa - 1'a,  P_ij = y_i y_j K(x_i, x_j)
#   s.a. 0 <= a_i <= C   e   sum(a_i y_i) = 0
# ------------------------------------------------------------------
class SVMKernel:
    def __init__(self, C=1.0, kernel="rbf", gamma=1.0, grau=3, coef0=1.0):
        self.C = C
        self.kernel = kernel
        self.params = {"gamma": gamma, "grau": grau, "coef0": coef0}

    def K(self, A, B):
        return KERNELS[self.kernel](A, B, **self.params)

    def Fit(self, X, y):
        n = X.shape[0]
        y = y.astype(float)
        P = np.outer(y, y) * self.K(X, X) + 1e-8 * np.eye(n)
        q = -np.ones(n)
        limites = [(0, self.C)] * n                      # restrição de caixa 0 <= a_i <= C
        A = y.reshape(1, -1)                             # sum(a_i y_i) = 0
        b = np.zeros(1)
        alphas = ResolverQP(P, q, A=A, b=b, bounds=limites)

        tol = 1e-5 * self.C
        sv = alphas > tol
        self.alphas = alphas[sv]
        self.vetores_suporte = X[sv]
        self.y_sv = y[sv]
        # b calculado com os vetores "livres" (0 < a < C), que estão exatamente na margem
        livres = (alphas > tol) & (alphas < self.C - tol)
        if not np.any(livres):
            livres = sv
        f_sem_b = (self.alphas * self.y_sv) @ self.K(self.vetores_suporte, X[livres])
        self.b = np.mean(y[livres] - f_sem_b)
        return self

    def DecisionFunction(self, X):
        return (self.alphas * self.y_sv) @ self.K(self.vetores_suporte, X) + self.b

    def Predict(self, X):
        return np.where(self.DecisionFunction(X) >= 0, 1, -1)


# ------------------------------------------------------------------
# Utilidades
# ------------------------------------------------------------------
def PrepararDados(nome, n=300, seed=42):
    if nome == "Moons":
        X, y = make_moons(n_samples=n, noise=0.3, random_state=seed)
    else:
        X, y = make_circles(n_samples=n, noise=0.2, factor=0.5, random_state=seed)
    y = np.where(y == 1, 1, -1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    scaler = StandardScaler()
    return scaler.fit_transform(X_tr), scaler.transform(X_te), y_tr, y_te


def CriarSVC(C, kernel, gamma, grau, coef0):
    return SVC(C=C, kernel=kernel, gamma=gamma, degree=grau, coef0=coef0)


def Metricas(nome, y_true, y_pred, n_sv):
    return {"Modelo": nome,
            "Acurácia": round(accuracy_score(y_true, y_pred), 4),
            "Precisão": round(precision_score(y_true, y_pred), 4),
            "Recall": round(recall_score(y_true, y_pred), 4),
            "F1-Score": round(f1_score(y_true, y_pred), 4),
            "Nº vetores suporte": n_sv}


def PlotarRegiao(ax, decisao, X, y, vetores_suporte, titulo):
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 200),
                         np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 200))
    Z = decisao(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z > 0, alpha=0.25, cmap="bwr")
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=1)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="bwr", s=15)
    ax.scatter(vetores_suporte[:, 0], vetores_suporte[:, 1], s=70, facecolors="none",
               edgecolors="k", linewidths=0.8)
    ax.set_title(titulo, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


# ------------------------------------------------------------------
# Experimento 1: SVM do zero x SVC nos dois datasets e nos 3 kernels
# ------------------------------------------------------------------
def Comparar():
    configs = [("linear", dict(C=1.0, gamma=1.0, grau=3, coef0=1.0)),
               ("poly", dict(C=1.0, gamma=1.0, grau=3, coef0=1.0)),
               ("rbf", dict(C=1.0, gamma=1.0, grau=3, coef0=1.0))]
    for nome in ["Moons", "Circles"]:
        X_tr, X_te, y_tr, y_te = PrepararDados(nome)
        linhas = []
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for j, (kernel, p) in enumerate(configs):
            meu = SVMKernel(kernel=kernel, **p).Fit(X_tr, y_tr)
            sk = CriarSVC(p["C"], kernel, p["gamma"], p["grau"], p["coef0"]).fit(X_tr, y_tr)
            linhas.append({"Kernel": kernel, **Metricas("SVM do zero", y_te, meu.Predict(X_te),
                                                        len(meu.alphas))})
            linhas.append({"Kernel": kernel, **Metricas("sklearn SVC", y_te, sk.predict(X_te),
                                                        len(sk.support_))})
            PlotarRegiao(axes[0, j], meu.DecisionFunction, X_tr, y_tr, meu.vetores_suporte,
                         f"SVM do zero - {kernel}")
            PlotarRegiao(axes[1, j], sk.decision_function, X_tr, y_tr, sk.support_vectors_,
                         f"sklearn SVC - {kernel}")
        print(f"\n===== {nome} (C=1, gamma=1, grau=3, coef0=1) =====")
        print(pd.DataFrame(linhas).to_string(index=False))
        fig.suptitle(f"Regiões de decisão - {nome} (círculos = vetores de suporte)")
        fig.tight_layout()
        fig.savefig(f"svm_kernel_{nome.lower()}.png", dpi=110)


# ------------------------------------------------------------------
# Experimento 2: impacto de C e gamma (viés x variância) com kernel RBF
# ------------------------------------------------------------------
def AnalisarHiperparametros(nome="Moons"):
    X_tr, X_te, y_tr, y_te = PrepararDados(nome)
    valores_C = [0.1, 1, 100]
    valores_gamma = [0.1, 1, 10]
    linhas = []
    fig, axes = plt.subplots(3, 3, figsize=(12, 11))
    for i, C in enumerate(valores_C):
        for j, g in enumerate(valores_gamma):
            m = SVMKernel(C=C, kernel="rbf", gamma=g).Fit(X_tr, y_tr)
            acc_tr = accuracy_score(y_tr, m.Predict(X_tr))
            acc_te = accuracy_score(y_te, m.Predict(X_te))
            linhas.append({"C": C, "gamma": g, "Acc treino": round(acc_tr, 3),
                           "Acc teste": round(acc_te, 3), "Nº VS": len(m.alphas)})
            PlotarRegiao(axes[i, j], m.DecisionFunction, X_tr, y_tr, m.vetores_suporte,
                         f"C={C}, gamma={g} | treino={acc_tr:.2f} teste={acc_te:.2f}")
    print(f"\n===== Variação de C e gamma (RBF) - {nome} =====")
    print(pd.DataFrame(linhas).to_string(index=False))
    print("""
Análise viés x variância:
- C pequeno: margem larga, muitos vetores de suporte e fronteira suave -> tende a UNDERFITTING (alto viés).
- C grande: penaliza muito os erros de treino, fronteira se dobra para acertar cada ponto -> OVERFITTING.
- gamma pequeno: cada ponto influencia uma região ampla, fronteira quase linear -> underfitting.
- gamma grande: influência muito local, fronteira cheia de "ilhas" em volta dos pontos -> overfitting
  (acurácia de treino alta e de teste caindo).
- O melhor compromisso costuma estar nos valores intermediários (ex.: C=1, gamma=1).""")
    fig.suptitle(f"Impacto de C e gamma (RBF) - {nome}")
    fig.tight_layout()
    fig.savefig("svm_kernel_hiperparametros.png", dpi=110)


if __name__ == "__main__":
    Comparar()
    AnalisarHiperparametros()
    plt.show()