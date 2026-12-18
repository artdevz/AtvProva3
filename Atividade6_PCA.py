# Atividade 6 - PCA do zero (centralização -> covariância -> autovalores/autovetores -> projeção)
# Comparação com sklearn.decomposition.PCA no dataset Breast Cancer (30 atributos)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA as PCASklearn  # usado apenas para a comparação


# ------------------------------------------------------------------
# PCA do zero
# ------------------------------------------------------------------
class PCADoZero:
    def __init__(self, k):
        self.k = k

    def Fit(self, X):
        # 1) centralização
        self.media = X.mean(axis=0)
        Xc = X - self.media
        # 2) matriz de covariância (d x d)
        cov = np.cov(Xc, rowvar=False)
        # 3) autovalores e autovetores (eigh: matriz simétrica)
        autovalores, autovetores = np.linalg.eigh(cov)
        ordem = np.argsort(autovalores)[::-1]          # ordem decrescente
        autovalores, autovetores = autovalores[ordem], autovetores[:, ordem]
        self.todos_autovalores = autovalores
        self.componentes = autovetores[:, :self.k]     # d x k
        self.variancia_explicada = autovalores[:self.k]
        self.razao_variancia = autovalores[:self.k] / autovalores.sum()
        return self

    def Transform(self, X):
        # 4) projeção no novo subespaço
        return (X - self.media) @ self.componentes

    def Reconstruir(self, Z):
        return Z @ self.componentes.T + self.media


def ErroReconstrucao(X, X_rec):
    return np.mean((X - X_rec) ** 2)


if __name__ == "__main__":
    dados = load_breast_cancer()
    X = StandardScaler().fit_transform(dados.data)
    y = dados.target
    print(f"Dataset Breast Cancer: {X.shape[0]} amostras, {X.shape[1]} atributos (padronizados)")

    k = 10
    meu = PCADoZero(k).Fit(X)
    sk = PCASklearn(n_components=k).fit(X)

    X_rec_meu = meu.Reconstruir(meu.Transform(X))
    X_rec_sk = sk.inverse_transform(sk.transform(X))

    tabela = pd.DataFrame({
        "Componente": [f"PC{i + 1}" for i in range(k)],
        "Var. explicada (zero)": meu.razao_variancia.round(6),
        "Var. explicada (sklearn)": sk.explained_variance_ratio_.round(6),
        "Acumulada (zero)": np.cumsum(meu.razao_variancia).round(6),
        "Acumulada (sklearn)": np.cumsum(sk.explained_variance_ratio_).round(6),
    })
    print(f"\n===== PCA do zero x sklearn (k={k}) =====")
    print(tabela.to_string(index=False))
    print(f"\nErro de reconstrução (MSE) - do zero : {ErroReconstrucao(X, X_rec_meu):.8f}")
    print(f"Erro de reconstrução (MSE) - sklearn : {ErroReconstrucao(X, X_rec_sk):.8f}")
    # os autovetores podem vir com sinal trocado, por isso comparamos o valor absoluto
    print("Componentes iguais (a menos do sinal)?",
          np.allclose(np.abs(meu.componentes), np.abs(sk.components_.T), atol=1e-6))

    # ---------- Quantos componentes para 90% da variância ----------
    completo = PCADoZero(X.shape[1]).Fit(X)
    acumulada = np.cumsum(completo.razao_variancia)
    k90 = int(np.argmax(acumulada >= 0.90)) + 1
    print(f"\nMínimo de componentes para reter >= 90% da variância: {k90} "
          f"({acumulada[k90 - 1] * 100:.2f}%)")

    # erro de reconstrução para diferentes k
    print("\nErro de reconstrução por k:")
    for kk in [1, 2, 5, k90, 15, 20, 30]:
        p = PCADoZero(kk).Fit(X)
        print(f"  k={kk:2d}: MSE = {ErroReconstrucao(X, p.Reconstruir(p.Transform(X))):.6f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ks = np.arange(1, len(acumulada) + 1)
    axes[0].bar(ks, completo.razao_variancia, alpha=0.5, label="individual")
    axes[0].step(ks, acumulada, where="mid", color="C1", label="acumulada")
    axes[0].axhline(0.90, color="r", ls="--", label="90%")
    axes[0].axvline(k90, color="g", ls="--", label=f"k = {k90}")
    axes[0].set_xlabel("Número de componentes")
    axes[0].set_ylabel("Variância explicada")
    axes[0].set_title("Variância explicada acumulada")
    axes[0].legend()

    # ---------- Projeção 2D (PC1 x PC2) ----------
    Z = PCADoZero(2).Fit(X).Transform(X)
    for classe, cor in zip([0, 1], ["tab:red", "tab:blue"]):
        axes[1].scatter(Z[y == classe, 0], Z[y == classe, 1], c=cor, s=15, alpha=0.7,
                        label=dados.target_names[classe])
    axes[1].set_xlabel(f"PC1 ({completo.razao_variancia[0] * 100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({completo.razao_variancia[1] * 100:.1f}%)")
    axes[1].set_title("Projeção nas duas primeiras componentes")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("pca_resultados.png", dpi=120)
    plt.show()