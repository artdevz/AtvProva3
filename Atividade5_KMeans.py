# Atividade 5 - K-Means do zero (inicialização aleatória e K-Means++)
# Segmentação de clientes com o dataset Mall Customer Segmentation (Kaggle)
# Baixe o arquivo "Mall_Customers.csv" em:
#   https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
# e coloque-o na mesma pasta deste script.

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans as KMeansSklearn  # usado apenas para a comparação


# ------------------------------------------------------------------
# K-Means do zero
# ------------------------------------------------------------------
def InicializarAleatorio(X, k, rng):
    """Escolhe k pontos do dataset ao acaso como centroides iniciais."""
    return X[rng.choice(len(X), k, replace=False)].copy()


def InicializarKMeansPP(X, k, rng):
    """K-Means++: cada novo centroide é sorteado com probabilidade proporcional a D(x)^2."""
    centroides = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(DistanciasQuadradas(X, np.array(centroides)), axis=1)
        centroides.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centroides)


def DistanciasQuadradas(X, C):
    return np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)


def KMeansUmaVez(X, k, init, max_iter, tol, rng):
    centroides = InicializarKMeansPP(X, k, rng) if init == "k-means++" else InicializarAleatorio(X, k, rng)
    for it in range(max_iter):
        rotulos = np.argmin(DistanciasQuadradas(X, centroides), axis=1)
        novos = np.array([X[rotulos == j].mean(axis=0) if np.any(rotulos == j) else centroides[j]
                          for j in range(k)])
        deslocamento = np.sum((novos - centroides) ** 2)
        centroides = novos
        if deslocamento <= tol:
            break
    rotulos = np.argmin(DistanciasQuadradas(X, centroides), axis=1)
    inercia = np.sum((X - centroides[rotulos]) ** 2)
    return centroides, rotulos, inercia, it + 1


def KMeans(X, k, init="k-means++", n_init=10, max_iter=300, tol=1e-4, seed=42):
    """Roda n_init vezes e fica com a menor inércia (mesma lógica do sklearn).
    tol é relativo à variância dos dados, como no sklearn."""
    rng = np.random.default_rng(seed)
    tol_abs = tol * np.mean(np.var(X, axis=0))
    melhor = None
    for _ in range(n_init):
        res = KMeansUmaVez(X, k, init, max_iter, tol_abs, rng)
        if melhor is None or res[2] < melhor[2]:
            melhor = res
    return melhor  # centroides, rotulos, inercia, iteracoes


# ------------------------------------------------------------------
# Dados
# ------------------------------------------------------------------
def CarregarDados(caminho="Mall_Customers.csv"):
    df = pd.read_csv(caminho)
    # algumas versões do arquivo usam "Genre" no lugar de "Gender"
    df = df.rename(columns={"Genre": "Gender", "Annual Income (k$)": "Renda",
                            "Spending Score (1-100)": "Gasto", "Age": "Idade"})
    print(f"Registros: {len(df)} | nulos: {df.isnull().sum().sum()} | duplicados: {df.duplicated().sum()}")
    df = df.dropna().drop_duplicates()
    return df


def Padronizar(X):
    media = X.mean(axis=0)
    desvio = X.std(axis=0)
    return (X - media) / desvio, media, desvio


def PCA2D(X):
    """Projeção em 2 componentes (só para visualização)."""
    Xc = X - X.mean(axis=0)
    autovalores, autovetores = np.linalg.eigh(np.cov(Xc, rowvar=False))
    ordem = np.argsort(autovalores)[::-1][:2]
    return autovetores[:, ordem]


def EscolherKCotovelo(ks, inercias):
    """Ponto do cotovelo: maior distância até a reta que liga o primeiro ao último ponto."""
    # normaliza os dois eixos para [0, 1]; assim a reta liga (0, 1) a (1, 0)
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(inercias) - inercias[-1]) / (inercias[0] - inercias[-1])
    dists = np.abs(x + y - 1) / np.sqrt(2)
    return ks[int(np.argmax(dists))]


def DescreverPerfil(linha, medias_gerais):
    renda = "alta renda" if linha["Renda"] > medias_gerais["Renda"] * 1.15 else \
            "baixa renda" if linha["Renda"] < medias_gerais["Renda"] * 0.85 else "renda média"
    gasto = "alto gasto" if linha["Gasto"] > medias_gerais["Gasto"] * 1.15 else \
            "baixo gasto" if linha["Gasto"] < medias_gerais["Gasto"] * 0.85 else "gasto médio"
    idade = "jovens" if linha["Idade"] < 33 else "meia-idade" if linha["Idade"] < 48 else "mais velhos"
    return f"Clientes {idade}, {renda} e {gasto}"


SUGESTOES = {
    ("alta renda", "alto gasto"): "clientes VIP/fiéis de alto consumo -> programas de fidelidade e exclusividade",
    ("alta renda", "baixo gasto"): "potencial não explorado -> campanhas para converter em compradores",
    ("baixa renda", "alto gasto"): "compradores impulsivos -> promoções e parcelamento",
    ("baixa renda", "baixo gasto"): "clientes econômicos -> ofertas de preço baixo",
}


# ------------------------------------------------------------------
# Principal
# ------------------------------------------------------------------
if __name__ == "__main__":
    df = CarregarDados()
    atributos = ["Idade", "Renda", "Gasto"]
    X_original = df[atributos].values.astype(float)
    X, media, desvio = Padronizar(X_original)
    print("Média:", dict(zip(atributos, media.round(2).tolist())), "| Desvio:", dict(zip(atributos, desvio.round(2).tolist())))

    # ---------- Método do Cotovelo ----------
    ks = list(range(1, 11))
    inercias = [KMeans(X, k)[2] for k in ks]
    k_ideal = EscolherKCotovelo(ks, inercias)
    print(f"\nInércia por k: {dict(zip(ks, np.round(inercias, 2).tolist()))}")
    print(f"k sugerido pelo cotovelo: {k_ideal}")

    plt.figure(figsize=(6, 4))
    plt.plot(ks, inercias, "o-")
    plt.axvline(k_ideal, color="r", ls="--", label=f"k = {k_ideal}")
    plt.xlabel("k")
    plt.ylabel("Inércia (WCSS)")
    plt.title("Método do Cotovelo")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("kmeans_cotovelo.png", dpi=120)

    # ---------- Comparação: do zero x sklearn ----------
    linhas = []
    for init in ["random", "k-means++"]:
        t = time.time()
        c, r, inercia, its = KMeans(X, k_ideal, init=init, n_init=10, max_iter=300, tol=1e-4)
        linhas.append({"Implementação": "Do zero", "Inicialização": init, "Inércia (WCSS)": round(inercia, 4),
                       "Iterações": its, "Tempo (s)": round(time.time() - t, 4)})
        t = time.time()
        sk = KMeansSklearn(n_clusters=k_ideal, init=init, n_init=10, max_iter=300, tol=1e-4,
                           random_state=42).fit(X)
        linhas.append({"Implementação": "sklearn", "Inicialização": init, "Inércia (WCSS)": round(sk.inertia_, 4),
                       "Iterações": sk.n_iter_, "Tempo (s)": round(time.time() - t, 4)})
    print(f"\n===== K-Means do zero x sklearn (k={k_ideal}, n_init=10, max_iter=300, tol=1e-4) =====")
    print(pd.DataFrame(linhas).to_string(index=False))

    # ---------- Modelo final e visualização ----------
    centroides, rotulos, _, _ = KMeans(X, k_ideal, init="k-means++")
    componentes = PCA2D(X)
    X2 = (X - X.mean(axis=0)) @ componentes
    C2 = (centroides - X.mean(axis=0)) @ componentes

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(X2[:, 0], X2[:, 1], c=rotulos, cmap="tab10", s=25)
    axes[0].scatter(C2[:, 0], C2[:, 1], c="k", marker="X", s=200, label="centroides")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].set_title("Clusters projetados com PCA (Idade, Renda, Gasto)")
    axes[0].legend()
    # visão no espaço original Renda x Gasto (mais fácil de interpretar)
    centroides_orig = centroides * desvio + media
    axes[1].scatter(X_original[:, 1], X_original[:, 2], c=rotulos, cmap="tab10", s=25)
    axes[1].scatter(centroides_orig[:, 1], centroides_orig[:, 2], c="k", marker="X", s=200)
    axes[1].set_xlabel("Renda anual (k$)")
    axes[1].set_ylabel("Pontuação de gasto (1-100)")
    axes[1].set_title("Clusters: Renda x Gasto")
    fig.tight_layout()
    fig.savefig("kmeans_clusters.png", dpi=120)

    # ---------- Interpretação de negócio ----------
    df["Cluster"] = rotulos
    perfil = df.groupby("Cluster")[atributos].mean().round(1)
    perfil["Qtd"] = df["Cluster"].value_counts().sort_index()
    if "Gender" in df.columns:
        perfil["% Mulheres"] = (df.groupby("Cluster")["Gender"].apply(lambda g: (g == "Female").mean()) * 100).round(0)
    print("\n===== Perfil médio de cada cluster =====")
    print(perfil.to_string())

    medias_gerais = df[atributos].mean()
    print("\n===== Interpretação =====")
    for cl, linha in perfil.iterrows():
        desc = DescreverPerfil(linha, medias_gerais)
        dica = next((v for (r, g), v in SUGESTOES.items() if r in desc and g in desc), "público intermediário")
        print(f"Cluster {cl} ({int(linha['Qtd'])} clientes): {desc} -> {dica}")

    plt.show()