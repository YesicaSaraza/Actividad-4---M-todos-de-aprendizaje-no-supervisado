import argparse
import json
from pathlib import Path
 

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, set_link_color_palette
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "viajes_transmilenio.csv"
MODELOS = RAIZ / "modelos"
RESULTADOS = RAIZ / "resultados"
SEMILLA = 42
K_ELEGIDO = 5

# Variables que se usan para agrupar. La columna "retraso" NO se usa:
# solo sirve al final para comprobar si los grupos tienen sentido.
VARIABLES = ["es_hora_pico", "es_fin_de_semana_o_festivo", "lluvia_mm",
             "hay_evento_via", "diferencia_min", "tiempo_real_min"]

COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
           "#008a17", "#6a4ce2", "#ec4647"]
TEXTO, TEXTO_2 = "#191919", "#666666"
NOTA = "Datos sintéticos (generar_dataset.py, semilla 42)"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXTO,
                     "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
                     "axes.spines.top": False, "axes.spines.right": False})


def preparar_variables(df):
    """Toma el dataset de viajes y deja solo las 6 variables para agrupar."""
    return pd.DataFrame({
        "es_hora_pico": df["es_hora_pico"].astype(int),
        "es_fin_de_semana_o_festivo": (df["es_fin_de_semana"].astype(bool) |
                                       df["es_festivo"].astype(bool)).astype(int),
        "lluvia_mm": df["lluvia_mm"].astype(float),
        "hay_evento_via": (df["evento_via"] != "ninguno").astype(int),
        "diferencia_min": df["diferencia_min"].astype(float),
        "tiempo_real_min": df["tiempo_real_min"].astype(float),
    })[VARIABLES]


def nombrar_grupos(perfil):
    """Pone un nombre fácil de entender a cada grupo según su promedio."""
    nombres = {}
    for g, fila in perfil.iterrows():
        if fila["hay_evento_via"] > 0.5:
            nombre = "Con evento en la vía"
        elif fila["lluvia_mm"] > 10:
            nombre = "Con lluvia fuerte"
        elif fila["es_hora_pico"] > 0.5:
            nombre = "Hora pico sin novedades"
        elif fila["es_fin_de_semana_o_festivo"] > 0.5:
            nombre = "Fin de semana o festivo"
        else:
            nombre = "Día hábil fuera de hora pico"
        nombres[g] = nombre
    # Si dos grupos quedan con el mismo nombre se numeran
    vistos = {}
    for g in sorted(nombres):
        n = nombres[g]
        vistos[n] = vistos.get(n, 0) + 1
        if list(nombres.values()).count(n) > 1:
            nombres[g] = f"{n} ({vistos[n]})"
    return nombres


def evaluar_k(Z, rango=range(2, 9)):
    """Inercia (método del codo) y coeficiente de silueta para cada k."""
    filas = []
    for k in rango:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(Z)
        filas.append({"k": k, "inercia": round(float(km.inertia_), 1),
                      "silueta": round(float(silhouette_score(Z, km.labels_)), 4)})
    return pd.DataFrame(filas)


def figura_codo_silueta(tabla, k_elegido):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    a1.plot(tabla["k"], tabla["inercia"], color=COLORES[0], lw=2, marker="o", ms=6)
    a1.set_title("Método del codo", fontsize=10)
    a1.set_xlabel("Número de grupos (k)")
    a1.set_ylabel("Inercia (distancia dentro de los grupos)")
    a2.plot(tabla["k"], tabla["silueta"], color=COLORES[1], lw=2, marker="o", ms=6)
    a2.set_title("Coeficiente de silueta (más alto = grupos más separados)", fontsize=10)
    a2.set_xlabel("Número de grupos (k)")
    a2.set_ylabel("Silueta promedio")
    for a in (a1, a2):
        a.axvline(k_elegido, color="#999999", ls="--", lw=1)
        a.grid(color="#eeeeee")
        a.set_xticks(tabla["k"])
    a1.text(k_elegido + 0.1, a1.get_ylim()[1] * 0.95, f"k = {k_elegido}", color=TEXTO_2, fontsize=8)
    fig.text(0.01, 0.01, NOTA, fontsize=7, color=TEXTO_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(RESULTADOS / "codo_y_silueta.png", dpi=200)
    plt.close(fig)


def figura_mapa_grupos(Z, etiquetas, nombres):
    """Proyecta los viajes en 2 dimensiones (PCA) y los colorea por grupo."""
    pca = PCA(n_components=2, random_state=SEMILLA)
    P = pca.fit_transform(Z)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for g in sorted(nombres):
        m = etiquetas == g
        ax.scatter(P[m, 0], P[m, 1], s=9, color=COLORES[g % len(COLORES)], alpha=0.55,
                   edgecolors="none", label=f"{nombres[g]} ({m.sum()})")
    ax.set_xlabel(f"Componente 1 ({pca.explained_variance_ratio_[0]:.0%} de la información)")
    ax.set_ylabel(f"Componente 2 ({pca.explained_variance_ratio_[1]:.0%} de la información)")
    ax.set_title("Grupos de viajes encontrados por K-means", fontsize=10)
    ax.legend(frameon=False, fontsize=8, markerscale=2.5, loc="best")
    ax.grid(color="#eeeeee")
    fig.text(0.01, 0.01, NOTA, fontsize=7, color=TEXTO_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(RESULTADOS / "mapa_de_grupos.png", dpi=200)
    plt.close(fig)
    return [round(float(v), 4) for v in pca.explained_variance_ratio_]


def figura_retraso(perfil, nombres):
    orden = perfil.sort_values("porcentaje_retraso")
    etiquetas = [nombres[g] for g in orden.index]
    valores = orden["porcentaje_retraso"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(etiquetas, valores, color=[COLORES[g % len(COLORES)] for g in orden.index], height=0.6)
    for i, v in enumerate(valores):
        ax.text(v + 1, i, f"{v:.0f} %", va="center", fontsize=9, color=TEXTO)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Viajes que llegaron con más de 10 min de retraso (%)")
    ax.set_title("Retrasos en cada grupo (el retraso no se usó para agrupar)", fontsize=10)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, NOTA, fontsize=7, color=TEXTO_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(RESULTADOS / "retraso_por_grupo.png", dpi=200)
    plt.close(fig)


def figura_dendrograma(Z, k, n_muestra=300):
    rng = np.random.default_rng(SEMILLA)
    idx = rng.choice(len(Z), size=n_muestra, replace=False)
    enlaces = linkage(Z[idx], method="ward")
    # Línea de corte que deja k grupos: entre la unión k-1 y la k contando desde arriba
    corte = (enlaces[-(k - 1), 2] + enlaces[-k, 2]) / 2
    set_link_color_palette(COLORES[:k])
    fig, ax = plt.subplots(figsize=(9, 4))
    dendrogram(enlaces, ax=ax, no_labels=True, color_threshold=corte,
               above_threshold_color="#888888")
    ax.axhline(corte, color="#555555", ls="--", lw=1)
    ax.text(ax.get_xlim()[1], corte, f"  corte en {k} grupos", va="bottom", ha="right",
            fontsize=8, color=TEXTO_2)
    ax.set_title(f"Dendrograma del agrupamiento jerárquico (muestra de {n_muestra} viajes)", fontsize=10)
    ax.set_ylabel("Distancia al unir grupos")
    ax.set_xlabel("Viajes")
    fig.text(0.01, 0.01, NOTA, fontsize=7, color=TEXTO_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(RESULTADOS / "dendrograma.png", dpi=200)
    plt.close(fig)


def main(k=K_ELEGIDO):
    MODELOS.mkdir(exist_ok=True)
    RESULTADOS.mkdir(exist_ok=True)
    df = pd.read_csv(DATOS)
    X = preparar_variables(df)

    # 1. Escalar: lluvia (mm) y tiempo (min) tienen escalas muy distintas
    escalador = StandardScaler().fit(X)
    Z = escalador.transform(X)
    print(f"Viajes: {len(df)} | Variables usadas para agrupar: {len(VARIABLES)}")

    # 2. ¿Cuántos grupos? Método del codo y silueta
    tabla_k = evaluar_k(Z)
    tabla_k.to_csv(RESULTADOS / "evaluacion_k.csv", index=False)
    print("\nEvaluación del número de grupos:")
    print(tabla_k.to_string(index=False))
    figura_codo_silueta(tabla_k, k)

    # 3. K-means con el k elegido
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(Z)
    etiquetas = kmeans.labels_
    silueta = float(silhouette_score(Z, etiquetas))
    print(f"\nK-means con k = {k}: silueta = {silueta:.3f}")

    # 4. Perfil de cada grupo (en unidades originales) y nombres
    d = X.copy()
    d["grupo"] = etiquetas
    perfil = d.groupby("grupo")[VARIABLES].mean()
    perfil.insert(0, "viajes", d.groupby("grupo").size())
    perfil["porcentaje_retraso"] = df.groupby(etiquetas)["retraso"].mean() * 100
    perfil["ruta_mas_usada"] = df.groupby(etiquetas)["opcion_ruta"].agg(lambda s: s.mode()[0])
    nombres = nombrar_grupos(perfil)
    perfil.insert(0, "nombre", [nombres[g] for g in perfil.index])
    tabla = perfil.round(2)
    tabla.to_csv(RESULTADOS / "resumen_grupos.csv", index_label="grupo")
    print("\nResumen de los grupos:")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tabla.drop(columns=["ruta_mas_usada"]).to_string())

    # 5. Comparación con el agrupamiento jerárquico (Ward)
    jerarquico = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z)
    coincidencia = float(adjusted_rand_score(etiquetas, jerarquico.labels_))
    print(f"\nCoincidencia K-means vs. jerárquico (índice Rand ajustado): {coincidencia:.3f}")

    # 6. Figuras y archivos
    varianza = figura_mapa_grupos(Z, etiquetas, nombres)
    figura_retraso(perfil, nombres)
    figura_dendrograma(Z, k)

    salida = df.copy()
    salida["grupo"] = etiquetas
    salida["nombre_grupo"] = salida["grupo"].map(nombres)
    salida.to_csv(RESULTADOS / "viajes_con_grupo.csv", index=False)

    joblib.dump(kmeans, MODELOS / "kmeans.joblib")
    joblib.dump(escalador, MODELOS / "escalador.joblib")
    (MODELOS / "grupos.json").write_text(json.dumps(
        {"variables": VARIABLES, "nombres": {str(g): n for g, n in nombres.items()}},
        indent=2, ensure_ascii=False), encoding="utf-8")

    metricas = {
        "n_viajes": int(len(df)),
        "variables": VARIABLES,
        "k_elegido": int(k),
        "silueta": round(silueta, 4),
        "evaluacion_k": tabla_k.to_dict(orient="records"),
        "coincidencia_jerarquico_ari": round(coincidencia, 4),
        "varianza_explicada_pca": varianza,
        "grupos": {nombres[g]: {"viajes": int(perfil.loc[g, "viajes"]),
                                "porcentaje_retraso": round(float(perfil.loc[g, "porcentaje_retraso"]), 1),
                                "tiempo_real_promedio_min": round(float(perfil.loc[g, "tiempo_real_min"]), 1),
                                "diferencia_promedio_min": round(float(perfil.loc[g, "diferencia_min"]), 1)}
                   for g in perfil.index},
    }
    (RESULTADOS / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print("\nModelos en modelos/ y resultados en resultados/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Agrupa los viajes con K-means.")
    p.add_argument("--k", type=int, default=K_ELEGIDO, help="número de grupos (por defecto 5)")
    main(p.parse_args().k)

