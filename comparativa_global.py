import sys
sys.path = [p for p in sys.path if "opt/ros" not in p]
# ==============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ── Helpers para gráficas con desviación estándar real (columnas '_std') ─────
def barplot_con_std(ax, df, x_col, y_col, hue_col, colores, capsize=4, width=0.8):

    x_vals = sorted(df[x_col].unique())
    hue_vals = sorted(df[hue_col].unique())
    n_hue = len(hue_vals)
    bar_width = width / max(n_hue, 1)

    std_col = f"{y_col}_std"
    tiene_std = std_col in df.columns

    for i, hv in enumerate(hue_vals):
        sub_raw = df[df[hue_col] == hv]

        conteo = sub_raw[x_col].value_counts()
        duplicados = conteo[conteo > 1]
        if not duplicados.empty:
            print(f"  ⚠️  '{hv}': valores duplicados de '{x_col}' "
                  f"{list(duplicados.index)} — se promedian automáticamente.")

        agg_dict = {y_col: "mean"}
        if tiene_std:
            agg_dict[std_col] = "mean"
        sub = sub_raw.groupby(x_col).agg(agg_dict).reindex(x_vals)

        alturas = sub[y_col].to_numpy(dtype=float)
        errores = sub[std_col].to_numpy(dtype=float) if tiene_std else None
        color = colores.get(hv, None)

        posiciones = np.arange(len(x_vals)) - width / 2 + bar_width * (i + 0.5)
        ax.bar(
            posiciones, alturas, width=bar_width,
            yerr=errores, capsize=capsize if tiene_std else 0,
            color=color, edgecolor="black", linewidth=0.5,
            label=str(hv),
            error_kw={"elinewidth": 1.2, "ecolor": "black"} if tiene_std else {}
        )

    ax.set_xticks(np.arange(len(x_vals)))
    ax.set_xticklabels([str(v) for v in x_vals])
    ax.legend(title=hue_col)
    return ax


def lineplot_estilo_con_std(ax, df, x_col, y_col, hue_col, style_col, colores,
                             capsize=4):
    """
    Reproduce un sns.lineplot con hue + style, añadiendo barras de error
    verticales (yerr) tomadas de la columna '{y_col}_std' si existe.
    """
    marker_ciclo = ['o', 's', '^', 'D', 'v', 'P']
    linestyle_ciclo = ['-', '--', '-.', ':']

    style_vals = sorted(df[style_col].unique())
    estilos = {
        sv: (marker_ciclo[i % len(marker_ciclo)], linestyle_ciclo[i % len(linestyle_ciclo)])
        for i, sv in enumerate(style_vals)
    }

    hue_vals = sorted(df[hue_col].unique())
    std_col = f"{y_col}_std"
    tiene_std = std_col in df.columns

    for hv in hue_vals:
        color = colores.get(hv, None)
        for sv in style_vals:
            sub = df[(df[hue_col] == hv) & (df[style_col] == sv)].sort_values(x_col)
            if sub.empty:
                continue
            marker, linestyle = estilos[sv]
            yerr = sub[std_col].to_numpy(dtype=float) if tiene_std else None
            ax.errorbar(
                sub[x_col], sub[y_col], yerr=yerr,
                marker=marker, linestyle=linestyle, linewidth=2.5, markersize=9,
                capsize=capsize if tiene_std else 0,
                color=color, elinewidth=1.2, label=f"{hv} — {sv}"
            )

    ax.legend(fontsize=8)
    return ax


def generar_comparativa_global():
    ruta_raiz = os.path.dirname(os.path.abspath(__file__))
    ruta_csv_unity = os.path.join(ruta_raiz, "matriz_benchmarks_v1.csv")
    ruta_csv_python = os.path.join(ruta_raiz, "matriz_benchmarks_python.csv")
    
    ruta_graficos = os.path.join(ruta_raiz, "graficos_comparativa_global")
    os.makedirs(ruta_graficos, exist_ok=True)
    
    # 1. Cargar y verificar datos
    dfs = []
    if os.path.exists(ruta_csv_python):
        dfs.append(pd.read_csv(ruta_csv_python))
    if os.path.exists(ruta_csv_unity):
        df_u = pd.read_csv(ruta_csv_unity)

        # Normalizar nombre de columna
        df_u = df_u.rename(columns={"Pasos_Objetivos": "Pasos_Objetivo"})

        # Convertir recompensa por paso -> recompensa por episodio
        df_u["reward_mean"] = (
            pd.to_numeric(df_u["reward_mean"], errors="coerce") *
            pd.to_numeric(df_u["episode_length"], errors="coerce")
        )

        dfs.append(df_u)
    if not dfs:
        print(" No se ha encontrado ningún archivo CSV para analizar.")
        return

    # 2. Fusionar y limpiar la super-matriz
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["Entornos_Paralelos"] != "Desconocido"]
    df["Entornos_Paralelos"] = pd.to_numeric(df["Entornos_Paralelos"])
    df["Pasos_Objetivo"] = pd.to_numeric(df["Pasos_Objetivo"])
    
    df["Simulador"] = df["Simulador"].replace({
        "mujoco": "MuJoCo", 
        "pybullet": "PyBullet",
        "Unity ML-Agents": "Unity 3D"
    })
    
    df["v_lineal_mean"] = df["v_lineal_mean"].abs()
    
    # 3. DATOS PARA LÍNEAS:
    min_envs = df["Entornos_Paralelos"].min()
    max_envs = df["Entornos_Paralelos"].max()
    
    df_extremos = df[df["Entornos_Paralelos"].isin([min_envs,8, max_envs])].copy()
    df_extremos["Entornos_Paralelos_Cat"] = df_extremos["Entornos_Paralelos"].astype(str) + " env(s)"

    print(f"🔄 Generando comparativa híbrida: Barras tipo viga para Throughput y Líneas de evolución temporal...")

    sns.set_theme(style="whitegrid")
    colores_motores = {"Unity 3D": "#2ca02c", "MuJoCo": "#d62728", "PyBullet": "#1f77b4"}

    # =========================================================
    # DASHBOARD GLOBAL
    # =========================================================
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle(f"Comparativa Estricta de Simuladores", fontsize=20, fontweight='bold', y=0.96)

    # 1. Throughput 

    df_barras = df[df["Pasos_Objetivo"] == 5000000]
    sns.barplot(
        data=df_barras, 
        x="Entornos_Paralelos", 
        y="steps_per_sec", 
        hue="Simulador", 
        ax=axes[0, 0], 
        palette=colores_motores, 
        errorbar=("pi", 100), 
        capsize=0.1          
    )
    axes[0, 0].set_title("Escalabilidad de Rendimiento con Varianza por Pasos", fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel("Entornos en Paralelo", fontsize=12)
    axes[0, 0].set_ylabel("Pasos por Segundo (Steps/s)", fontsize=12)

    # 2. Tiempo Total de Entrenamiento 
    sns.lineplot(data=df_extremos, x="Pasos_Objetivo", y="train_time_sec", hue="Simulador", style="Entornos_Paralelos_Cat", markers=True, dashes=True, linewidth=2.5, markersize=9, ax=axes[0, 1], palette=colores_motores)
    axes[0, 1].set_title(f"Coste Temporal Absoluto: {min_envs} vs {max_envs} entornos", fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel("Pasos Totales de Entrenamiento", fontsize=12)
    axes[0, 1].set_ylabel("Tiempo Total (Segundos)", fontsize=12)

    # 3. Curva de Aprendizaje (Recompensa) 
    sns.lineplot(data=df_extremos, x="Pasos_Objetivo", y="reward_mean", hue="Simulador", style="Entornos_Paralelos_Cat", markers=True, dashes=True, linewidth=2.5, markersize=9, ax=axes[1, 0], palette=colores_motores)
    axes[1, 0].set_title(f"Curvas de Aprendizaje: {min_envs} vs {max_envs} entornos", fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel("Pasos Totales de Entrenamiento", fontsize=12)
    axes[1, 0].set_ylabel("Recompensa Media Obtenida", fontsize=12)

    # 4. Dinámica Física (Velocidad Lineal) 
    sns.lineplot(data=df_extremos, x="Pasos_Objetivo", y="v_lineal_mean", hue="Simulador", style="Entornos_Paralelos_Cat", markers=True, dashes=True, linewidth=2.5, markersize=9, ax=axes[1, 1], palette=colores_motores)
    axes[1, 1].set_title(f"Velocidad de los agentes: {min_envs} vs {max_envs} entornos", fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel("Pasos Totales de Entrenamiento", fontsize=12)
    axes[1, 1].set_ylabel("Velocidad Lineal Absoluta |v| (m/s)", fontsize=12)

    plt.tight_layout()
    plt.subplots_adjust(top=0.91)
    
    ruta_dashboard = os.path.join(ruta_graficos, "0_dashboard_global_definitivo.png")
    plt.savefig(ruta_dashboard, dpi=300, bbox_inches='tight')
    plt.close()

    # =========================================================
    # GRÁFICOS INDIVIDUALES
    # =========================================================
    
    # 1. Individual: Throughput 
    plt.figure(figsize=(10, 6))
    ax_thr = plt.gca()
    barplot_con_std(ax_thr, df_barras, x_col="Entornos_Paralelos", y_col="steps_per_sec",
                     hue_col="Simulador", colores=colores_motores)
    plt.title("Escalabilidad Computacional (media ± desviación estándar)", fontsize=15, fontweight='bold')
    plt.xlabel("Número de Entornos en Paralelo", fontsize=12)
    plt.ylabel("Pasos por Segundo (Steps/s)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(ruta_graficos, "1_comparativa_throughput.png"), dpi=300)
    plt.close()

    # 2. Individual: Tiempo de Entrenamiento (con desviación estándar real por punto)
    plt.figure(figsize=(10, 6))
    ax_tiempo = plt.gca()
    lineplot_estilo_con_std(ax_tiempo, df_extremos, x_col="Pasos_Objetivo", y_col="train_time_sec",
                             hue_col="Simulador", style_col="Entornos_Paralelos_Cat",
                             colores=colores_motores)
    plt.title(f"Coste Temporal Absoluto ({min_envs} vs {max_envs} envs) — media ± std", fontsize=15, fontweight='bold')
    plt.xlabel("Pasos Totales de Entrenamiento", fontsize=12)
    plt.ylabel("Tiempo Total (Segundos)", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(ruta_graficos, "2_comparativa_tiempos.png"), dpi=300)
    plt.close()

    metricas = [
        ("reward_mean", "3_comparativa_convergencia.png", f"Curvas de Aprendizaje ({min_envs} vs {max_envs} envs)", "Recompensa Obtenida"),
        ("v_lineal_mean", "4_comparativa_velocidad.png", f"Consistencia Físico-Cinemática ({min_envs} vs {max_envs} envs)", "Velocidad Lineal Absoluta |v| (m/s)")
    ]

    for y_col, filename, title, ylabel in metricas:
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df_extremos, x="Pasos_Objetivo", y=y_col, hue="Simulador", style="Entornos_Paralelos_Cat", markers=True, dashes=True, linewidth=2.5, markersize=9, palette=colores_motores)
        plt.title(title, fontsize=15, fontweight='bold')
        plt.xlabel("Pasos Totales de Entrenamiento", fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos, filename), dpi=300)
        plt.close()

    print(" ¡Comparativa finalizada con éxito!")
    print(f" Revisar la carpeta: {ruta_graficos}")

if __name__ == "__main__":
    generar_comparativa_global()