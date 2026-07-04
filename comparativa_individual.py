
import sys
sys.path = [p for p in sys.path if "opt/ros" not in p]

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ── Helpers para gráficas con barras de error (desviación estándar) ──────────
def barplot_con_error(df, x, y, hue, ax=None, palette="Blues_d",
                       capsize=4, width=0.8, legend_title=None):

    if ax is None:
        ax = plt.gca()

    x_vals = sorted(df[x].unique())
    hue_vals = sorted(df[hue].unique())
    n_hue = len(hue_vals)
    bar_width = width / max(n_hue, 1)
    colores = sns.color_palette(palette, n_hue)

    std_col = f"{y}_std"
    tiene_std = std_col in df.columns

    for i, hv in enumerate(hue_vals):
        sub = df[df[hue] == hv].set_index(x).reindex(x_vals)
        alturas = sub[y].to_numpy(dtype=float)
        errores = sub[std_col].to_numpy(dtype=float) if tiene_std else None

        posiciones = np.arange(len(x_vals)) - width / 2 + bar_width * (i + 0.5)
        ax.bar(
            posiciones, alturas, width=bar_width,
            yerr=errores, capsize=capsize if tiene_std else 0,
            color=colores[i], edgecolor="black", linewidth=0.5,
            label=str(hv),
            error_kw={"elinewidth": 1.2, "ecolor": "black"} if tiene_std else {}
        )

    ax.set_xticks(np.arange(len(x_vals)))
    ax.set_xticklabels([str(v) for v in x_vals])
    ax.legend(title=legend_title or hue)
    return ax


def lineplot_con_error(df, x, y, hue, ax=None, palette="flare",
                        marker="o", linewidth=2.5, markersize=8,
                        capsize=4, legend_title=None):

    if ax is None:
        ax = plt.gca()

    hue_vals = sorted(df[hue].unique())
    colores = sns.color_palette(palette, len(hue_vals))

    std_col = f"{y}_std"
    tiene_std = std_col in df.columns

    for i, hv in enumerate(hue_vals):
        sub = df[df[hue] == hv].sort_values(x)
        yerr = sub[std_col].to_numpy(dtype=float) if tiene_std else None
        ax.errorbar(
            sub[x], sub[y], yerr=yerr,
            marker=marker, linewidth=linewidth, markersize=markersize,
            capsize=capsize if tiene_std else 0,
            color=colores[i], label=str(hv), elinewidth=1.2
        )

    ax.legend(title=legend_title or hue)
    return ax


def scatter_con_error(df, x, y, hue, ax=None, palette="turbo",
                       s=120, alpha=0.85, capsize=4, legend_title=None):

    if ax is None:
        ax = plt.gca()

    hue_vals = sorted(df[hue].unique())
    colores = sns.color_palette(palette, len(hue_vals))

    xstd_col = f"{x}_std"
    ystd_col = f"{y}_std"
    tiene_xstd = xstd_col in df.columns
    tiene_ystd = ystd_col in df.columns

    for i, hv in enumerate(hue_vals):
        sub = df[df[hue] == hv]
        xerr = sub[xstd_col].to_numpy(dtype=float) if tiene_xstd else None
        yerr = sub[ystd_col].to_numpy(dtype=float) if tiene_ystd else None
        ax.errorbar(
            sub[x], sub[y], xerr=xerr, yerr=yerr,
            fmt="o", markersize=np.sqrt(s), alpha=alpha,
            capsize=capsize if (tiene_xstd or tiene_ystd) else 0,
            color=colores[i], label=str(hv), elinewidth=1.0, linestyle="none"
        )

    ax.legend(title=legend_title or hue)
    return ax


def generar_analisis_individuales():
    ruta_raiz = os.path.dirname(os.path.abspath(__file__))
    ruta_csv = os.path.join(ruta_raiz, "matriz_benchmarks_python.csv")

    if not os.path.exists(ruta_csv):
        print(f" No se encontró el archivo {ruta_csv}.")
        return

    # 1. Cargar y limpiar datos
    df = pd.read_csv(ruta_csv)
    df["Entornos_Paralelos"] = pd.to_numeric(df["Entornos_Paralelos"])
    df["Pasos_Objetivo"] = pd.to_numeric(df["Pasos_Objetivo"])

    # ── MÉTRICA EXTRA: RECOMPENSA POR SEGUNDO ──
    df["reward_per_sec"] = df["reward_mean"] / df["train_time_sec"]

    if "reward_mean_std" in df.columns:
        print(" Columnas de desviación estándar detectadas: se dibujarán barras de error.")
 

    # Detectar qué simuladores existen
    simuladores_disponibles = df["Simulador"].unique()
    print(f" Generando comparativas INDIVIDUALES para: {simuladores_disponibles}")

    sns.set_theme(style="whitegrid", palette="viridis")

    # 2. Bucle para generar los gráficos por cada simulador por separado
    for simulador in simuladores_disponibles:
        df_sim = df[df["Simulador"] == simulador].copy()
        df_sim = df_sim.sort_values(by=["Pasos_Objetivo", "Entornos_Paralelos"])

        # Crear la carpeta específica
        nombre_sim_limpio = str(simulador).lower()
        ruta_graficos_sim = os.path.join(ruta_raiz, f"graficos_{nombre_sim_limpio}")
        os.makedirs(ruta_graficos_sim, exist_ok=True)

        print(f"\n Procesando {simulador.upper()}...")

        # =========================================================
        # PARTE 1: DASHBOARD DEL SIMULADOR
        # =========================================================
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f"Análisis de Escalabilidad Interna: {simulador.capitalize()}", fontsize=20, fontweight='bold', y=0.95)

        # Gráfico 1: Eficiencia de Máquina (Throughput)
        barplot_con_error(df_sim, x="Entornos_Paralelos", y="steps_per_sec", hue="Pasos_Objetivo",
                           ax=axes[0, 0], palette="Blues_d", legend_title="Pasos Totales")
        axes[0, 0].set_title("Eficiencia Computacional Bruta (Throughput)", fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel("Número de Entornos en Paralelo", fontsize=12)
        axes[0, 0].set_ylabel("Pasos por Segundo (Steps/s)", fontsize=12)

        # Gráfico 2: Convergencia (Líneas)
        lineplot_con_error(df_sim, x="Entornos_Paralelos", y="reward_mean", hue="Pasos_Objetivo",
                            ax=axes[0, 1], palette="flare", legend_title="Pasos Totales")
        axes[0, 1].set_title("Convergencia del Agente", fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel("Número de Entornos en Paralelo", fontsize=12)
        axes[0, 1].set_ylabel("Recompensa Media por Episodio", fontsize=12)

        # Gráfico 3: Coste Temporal Absoluto (Heatmap) — anotado con media ± std
        try:
            matriz_tiempo = df_sim.pivot(index="Pasos_Objetivo", columns="Entornos_Paralelos", values="train_time_sec")
            if "train_time_sec_std" in df_sim.columns:
                matriz_std = df_sim.pivot(index="Pasos_Objetivo", columns="Entornos_Paralelos", values="train_time_sec_std")
                anotaciones = matriz_tiempo.copy().astype(object)
                for r in matriz_tiempo.index:
                    for c in matriz_tiempo.columns:
                        anotaciones.loc[r, c] = f"{matriz_tiempo.loc[r, c]:.1f}\n±{matriz_std.loc[r, c]:.1f}"
                sns.heatmap(matriz_tiempo, annot=anotaciones, fmt="", cmap="YlOrRd", ax=axes[1, 0], cbar_kws={'label': 'Segundos totales'})
            else:
                sns.heatmap(matriz_tiempo, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[1, 0], cbar_kws={'label': 'Segundos totales'})
            axes[1, 0].set_title("Matriz de Tiempo Total de Entrenamiento (media ± std)", fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel("Entornos en Paralelo", fontsize=12)
            axes[1, 0].set_ylabel("Pasos Totales Simulados", fontsize=12)
        except Exception as e:
            print(f"   No se pudo generar el heatmap: {e}")

        # Gráfico 4: Rendimiento Final del Agente (Recompensa Neta en Barras)
        barplot_con_error(df_sim, x="Entornos_Paralelos", y="reward_mean", hue="Pasos_Objetivo",
                           ax=axes[1, 1], palette="Blues_d", legend_title="Pasos Totales")
        axes[1, 1].set_title("Eficacia del Aprendizaje (Recompensa Neta Final)", fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel("Número de Entornos en Paralelo", fontsize=12)
        axes[1, 1].set_ylabel("Recompensa Media por Episodio", fontsize=12)

        plt.tight_layout()
        plt.subplots_adjust(top=0.90)

        ruta_dashboard = os.path.join(ruta_graficos_sim, f"0_dashboard_{nombre_sim_limpio}.png")
        plt.savefig(ruta_dashboard, dpi=300, bbox_inches='tight')
        plt.close()

        # =========================================================
        # PARTE 2: GRÁFICOS INDIVIDUALES DEL SIMULADOR
        # =========================================================

        # 1. Individual: Eficiencia Bruta
        plt.figure(figsize=(8, 6))
        barplot_con_error(df_sim, x="Entornos_Paralelos", y="steps_per_sec", hue="Pasos_Objetivo",
                           palette="Blues_d", legend_title="Pasos Totales")
        plt.title(f"[{simulador.capitalize()}] Eficiencia Computacional", fontsize=14, fontweight='bold')
        plt.xlabel("Número de Entornos en Paralelo", fontsize=12)
        plt.ylabel("Pasos por Segundo (Steps/s)", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim, "1_eficiencia_bruta.png"), dpi=300)
        plt.close()

        # 2. Individual: Convergencia (Líneas)
        plt.figure(figsize=(8, 6))
        lineplot_con_error(df_sim, x="Entornos_Paralelos", y="reward_mean", hue="Pasos_Objetivo",
                            palette="flare", legend_title="Pasos Totales")
        plt.title(f"[{simulador.capitalize()}] Convergencia del Agente", fontsize=14, fontweight='bold')
        plt.xlabel("Número de Entornos en Paralelo", fontsize=12)
        plt.ylabel("Recompensa Media por Episodio", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim, "2_convergencia.png"), dpi=300)
        plt.close()

        # 3. Individual: Matriz de Tiempo (media ± std)
        if 'matriz_tiempo' in locals():
            plt.figure(figsize=(8, 6))
            if "train_time_sec_std" in df_sim.columns and 'matriz_std' in locals():
                sns.heatmap(matriz_tiempo, annot=anotaciones, fmt="", cmap="YlOrRd", cbar_kws={'label': 'Segundos'})
            else:
                sns.heatmap(matriz_tiempo, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={'label': 'Segundos'})
            plt.title(f"[{simulador.capitalize()}] Tiempo de Entrenamiento (media ± std)", fontsize=14, fontweight='bold')
            plt.xlabel("Entornos en Paralelo", fontsize=12)
            plt.ylabel("Pasos Totales Simulados", fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(ruta_graficos_sim, "3_matriz_tiempo.png"), dpi=300)
            plt.close()

        # 4. Individual: Recompensa Neta (Barras)
        plt.figure(figsize=(8, 6))
        barplot_con_error(df_sim, x="Entornos_Paralelos", y="reward_mean", hue="Pasos_Objetivo",
                           palette="Blues_d", legend_title="Pasos Totales")
        plt.title(f"[{simulador.capitalize()}] Eficacia del Aprendizaje", fontsize=14, fontweight='bold')
        plt.xlabel("Número de Entornos en Paralelo", fontsize=12)
        plt.ylabel("Recompensa Media por Episodio", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim, "4_recompensa_neta.png"), dpi=300)
        plt.close()

        # 5. Individual: ROI Computacional (Líneas)

        plt.figure(figsize=(8, 6))
        lineplot_con_error(df_sim, x="Entornos_Paralelos", y="reward_per_sec", hue="Pasos_Objetivo",
                            palette="turbo", legend_title="Pasos Totales")
        plt.title(f"[{simulador.capitalize()}] Retorno de Inversión Computacional", fontsize=14, fontweight='bold')
        plt.xlabel("Número de Entornos en Paralelo", fontsize=12)
        plt.ylabel("Recompensa Obtenida / Seg. Entrenamiento", fontsize=12)
        plt.xticks(df_sim["Entornos_Paralelos"].unique())
        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim, "5_roi_computacional.png"), dpi=300)
        plt.close()

        # ── GRÁFICO 6: DISPERSIÓN DE CALIDAD VS TIEMPO (con barras de error) ───
        plt.figure(figsize=(10, 7))
        scatter_con_error(df_sim, x="train_time_sec", y="reward_mean", hue="Pasos_Objetivo",
                           palette="turbo", s=120, alpha=0.85, legend_title="Pasos Totales")

        for i in range(len(df_sim)):
            fila = df_sim.iloc[i]
            plt.text(
                x=fila["train_time_sec"],
                y=fila["reward_mean"],
                s=f" {int(fila['Entornos_Paralelos'])} Env",
                fontsize=9,
                fontweight='bold',
                verticalalignment='center',
                horizontalalignment='left'
            )

        plt.title(f"[{simulador.capitalize()}] Tiempo de Entrenamiento vs Recompensa Obtenida", fontsize=14, fontweight='bold')
        plt.xlabel("Tiempo de Entrenamiento (Segundos)", fontsize=12)
        plt.ylabel("Recompensa Media por Episodio", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim, "6_tradeoff_tiempo_calidad.png"), dpi=300)
        plt.close()
        # ──────────────────────────────────────────────────────────────────────

    print("\n ¡Gráficos con barras de error (desviación estándar) generados con éxito!")

if __name__ == "__main__":
    generar_analisis_individuales()