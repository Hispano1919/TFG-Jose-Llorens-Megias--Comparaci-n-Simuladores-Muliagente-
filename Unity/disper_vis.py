import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np


# ══════════════════════════════════════════════════════════════
#  HELPERS: barplot y lineplot con error estándar (SE)
# ══════════════════════════════════════════════════════════════

def barplot_con_se(ax, df, x_col, y_col, hue_col, se_col, palette,
                   legend_title=None):

    hue_vals = sorted(df[hue_col].unique())
    x_vals   = sorted(df[x_col].unique())
    n_hue    = len(hue_vals)
    n_x      = len(x_vals)
    colors   = sns.color_palette(palette, n_hue)

    width    = 0.75 / n_hue          # ancho de cada barra
    x_idx    = np.arange(n_x)        # posición base de cada grupo

    for i, (hue_val, color) in enumerate(zip(hue_vals, colors)):
        sub  = df[df[hue_col] == hue_val].set_index(x_col).reindex(x_vals)
        y    = sub[y_col].values.astype(float)
        x_pos = x_idx + (i - n_hue / 2 + 0.5) * width

        ax.bar(x_pos, y, width=width * 0.92, color=color,
               label=str(int(hue_val)) if isinstance(hue_val, float) else str(hue_val),
               alpha=0.87, zorder=3)

        # ── Error bars ──
        if se_col and se_col in sub.columns:
            se = sub[se_col].values.astype(float)
            ax.errorbar(x_pos, y, yerr=se, fmt="none",
                        color="black", capsize=4, capthick=1.2,
                        linewidth=1.2, zorder=4)

    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(int(v)) if isinstance(v, float) else str(v)
                        for v in x_vals])
    ax.legend(title=legend_title or hue_col, fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)


def lineplot_con_se(ax, df, x_col, y_col, hue_col, se_col, palette,
                    legend_title=None):
    """
    Lineplot con banda ±SE sombreada alrededor de cada línea.
    """
    hue_vals = sorted(df[hue_col].unique())
    colors   = sns.color_palette(palette, len(hue_vals))

    for hue_val, color in zip(hue_vals, colors):
        sub = df[df[hue_col] == hue_val].sort_values(x_col)
        x   = sub[x_col].values
        y   = sub[y_col].values.astype(float)

        label = str(int(hue_val)) if isinstance(hue_val, float) else str(hue_val)
        ax.plot(x, y, marker="o", linewidth=2.5, markersize=8,
                color=color, label=label, zorder=3)

        # ── Banda SE ──
        if se_col and se_col in sub.columns:
            se = sub[se_col].values.astype(float)
            ax.fill_between(x, y - se, y + se,
                            alpha=0.18, color=color, zorder=2)

    ax.set_xticks(sorted(df[x_col].unique()))
    ax.legend(title=legend_title or hue_col, fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)


# ══════════════════════════════════════════════════════════════
#  FUNCIÓN PRINCIPAL
# ══════════════════════════════════════════════════════════════

def generar_graficos():
    ruta_raiz = os.path.dirname(os.path.abspath(__file__))
    ruta_csv  = os.path.join(ruta_raiz, "comparativa_simuladores_media.csv")

    if not os.path.exists(ruta_csv):
        print(f"❌ No se encontró el archivo: {ruta_csv}")
        return

    # ── 1. Cargar y normalizar columnas ──────────────────────────────────────
    df = pd.read_csv(ruta_csv)

    renombres = {
        "Entornos_Paralelos":   "Entornos",
        "Pasos_Objetivo":       "Pasos_Maximos",
        "train_time_sec":       "train_time",
        "train_time_sec_std":   "train_time_std",
        "train_time_sec_se":    "train_time_se",
        "train_time_sec_cv":    "train_time_cv",
    }
    df.rename(columns={k: v for k, v in renombres.items() if k in df.columns},
              inplace=True)

    # Forzar tipos numéricos
    cols_num = [
        "Entornos", "Pasos_Maximos", "reward_mean", "episode_length",
        "train_time", "steps_per_sec",
        "v_lineal_mean", "v_lineal_std", "v_left_mean", "v_right_mean", "asymmetry",
        # columnas de dispersión
        "reward_mean_se",    "reward_mean_std",    "reward_mean_cv",
        "steps_per_sec_se",  "steps_per_sec_std",
        "train_time_se",     "train_time_std",
        "episode_length_se", "episode_length_std",
    ]
    for col in cols_num:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── 2. Métricas derivadas y sus SE aproximados ────────────────────────────
    df["reward_por_episodio"] = df["reward_mean"] * df["episode_length"]

    # SE de reward_por_episodio ≈ reward_mean_se * episode_length
    # (episode_length tiene poca varianza, se desprecia su contribución)
    if "reward_mean_se" in df.columns and "episode_length" in df.columns:
        df["reward_por_episodio_se"] = (
            df["reward_mean_se"] * df["episode_length"]
        )
    else:
        df["reward_por_episodio_se"] = None

    df["reward_per_sec"] = df["reward_por_episodio"] / df["train_time"]
    if "reward_por_episodio_se" in df.columns and "train_time" in df.columns:
        df["reward_per_sec_se"] = df["reward_por_episodio_se"] / df["train_time"]
    else:
        df["reward_per_sec_se"] = None

    if "v_lineal_mean" in df.columns:
        df["v_lineal_mean"] = df["v_lineal_mean"].abs()

    if "Simulador" not in df.columns:
        df["Simulador"] = "Unity ML-Agents"

    simuladores = df["Simulador"].unique()
    print(f"🔍 Generando comparativas para: {simuladores}\n")

    # ── Detectar si hay columnas SE disponibles ───────────────────────────────
    tiene_se = "reward_mean_se" in df.columns
    if tiene_se:
        print("  📊 Columnas de dispersión (SE) detectadas → se añadirán barras de error\n")
    else:
        print("  ℹ️  Sin columnas SE en el CSV → gráficos sin barras de error\n")

    sns.set_theme(style="whitegrid", palette="viridis")

    # ── 3. Bucle por simulador ────────────────────────────────────────────────
    for simulador in simuladores:
        df_sim = df[df["Simulador"] == simulador].copy()
        df_sim = df_sim.sort_values(["Pasos_Maximos", "Entornos"])

        nombre_sim_limpio = (str(simulador).lower()
                             .replace(" ", "_").replace("-", "_"))
        ruta_graficos_sim = os.path.join(ruta_raiz,
                                         f"graficos_{nombre_sim_limpio}")
        os.makedirs(ruta_graficos_sim, exist_ok=True)

        print(f"🔄 Procesando {simulador.upper()}...")

        # Pivot de tiempo (heatmap) — media y, si existe, desviación estándar
        matriz_tiempo = None
        matriz_tiempo_std = None
        anot_tiempo = True
        fmt_tiempo = ".1f"
        try:
            matriz_tiempo = df_sim.pivot(
                index="Pasos_Maximos", columns="Entornos", values="train_time"
            )
            if "train_time_std" in df_sim.columns:
                matriz_tiempo_std = df_sim.pivot(
                    index="Pasos_Maximos", columns="Entornos", values="train_time_std"
                )
                anot_tiempo = matriz_tiempo.copy().astype(object)
                for r in matriz_tiempo.index:
                    for c in matriz_tiempo.columns:
                        media_val = matriz_tiempo.loc[r, c]
                        std_val = matriz_tiempo_std.loc[r, c]
                        if pd.isna(media_val):
                            anot_tiempo.loc[r, c] = ""
                        elif pd.isna(std_val):
                            anot_tiempo.loc[r, c] = f"{media_val:.1f}"
                        else:
                            anot_tiempo.loc[r, c] = f"{media_val:.1f}\n±{std_val:.1f}"
                fmt_tiempo = ""
        except Exception as e:
            print(f"  ⚠️  No se pudo crear la matriz de tiempo: {e}")

        # =================================================================
        # DASHBOARD (2 × 2)
        # =================================================================
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            f"Análisis de Escalabilidad Interna: {simulador.capitalize()}",
            fontsize=20, fontweight="bold", y=0.95
        )

        # G1 – Throughput con SE
        barplot_con_se(axes[0, 0], df_sim,
                       x_col="Entornos", y_col="steps_per_sec",
                       hue_col="Pasos_Maximos",
                       se_col="steps_per_sec_se" if tiene_se else None,
                       palette="Blues_d", legend_title="Pasos Máximos")
        axes[0, 0].set_title("Eficiencia Computacional Bruta (Throughput)",
                              fontsize=14, fontweight="bold")
        axes[0, 0].set_xlabel("Entornos en Paralelo", fontsize=12)
        axes[0, 0].set_ylabel("Pasos por Segundo (Steps/s)", fontsize=12)

        # G2 – Convergencia con banda SE
        lineplot_con_se(axes[0, 1], df_sim,
                        x_col="Entornos", y_col="reward_por_episodio",
                        hue_col="Pasos_Maximos",
                        se_col="reward_por_episodio_se" if tiene_se else None,
                        palette="flare", legend_title="Pasos Máximos")
        axes[0, 1].set_title("Convergencia del Agente (Recompensa por Episodio)",
                              fontsize=14, fontweight="bold")
        axes[0, 1].set_xlabel("Entornos en Paralelo", fontsize=12)
        axes[0, 1].set_ylabel("Recompensa Total Acumulada", fontsize=12)

        # G3 – Heatmap de tiempo (media ± std si está disponible)
        if matriz_tiempo is not None:
            sns.heatmap(matriz_tiempo, annot=anot_tiempo, fmt=fmt_tiempo, cmap="YlOrRd",
                        ax=axes[1, 0], cbar_kws={"label": "Segundos totales"})
            titulo_g3 = "Matriz de Tiempo Total de Entrenamiento"
            if matriz_tiempo_std is not None:
                titulo_g3 += " (media ± std)"
            axes[1, 0].set_title(titulo_g3,
                                  fontsize=14, fontweight="bold")
            axes[1, 0].set_xlabel("Entornos en Paralelo", fontsize=12)
            axes[1, 0].set_ylabel("Pasos Totales Simulados", fontsize=12)

        # G4 – Recompensa neta con SE
        barplot_con_se(axes[1, 1], df_sim,
                       x_col="Entornos", y_col="reward_por_episodio",
                       hue_col="Pasos_Maximos",
                       se_col="reward_por_episodio_se" if tiene_se else None,
                       palette="Blues_d", legend_title="Pasos Máximos")
        axes[1, 1].set_title("Eficacia del Aprendizaje (Recompensa Final)",
                              fontsize=14, fontweight="bold")
        axes[1, 1].set_xlabel("Entornos en Paralelo", fontsize=12)
        axes[1, 1].set_ylabel("Recompensa Total Acumulada", fontsize=12)


        plt.tight_layout()
        plt.subplots_adjust(top=0.90, bottom=0.04)
        plt.savefig(
            os.path.join(ruta_graficos_sim,
                         f"0_dashboard_{nombre_sim_limpio}.png"),
            dpi=300, bbox_inches="tight"
        )
        plt.close()
        print("  ✅ 0_dashboard")

        # =================================================================
        # GRÁFICOS INDIVIDUALES
        # =================================================================

        # ── 1. Eficiencia Bruta ──────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(9, 6))
        barplot_con_se(ax, df_sim,
                       x_col="Entornos", y_col="steps_per_sec",
                       hue_col="Pasos_Maximos",
                       se_col="steps_per_sec_se" if tiene_se else None,
                       palette="Blues_d", legend_title="Pasos Máximos")
        ax.set_title(f"[{simulador.capitalize()}] Eficiencia Computacional",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Entornos en Paralelo", fontsize=12)
        ax.set_ylabel("Pasos por Segundo (Steps/s)", fontsize=12)

        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim, "1_eficiencia_bruta.png"),
                    dpi=300)
        plt.close()
        print("  ✅ 1_eficiencia_bruta")

        # ── 2. Convergencia (líneas + banda SE) ─────────────────────────
        fig, ax = plt.subplots(figsize=(9, 6))
        lineplot_con_se(ax, df_sim,
                        x_col="Entornos", y_col="reward_por_episodio",
                        hue_col="Pasos_Maximos",
                        se_col="reward_por_episodio_se" if tiene_se else None,
                        palette="flare", legend_title="Pasos Máximos")
        ax.set_title(f"[{simulador.capitalize()}] Convergencia del Agente",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Entornos en Paralelo", fontsize=12)
        ax.set_ylabel("Recompensa Total Acumulada", fontsize=12)

        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim, "2_convergencia.png"),
                    dpi=300)
        plt.close()
        print("  ✅ 2_convergencia")

        # ── 3. Heatmap de tiempo (media ± std si está disponible) ────────
        if matriz_tiempo is not None:
            plt.figure(figsize=(9, 6))
            sns.heatmap(matriz_tiempo, annot=anot_tiempo, fmt=fmt_tiempo, cmap="YlOrRd",
                        cbar_kws={"label": "Segundos"})
            titulo_g3_ind = f"[{simulador.capitalize()}] Tiempo de Entrenamiento"
            if matriz_tiempo_std is not None:
                titulo_g3_ind += " (media ± std)"
            plt.title(titulo_g3_ind,
                      fontsize=14, fontweight="bold")
            plt.xlabel("Entornos en Paralelo", fontsize=12)
            plt.ylabel("Pasos Totales Simulados", fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(ruta_graficos_sim, "3_matriz_tiempo.png"),
                        dpi=300)
            plt.close()
            print("  ✅ 3_matriz_tiempo")

        # ── 4. Recompensa Neta (barras + SE) ─────────────────────────────
        fig, ax = plt.subplots(figsize=(9, 6))
        barplot_con_se(ax, df_sim,
                       x_col="Entornos", y_col="reward_por_episodio",
                       hue_col="Pasos_Maximos",
                       se_col="reward_por_episodio_se" if tiene_se else None,
                       palette="Blues_d", legend_title="Pasos Máximos")
        ax.set_title(f"[{simulador.capitalize()}] Eficacia del Aprendizaje",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Entornos en Paralelo", fontsize=12)
        ax.set_ylabel("Recompensa Total Acumulada", fontsize=12)

        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim, "4_recompensa_neta.png"),
                    dpi=300)
        plt.close()
        print("  ✅ 4_recompensa_neta")

        # ── 5. ROI Computacional (líneas + banda SE) ──────────────────────
        fig, ax = plt.subplots(figsize=(9, 6))
        lineplot_con_se(ax, df_sim,
                        x_col="Entornos", y_col="reward_per_sec",
                        hue_col="Pasos_Maximos",
                        se_col="reward_per_sec_se" if tiene_se else None,
                        palette="turbo", legend_title="Pasos Máximos")
        ax.set_title(f"[{simulador.capitalize()}] Retorno de Inversión Computacional",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Entornos en Paralelo", fontsize=12)
        ax.set_ylabel("Recompensa Obtenida / Seg. Entrenamiento", fontsize=12)

        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim, "5_roi_computacional.png"),
                    dpi=300)
        plt.close()
        print("  ✅ 5_roi_computacional")

        # ── 6. Trade-off Tiempo vs Calidad (scatter) ──────────────────────
        # Aquí las barras Min-Max originales se sustituyen por elipses de SE
        fig, ax = plt.subplots(figsize=(10, 7))
        pasos_unicos = sorted(df_sim["Pasos_Maximos"].unique())
        colors_scatter = sns.color_palette("turbo", len(pasos_unicos))

        for pasos_val, color in zip(pasos_unicos, colors_scatter):
            sub = df_sim[df_sim["Pasos_Maximos"] == pasos_val]
            label = str(int(pasos_val))
            ax.scatter(sub["train_time"], sub["reward_por_episodio"],
                       color=color, s=120, alpha=0.85, zorder=4, label=label)

            if tiene_se:
                for _, fila in sub.iterrows():
                    # Barra horizontal: ±SE del tiempo
                    if not pd.isna(fila.get("train_time_se")):
                        ax.errorbar(fila["train_time"], fila["reward_por_episodio"],
                                    xerr=fila["train_time_se"],
                                    fmt="none", color=color,
                                    capsize=3, linewidth=1, alpha=0.6)
                    # Barra vertical: ±SE de la recompensa
                    if not pd.isna(fila.get("reward_por_episodio_se")):
                        ax.errorbar(fila["train_time"], fila["reward_por_episodio"],
                                    yerr=fila["reward_por_episodio_se"],
                                    fmt="none", color=color,
                                    capsize=3, linewidth=1, alpha=0.6)

            for _, fila in sub.iterrows():
                ax.text(fila["train_time"], fila["reward_por_episodio"],
                        f" {int(fila['Entornos'])} Env",
                        fontsize=9, fontweight="bold",
                        va="center", ha="left")

        ax.set_title(f"[{simulador.capitalize()}] Tiempo de Entrenamiento vs Recompensa",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Tiempo de Entrenamiento (Segundos)", fontsize=12)
        ax.set_ylabel("Recompensa Total Acumulada", fontsize=12)
        ax.legend(title="Pasos Máximos", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig(os.path.join(ruta_graficos_sim,
                                 "6_tradeoff_tiempo_calidad.png"),
                    dpi=300)
        plt.close()
        print("  ✅ 6_tradeoff_tiempo_calidad")

        # ── 7. Velocidad Lineal Media ──────────────────────────────────────
        if "v_lineal_mean" in df_sim.columns:
            fig, ax = plt.subplots(figsize=(9, 6))
            lineplot_con_se(ax, df_sim,
                            x_col="Entornos", y_col="v_lineal_mean",
                            hue_col="Pasos_Maximos",
                            se_col=None,          # no hay SE para v_lineal en el CSV
                            palette="crest", legend_title="Pasos Máximos")
            ax.set_title(f"[{simulador.capitalize()}] Velocidad Lineal Media del Robot",
                         fontsize=14, fontweight="bold")
            ax.set_xlabel("Entornos en Paralelo", fontsize=12)
            ax.set_ylabel("Velocidad Lineal Media (m/s, |valor|)", fontsize=12)
            plt.tight_layout()
            plt.savefig(os.path.join(ruta_graficos_sim, "7_velocidad_lineal.png"),
                        dpi=300)
            plt.close()
            print("  ✅ 7_velocidad_lineal")

        # ── 8. Velocidad Rueda Izq vs Der ─────────────────────────────────
        if "v_left_mean" in df_sim.columns and "v_right_mean" in df_sim.columns:
            df_ruedas = df_sim.melt(
                id_vars=["Entornos", "Pasos_Maximos"],
                value_vars=["v_left_mean", "v_right_mean"],
                var_name="Rueda", value_name="Velocidad"
            )
            df_ruedas["Rueda"] = df_ruedas["Rueda"].map({
                "v_left_mean": "Izquierda",
                "v_right_mean": "Derecha"
            })

            pasos_unicos = sorted(df_sim["Pasos_Maximos"].unique())
            fig, axes = plt.subplots(1, len(pasos_unicos),
                                     figsize=(5 * len(pasos_unicos), 5),
                                     sharey=True)
            if len(pasos_unicos) == 1:
                axes = [axes]

            fig.suptitle(
                f"[{simulador.capitalize()}] Velocidad por Rueda según Entornos",
                fontsize=14, fontweight="bold"
            )
            for ax, pasos in zip(axes, pasos_unicos):
                sub = df_ruedas[df_ruedas["Pasos_Maximos"] == pasos]
                sns.lineplot(data=sub, x="Entornos", y="Velocidad",
                             hue="Rueda", palette=["steelblue", "tomato"],
                             marker="o", linewidth=2.5, markersize=8,
                             errorbar=None, ax=ax)
                ax.set_title(f"{int(pasos):,} pasos", fontsize=11)
                ax.set_xlabel("Entornos en Paralelo", fontsize=10)
                ax.set_ylabel("Velocidad (|valor|)"
                              if ax == axes[0] else "", fontsize=10)
                ax.set_xticks(sorted(df_sim["Entornos"].unique()))
                ax.legend(title="Rueda")
                ax.yaxis.grid(True, linestyle="--", alpha=0.5)

            plt.tight_layout()
            plt.savefig(os.path.join(ruta_graficos_sim, "8_velocidad_ruedas.png"),
                        dpi=300, bbox_inches="tight")
            plt.close()
            print("  ✅ 8_velocidad_ruedas")

        # ── 9. Asimetría de Ruedas ────────────────────────────────────────
        if "asymmetry" in df_sim.columns:
            try:
                matriz_asimetria = df_sim.pivot(
                    index="Pasos_Maximos", columns="Entornos", values="asymmetry"
                )
                plt.figure(figsize=(9, 6))
                sns.heatmap(matriz_asimetria, annot=True, fmt=".4f",
                            cmap="RdYlGn_r",
                            cbar_kws={"label": "Asimetría media (|vDer - vIzq|)"})
                plt.title(
                    f"[{simulador.capitalize()}] Asimetría de Ruedas\n"
                    "(valores bajos = robot más recto)",
                    fontsize=14, fontweight="bold"
                )
                plt.xlabel("Entornos en Paralelo", fontsize=12)
                plt.ylabel("Pasos Totales Simulados", fontsize=12)
                plt.tight_layout()
                plt.savefig(os.path.join(ruta_graficos_sim,
                                         "9_asimetria_ruedas.png"), dpi=300)
                plt.close()
                print("  ✅ 9_asimetria_ruedas")
            except Exception as e:
                print(f"  ⚠️  No se pudo generar el heatmap de asimetría: {e}")

        print(f"  📁 Guardados en: {ruta_graficos_sim}\n")

    print("=" * 60)
    print("🎉 ¡Todos los gráficos generados con éxito!")
    print("=" * 60)


if __name__ == "__main__":
    generar_graficos()