import os
import sys
import glob
import json
import csv
import re
import math
from collections import defaultdict

def extraer_metricas_run(ruta_run, run_id, comportamiento="parametros"):
    ruta_timers = os.path.join(ruta_run, "run_logs", "timers.json")
    ruta_busqueda_tb = os.path.join(ruta_run, comportamiento, "events.out.tfevents.*")
    archivos_tb = glob.glob(ruta_busqueda_tb)

    if not archivos_tb:
        print(f"  ⚠️  Omitiendo '{run_id}': No se encontró log de TensorBoard en "
              f"'{comportamiento}/'.")
        return None

    match = re.search(r'Env(\d+)_Steps(\d+)_Run(\d+)', run_id)
    if not match:
        print(f"  ⚠️  Omitiendo '{run_id}': el nombre no encaja con el patrón esperado "
              f"'Bench_EnvX_StepsY_RunZ'.")
        return None

    entornos   = int(match.group(1))
    pasos      = int(match.group(2))
    run_numero = int(match.group(3))

    datos = {
        "Run_ID":              run_id,
        "Simulador":           "Unity ML-Agents",
        "Entornos_Paralelos":  entornos,
        "Pasos_Objetivo":      pasos,
        "train_time_sec":      0.0,
        "steps_per_sec":       0.0,
        "reward_mean":         0.0,
        "v_lineal_mean":       0.0,
        "v_lineal_std":        0.0,
        "v_left_mean":         0.0,
        "v_right_mean":        0.0,
        "asymmetry":           0.0,
        "episode_length":      0.0,
    }

    try:
        with open(ruta_timers, 'r', encoding='utf-8') as f:
            timers = json.load(f)
        datos["train_time_sec"] = round(timers.get("total", 0.0), 1)
        if datos["train_time_sec"] < 100.0 and pasos >= 1000000:
            print(f"  ⚠️  Omitiendo '{run_id}': El tiempo fue anormalmente bajo "
                  f"({datos['train_time_sec']}s). Probable crash.")
            return None
    except Exception as e:
        print(f"  ⚠️  No se pudo leer timers.json en '{run_id}': {e}")

    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        ea = EventAccumulator(archivos_tb[0], size_guidance={'scalars': 0})
        ea.Reload()
        tags = ea.Tags().get('scalars', [])

        def media_ultimo_10pct(etiqueta, absoluto=False):
            if etiqueta not in tags:
                return 0.0
            eventos = ea.Scalars(etiqueta)
            corte   = max(1, int(len(eventos) * 0.1))
            valores = [abs(e.value) if absoluto else e.value for e in eventos[-corte:]]
            return sum(valores) / len(valores)

        if datos["train_time_sec"] > 0:
            datos["steps_per_sec"] = round(pasos / datos["train_time_sec"], 1)

        datos["reward_mean"]    = round(media_ultimo_10pct("ComparativaEpisodio/reward_mean",  False), 4)
        datos["v_lineal_mean"]  = round(media_ultimo_10pct("ComparativaEpisodio/v_lineal_mean", True),  4)
        datos["v_lineal_std"]   = round(media_ultimo_10pct("ComparativaEpisodio/v_lineal_std",  False), 4)
        datos["v_left_mean"]    = round(media_ultimo_10pct("Comparativa/v_left_mean",           True),  4)
        datos["v_right_mean"]   = round(media_ultimo_10pct("Comparativa/v_right_mean",          True),  4)
        datos["asymmetry"]      = round(media_ultimo_10pct("Comparativa/asymmetry",             True),  4)
        datos["episode_length"] = round(media_ultimo_10pct("Environment/Episode Length",        False),  1)

    except Exception as e:
        print(f"  💥 Error leyendo TensorBoard en '{run_id}': {e}")
        return None

    return datos


# ── Helpers estadísticos ──────────────────────────────────────────────────────

def std_muestral(valores):
    """Desviación estándar muestral (ddof=1)."""
    n = len(valores)
    if n < 2:
        return 0.0
    media = sum(valores) / n
    return math.sqrt(sum((x - media) ** 2 for x in valores) / (n - 1))

def error_estandar(valores):
    """Error estándar de la media (SE = std / sqrt(n))."""
    n = len(valores)
    if n < 2:
        return 0.0
    return std_muestral(valores) / math.sqrt(n)

def filtrar_outliers_iqr(valores):
    if len(valores) < 3:
        return valores
    q1 = sorted(valores)[len(valores) // 4]
    q3 = sorted(valores)[3 * len(valores) // 4]
    iqr = q3 - q1
    if iqr == 0:
        return valores
    lower = q1 - 1.0 * iqr
    upper = q3 + 1.0 * iqr
    limpios = [v for v in valores if lower <= v <= upper]
    return limpios if limpios else valores


# ── Métricas para las que se calcula dispersión ───────────────────────────────
# Solo las que tienen sentido reportar en el TFG
METRICAS_DISPERSION = {"train_time_sec", "steps_per_sec", "reward_mean", "episode_length"}

CLAVES_NO_NUMERICAS = {"Run_ID", "Simulador", "Entornos_Paralelos", "Pasos_Objetivo"}


def consolidar_medias_unity():
    base_dir     = os.path.dirname(os.path.abspath(__file__))
    ruta_results = os.path.join(base_dir, "results")
    ruta_csv_out = os.path.join(base_dir, "comparativa_simuladores_media.csv")

    if not os.path.exists(ruta_results):
        print(f"❌ No se encontró la carpeta de resultados en: {ruta_results}")
        return

    carpetas = sorted([f.path for f in os.scandir(ruta_results) if f.is_dir()])

    if not carpetas:
        print("📁 La carpeta results/ está vacía.")
        return

    print(f"🔍 Se han encontrado {len(carpetas)} carpetas de entrenamiento. Procesando...\n")

    grupos = defaultdict(list)

    for ruta_run in carpetas:
        run_id = os.path.basename(ruta_run)
        datos  = extraer_metricas_run(ruta_run, run_id)
        if datos is None:
            continue
        clave = (datos["Entornos_Paralelos"], datos["Pasos_Objetivo"])
        grupos[clave].append(datos)
        print(f"  [OK] {run_id}")

    if not grupos:
        print("\n❌ No se pudo extraer información válida de ninguna carpeta.")
        return

    print(f"\n📊 Procesando y promediando {len(grupos)} configuraciones únicas...\n")

    resultados = []

    for (entornos, pasos), ejecuciones in grupos.items():
        num_runs  = len(ejecuciones)
        simulador = ejecuciones[0]["Simulador"]

        fila_media = dict(ejecuciones[0])

        for k in list(fila_media.keys()):
            if k in CLAVES_NO_NUMERICAS:
                continue
            if not isinstance(fila_media[k], (int, float)):
                continue

            valores_brutos  = [run[k] for run in ejecuciones if k in run]
            valores_limpios = filtrar_outliers_iqr(valores_brutos)

            eliminados = len(valores_brutos) - len(valores_limpios)
            if eliminados > 0:
                print(f"  🔍 [{entornos}env/{pasos}steps] '{k}': "
                      f"{eliminados} outlier(s) eliminado(s) "
                      f"{[round(v,2) for v in valores_brutos if v not in valores_limpios]}")

            media = sum(valores_limpios) / len(valores_limpios)
            fila_media[k] = round(media, 4)

            # ── NUEVO: columnas de dispersión para métricas seleccionadas ──
            if k in METRICAS_DISPERSION:
                std = std_muestral(valores_limpios)
                se  = error_estandar(valores_limpios)
                cv  = (std / media * 100) if media != 0 else 0.0
                fila_media[f"{k}_std"] = round(std, 4)
                fila_media[f"{k}_se"]  = round(se,  4)
                fila_media[f"{k}_cv"]  = round(cv,  2)   # coeficiente de variación %

        fila_media["Run_ID"] = (
            f"{simulador}_Env{entornos}_Steps{pasos}_MEAN_{num_runs}runs"
        )
        fila_media["n_runs_validas"] = num_runs

        if fila_media.get("train_time_sec", 0) > 0:
            fila_media["steps_per_sec"] = round(
                fila_media["Pasos_Objetivo"] / fila_media["train_time_sec"], 2
            )

        resultados.append(fila_media)

    resultados.sort(key=lambda x: (x["Simulador"], x["Entornos_Paralelos"], x["Pasos_Objetivo"]))

    # Columnas: primero las originales, luego las nuevas de dispersión al final
    columnas_base = list(ejecuciones[0].keys())  # orden original
    columnas_extra = ["n_runs_validas"]
    for m in METRICAS_DISPERSION:
        for sufijo in ["_std", "_se", "_cv"]:
            col = f"{m}{sufijo}"
            if col not in columnas_base:
                columnas_extra.append(col)
    columnas = columnas_base + columnas_extra

    try:
        with open(ruta_csv_out, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=columnas, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(resultados)

        print("=" * 60)
        print("🎉 ¡CSV DE MEDIAS + DISPERSIÓN GENERADO CON ÉXITO!")
        print(f"   Configuraciones promediadas : {len(resultados)}")
        print(f"   Archivo guardado en         : {ruta_csv_out}")
        print("=" * 60)

    except Exception as e:
        print(f"❌ Error al escribir el CSV: {e}")


def mostrar_resumen(ruta_csv):
    if not os.path.exists(ruta_csv):
        return
    try:
        with open(ruta_csv, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            filas  = list(reader)

        # Cabecera ampliada con dispersión
        print(f"\n{'Run_ID':<52} {'Envs':>4} {'Pasos':>10} "
              f"{'Steps/s':>9} {'±SE':>7} "
              f"{'Reward':>8} {'±SE':>7} "
              f"{'CV%Rw':>6} {'N':>2}")
        print("-" * 115)
        for r in filas:
            print(
                f"{r['Run_ID']:<52} "
                f"{r['Entornos_Paralelos']:>4} "
                f"{r['Pasos_Objetivo']:>10} "
                f"{r.get('steps_per_sec',''):>9} "
                f"{r.get('steps_per_sec_se',''):>7} "
                f"{r.get('reward_mean',''):>8} "
                f"{r.get('reward_mean_se',''):>7} "
                f"{r.get('reward_mean_cv',''):>6} "
                f"{r.get('n_runs_validas',''):>2}"
            )
    except Exception:
        pass


if __name__ == "__main__":
    consolidar_medias_unity()

    base_dir     = os.path.dirname(os.path.abspath(__file__))
    ruta_csv_out = os.path.join(base_dir, "comparativa_simuladores_media.csv")
    mostrar_resumen(ruta_csv_out)