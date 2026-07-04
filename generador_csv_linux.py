import os
import glob
import json
import csv
import statistics
from collections import defaultdict

def consolidar_benchmarks_python():
    # ── Configuración de Rutas ────────────────────────────────────────────────
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ruta_csv = os.path.join(base_dir, "matriz_benchmarks_python.csv")
    
    patron_carpetas = os.path.join(base_dir, "benchmark_results_v*")
    carpetas_v = glob.glob(patron_carpetas)
    
    if not carpetas_v:
        print(f"No se encontraron carpetas que coincidan con: benchmark_results_v*")
        return

    print(f" Se han detectado {len(carpetas_v)} carpetas de versiones:")
    for c in sorted(carpetas_v):
        print(f"   -> {os.path.basename(c)}")
    print("")


    experimentos_agrupados = defaultdict(list)
    
    # ── Lectura y Carga de Datos cruzando carpetas ────────────────────────────
    for carpeta in carpetas_v:
        nombre_carpeta = os.path.basename(carpeta)
        archivos_json = glob.glob(os.path.join(carpeta, "Bench_*.json"))
        
        for ruta_json in archivos_json:
            nombre_archivo = os.path.basename(ruta_json)
            try:
                with open(ruta_json, "r", encoding="utf-8") as f:
                    datos = json.load(f)
                    
                    datos["Entornos_Paralelos"] = int(datos["Entornos_Paralelos"])
                    datos["Pasos_Objetivo"] = int(datos["Pasos_Objetivo"])
                    
                    clave = (datos["Simulador"], datos["Entornos_Paralelos"], datos["Pasos_Objetivo"])
                    experimentos_agrupados[clave].append(datos)
                    
            except Exception as e:
                print(f"Error al leer {nombre_archivo} en {nombre_carpeta}: {e}")

    if not experimentos_agrupados:
        print("\nNo se pudo extraer información válida de ningún JSON.")
        return

    print(f"\nProcesando y promediando {len(experimentos_agrupados)} experimentos únicos...")

    # ── Cálculo de Medias y Consolidación ─────────────────────────────────────
    resultados_finales = []
    
    for clave, ejecuciones in experimentos_agrupados.items():
        num_runs = len(ejecuciones)
        
        fila_promedio = dict(ejecuciones[0])
        
        simulador = fila_promedio["Simulador"]
        entornos = fila_promedio["Entornos_Paralelos"]
        pasos = fila_promedio["Pasos_Objetivo"]
        fila_promedio["Run_ID"] = f"{simulador}_Env{entornos}_Steps{pasos}_MEAN_{num_runs}runs"
        
        claves_a_ignorar = {"Simulador", "Entornos_Paralelos", "Pasos_Objetivo", "Run_ID"}
        
        claves_numericas = [
            k for k in fila_promedio.keys()
            if k not in claves_a_ignorar and isinstance(fila_promedio[k], (int, float))
        ]
        
        columnas_std = {}
        
        for k in claves_numericas:
            valores = [run[k] for run in ejecuciones if k in run]
            
            # Media aritmética de las versiones
            media = sum(valores) / len(valores)
            fila_promedio[k] = round(media, 4)
            
            # Desviación estándar muestral (0.0 si solo hay 1 valor)
            desviacion = statistics.stdev(valores) if len(valores) > 1 else 0.0
            columnas_std[f"{k}_std"] = round(desviacion, 4)
        
        fila_promedio.update(columnas_std)
                
        resultados_finales.append(fila_promedio)

    resultados_finales.sort(key=lambda x: (x["Simulador"], x["Entornos_Paralelos"], x["Pasos_Objetivo"]))

    # ── Escritura del CSV Final ───────────────────────────────────────────────
    columnas = resultados_finales[0].keys()
    
    try:
        with open(ruta_csv, mode="w", newline="", encoding="utf-8") as archivo_csv:
            writer = csv.DictWriter(archivo_csv, fieldnames=columnas)
            writer.writeheader()
            writer.writerows(resultados_finales)
            
        print(f"\n" + "="*60)
        print(f"¡CSV DE MEDIAS GENERADO CON ÉXITO!")
        print(f"   Configuraciones promediadas : {len(resultados_finales)}")
        print(f"   Archivo guardado en         : {ruta_csv}")
        print("="*60)
        
    except Exception as e:
        print(f"Error al escribir el archivo CSV: {e}")

if __name__ == "__main__":
    import sys
    sys.path = [p for p in sys.path if "opt/ros" not in p]
    
    consolidar_benchmarks_python()