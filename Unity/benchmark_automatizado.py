import os
import sys
import yaml

# --- CONFIGURACIÓN DE RUTAS ---
CONFIG_ORIGINAL = "config_robot.yaml"
CONFIG_BENCHMARK = "config_benchmark_temp.yaml"
EJECUTABLE = "servidor/MARL_TFG"

# --- MATRIZ DE EXPERIMENTOS ---
CONFIG_ENTORNOS = [1, 2, 4, 8, 16]
CONFIG_PASOS = [100000, 200000, 500000, 1000000, 5000000]
NUM_REPETICIONES = 5  # Cantidad de ejecuciones por modelo para promediar

def mostrar_menu():
    print("\n" + "="*60)
    print("      GESTOR DE BENCHMARKING: MULTI-RUN (5 EJECUCIONES)")
    print("="*60)
    total_runs = len(CONFIG_ENTORNOS) * len(CONFIG_PASOS) * NUM_REPETICIONES
    print(f" Se ejecutarán {total_runs} entrenamientos en total.")
    print(f" ({len(CONFIG_ENTORNOS) * len(CONFIG_PASOS)} configuraciones x {NUM_REPETICIONES} iteraciones cada una)")
    print(" Entornos a evaluar :", CONFIG_ENTORNOS)
    print(" Pasos a evaluar    :", CONFIG_PASOS)
    print("="*60)
    print("[1] INICIAR BENCHMARK AUTOMÁTICO (Headless)")
    print("[2] SALIR")
    print("="*60)
    return input("Selecciona una opción (1-2): ")

def modificar_yaml_pasos(pasos_maximos):
    try:
        with open(CONFIG_ORIGINAL, 'r', encoding='utf-8') as archivo:
            datos = yaml.safe_load(archivo)
            
        comportamiento = list(datos['behaviors'].keys())[0] 
        datos['behaviors'][comportamiento]['max_steps'] = pasos_maximos
        
        with open(CONFIG_BENCHMARK, 'w', encoding='utf-8') as archivo:
            yaml.safe_dump(datos, archivo, default_flow_style=False)
            
    except Exception as e:
        print(f"\n[ERROR] No se pudo modificar el YAML: {e}")
        sys.exit(1)

def ejecutar_comando(comando):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.system(comando)

# --- BUCLE PRINCIPAL ---
if __name__ == "__main__":
    while True:
        opcion = mostrar_menu()
        
        if opcion == "1":
            total_configuraciones = len(CONFIG_ENTORNOS) * len(CONFIG_PASOS)
            config_actual = 1
            
            for num_envs in CONFIG_ENTORNOS:
                for max_steps in CONFIG_PASOS:
                    
                    # Ejecutamos las 5 repeticiones de la misma configuración de seguido
                    for run_idx in range(1, NUM_REPETICIONES + 1):
                        # Identificador único agregando la iteración (Ej: Bench_Env4_Steps100000_Run3)
                        run_id = f"Bench_Env{num_envs}_Steps{max_steps}_Run{run_idx}"
                        
                        print("\n" + "*"*60)
                        print(f"🚀 CONFIG {config_actual}/{total_configuraciones} | REPETICIÓN {run_idx}/{NUM_REPETICIONES}")
                        print(f"🔹 Entornos: {num_envs} | Pasos: {max_steps}")
                        print(f"📂 Run ID: {run_id}")
                        print("*"*60)
                        
                        # Preparar archivo temporal
                        modificar_yaml_pasos(max_steps)
                        
                        comando = f"mlagents-learn {CONFIG_BENCHMARK} --run-id={run_id} --env={EJECUTABLE} --num-envs={num_envs} --no-graphics --force"
                        ejecutar_comando(comando)
                    
                    config_actual += 1
            
            # Limpieza final
            if os.path.exists(CONFIG_BENCHMARK):
                os.remove(CONFIG_BENCHMARK)
                
            print("\n🎉 ¡BENCHMARK COMPLETO! Se han ejecutado todos los modelos 5 veces.")
            break
            
        elif opcion == "2":
            print("\nSaliendo del gestor de Benchmark.")
            sys.exit()
        else:
            print("\n[!] Opción inválida.")