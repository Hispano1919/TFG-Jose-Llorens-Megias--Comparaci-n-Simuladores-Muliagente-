import os
import sys
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple


# --- CONFIGURACIÓN DE RUTAS ---
CONFIG_YAML = "config_robot.yaml"
RUN_ID = "Bench_Env2_Steps5000000_Run2"
EJECUTABLE = "servidor/MARL_TFG"

def mostrar_menu():
    print("\n" + "="*55)
    print("      GESTOR AUTOMÁTICO DE ENTORNO ML-AGENTS")
    print("="*55)
    print("[1] ENTRENAR RÁPIDO (Modo Servidor / Sin Gráficos)")
    print("[2] ENTRENAR VISUAL (Modo Ventana / Con Gráficos)")
    print("[3] EVALUAR MODELO (Telemetría de Ruedas y LiDAR)")
    print("[4] SALIR")
    print("="*55)
    return input("Selecciona una opción (1-4): ")

def ejecutar_comando(comando):
    os.system("set CUDA_VISIBLE_DEVICES=-1")
    os.system(comando)

# --- BUCLE PRINCIPAL ---
if __name__ == "__main__":
    while True:
        opcion = mostrar_menu()
        
        if opcion == "1":
            print("\nLanzando entrenamiento paralelo ultra rápido (Headless)...")
            ejecutar_comando(f"mlagents-learn {CONFIG_YAML} --run-id={RUN_ID} --env={EJECUTABLE} --num-envs=4 --no-graphics --force")
            break
        elif opcion == "2":
            print("\nLanzando entrenamiento visual en ventana...")
            ejecutar_comando(f"mlagents-learn {CONFIG_YAML} --run-id={RUN_ID} --env={EJECUTABLE} --num-envs=1 --force")
            break
        elif opcion == "3":
            print("\n[-->] Lanzando evaluación e Inferencia del modelo (.onnx) en formato visual...")
            ejecutar_comando(f"mlagents-learn {CONFIG_YAML} --run-id={RUN_ID} --env={EJECUTABLE} --resume --inference")

            break
        elif opcion == "4":
            print("\nSaliendo del gestor. ¡Mucho éxito con el TFG!")
            sys.exit()
        else:
            print("\n[!] Opción inválida. Introduce un número del 1 al 4.")