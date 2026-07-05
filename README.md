# TFG

## Descripción

Este repositorio contiene el código, la documentación y los recursos necesarios para desarrollar el proyecto **TFG**. El objetivo de este README es servir como punto de partida para describir el alcance del trabajo, explicar cómo preparar el entorno y documentar las decisiones principales del proyecto.


## Estado del proyecto

🚧 **SIN MANTENIMIENTO**

Actualmente el proyecto se encuentra finalizado. No se producirán futuras actualizaciones.

## Tecnologías

El proyecto combina simulación física, aprendizaje por refuerzo y entornos de entrenamiento multiagente. Las tecnologías empleadas se organizan por plataforma, ya que la parte de Unity se ha desarrollado en Windows y el resto del trabajo se ha desarrollado en Ubuntu.

### Motores de físicas y simulación

Dentro de los diversos motores de físicas evaluados o empleados a lo largo del proyecto, para las simulaciones descritas se utilizaron:

- **PyBullet**: v3.2.7.
- **MuJoCo**: v3.4.0.
- **Gazebo Sim**: v8.10.0 con **ROS 2 Jazzy**.
- **Unity**: utilizado para los entornos desarrollados en Windows.
- **Motor de desarrollo**: Unity Editor v6000.0.73f1 (LTS).

### Lenguajes y herramientas base

- **Python**.
- **C#**.
- **Conda** para la gestión de entornos.
- **CUDA** para aceleración por GPU.
- **ROS 2 Jazzy** para integración con Gazebo Sim.

### Dependencias principales en Ubuntu

El entorno de Ubuntu incluye las dependencias principales siguientes:

| Dependencia | Versión |
| --- | --- |
| Gymnasium | v1.2.3 |
| NumPy | v2.4.4 |
| PettingZoo | v1.24.3 |
| SuperSuit | v3.10.0 |
| PyTorch (`torch`) | v2.7.1+cu118 |
| Stable-Baselines3 | v2.7.1 |
| Torchaudio | v2.7.1+cu118 |
| Torchvision | v0.22.1+cu118 |


### Dependencias principales en Windows

El entorno de Windows se utiliza principalmente para el desarrollo con Unity y ML-Agents:

| Dependencia | Versión |
| --- | --- |
| Unity ML-Agents Toolkit (`mlagents`, `mlagents-envs`) | v4.0.3 |
| PyTorch (`torch`) | v2.2.2+cu121 |
| NumPy | v1.23.5 |
| PettingZoo | v1.15.0 |
| Gym | v0.26.2 |
| Matplotlib | v3.10.9 |
| Pandas | v2.3.3 |
| TensorBoard | v2.20.0 |
| ONNX Runtime | v1.23.2 |

## Estructura del repositorio


La estructura del repositorio público indicado para el proyecto es la siguiente:

```text
.
├── MuJoCo/                                  # Implementaciones y experimentos asociados a MuJoCo
│   ├── Entornos/                           # Entornos de simulación de MuJoCo
│   ├── Modelos/                            # Modelos/recursos usados por MuJoCo
│   ├── __pycache__/                        # Caché generada por Python
│   ├── protipe files/                      # Prototipos y archivos auxiliares
│   ├── README.md                           # Documentación específica de MuJoCo
│   ├── enlaces_interes.txt                 # Enlaces y referencias de interés
│   ├── hyperparam_comparison.csv           # Comparativa de hiperparámetros
│   ├── mujoco_multiagent_policy.zip        # Política entrenada para MuJoCo
│   ├── requeriments.txt                    # Dependencias Python de MuJoCo
│   ├── simulation.py                       # Simulación principal en MuJoCo
│   └── train.py                            # Entrenamiento en MuJoCo
├── Pybullet/                               # Implementaciones y experimentos asociados a PyBullet
│   ├── Entornos/                           # Entornos de simulación de PyBullet
│   ├── my_robot.urdf                       # Descripción URDF del robot
│   ├── pybullet_multiagent_policy.zip      # Política entrenada para PyBullet
│   ├── test_sensors.py                     # Pruebas o comprobaciones de sensores
│   └── train.py                            # Entrenamiento en PyBullet
├── Unity/                                  # Material del simulador Unity
│   ├── results/                            # Resultados generados desde Unity
│   ├── servidor/                           # Código/recursos del servidor de comunicación
│   ├── benchmark_automatizado.py           # Automatización de benchmarks en Unity
│   ├── comparativa_simuladores_media.csv   # Comparativa agregada de simuladores
│   ├── disper_vis.py                       # Visualización de dispersión
│   ├── dispersion.py                       # Análisis de dispersión
│   ├── proyecto.zip                        # Proyecto Unity comprimido con Assets/, Packages/ y ProjectSettings/
│   └── run.py                              # Lanzador específico de Unity
├── benchmark_results_v1/                   # Resultados de benchmark, versión 1
│   ├── models/                             # Modelos guardados de la batería de benchmarks
│   ├── tb_logs/                            # Logs de TensorBoard
│   └── Bench_<simulador>_Env<N>_Steps<M>.json
├── benchmark_results_v2/                   # Resultados de benchmark, versión 2
├── benchmark_results_v3/                   # Resultados de benchmark, versión 3
├── benchmark_results_v4/                   # Resultados de benchmark, versión 4
├── benchmark_results_v5/                   # Resultados de benchmark, versión 5
├── ros2_ws/                                # Workspace de ROS 2 para Gazebo Sim
│   ├── build/                              # Artefactos de compilación de colcon
│   ├── install/                            # Instalación local del workspace
│   ├── log/                                # Logs generados por colcon/ROS 2
│   ├── src/                                # Paquetes fuente de ROS 2
│   │   ├── my_robot_control/               # Paquete de control
│   │   ├── my_robot_rl/                    # Paquete de aprendizaje por refuerzo
│   │   └── my_robot_simulation/            # Paquete de simulación
│   ├── tb_logs/                            # Logs de entrenamiento asociados a Gazebo
│   └── gazebo_marl_policy.zip              # Política entrenada para Gazebo
├── README.md                               # Documentación principal del proyecto
├── comparativa_global.py                   # Script de comparación global de resultados
├── comparativa_individual.py               # Script de comparación individual de resultados
├── generador_csv_linux.py                  # Script para generar CSV en Linux
├── matriz_benchmarks_python.csv            # Matriz de benchmarks generada desde Python
├── matriz_benchmarks_v1.csv                # Matriz de benchmarks de la versión 1
└── run.py                                  # Punto de entrada principal para MuJoCo, PyBullet y Gazebo
```


## Requisitos previos

El repositorio combina tres líneas de ejecución principales: Python para MuJoCo y PyBullet, ROS 2/Gazebo para el entorno de Gazebo y Unity en Windows. Antes de instalar o ejecutar el proyecto se recomienda disponer de:

- **Git** para clonar el repositorio público.
- **Ubuntu** para ejecutar `run.py` con los simuladores `mujoco`, `pybullet` y `gazebo`.
- **Python 3.12** para el entorno de ROS 2/Gazebo y un entorno **Conda** aislado para las dependencias Python del proyecto.
- **ROS 2 Jazzy** y **Gazebo Sim v8.10.0** para trabajar con `ros2_ws/`.
- **MuJoCo v3.4.0** y las dependencias declaradas en `MuJoCo/requeriments.txt`: `mujoco>=3.0.0`, `numpy>=1.21.0` y `opencv-python>=4.5.0`.
- **PyBullet v3.2.7** para los experimentos de `Pybullet/`.
- **Stable-Baselines3 v2.7.1**, **SuperSuit**, **PettingZoo**, **Gymnasium**, **PyTorch**, **NumPy**, **Pandas**, **TensorBoard**, **Matplotlib** y **Seaborn** para entrenamiento, evaluación y análisis de resultados.
- **CUDA** compatible con la versión de PyTorch utilizada si se quieren aprovechar recursos GPU, aunque los scripts de entrenamiento del lanzador fuerzan `device="cpu"`.
- **Windows** con **Unity Editor v6000.0.73f1 (LTS)** y **Unity ML-Agents Toolkit v4.0.3** para abrir y ejecutar los escenarios de `Unity/`.

## Instalación

### Ubuntu: MuJoCo, PyBullet y Gazebo/ROS 2

```bash
# Clonar el repositorio público
git clone https://github.com/Hispano1919/TFG-Jose-Llorens-Megias--Comparaci-n-Simuladores-Muliagente-.git
cd TFG-Jose-Llorens-Megias--Comparaci-n-Simuladores-Muliagente-

# Crear y activar un entorno Conda para los simuladores Python
conda create -n tfg-simuladores python=3.12 -y
conda activate tfg-simuladores

# Instalar dependencias base de entrenamiento y análisis
pip install gymnasium==1.2.3 numpy==2.4.4 pettingzoo==1.24.3 supersuit==3.10.0 stable-baselines3==2.7.1 pandas tensorboard matplotlib seaborn

# Instalar PyTorch con CUDA 11.8
pip install torch==2.7.1+cu118 torchaudio==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Instalar dependencias específicas de MuJoCo
pip install -r MuJoCo/requeriments.txt

# Instalar PyBullet
pip install pybullet==3.2.7
```

Para Gazebo/ROS 2, instala previamente ROS 2 Jazzy y Gazebo Sim. Después, compila el workspace incluido en el repositorio:

```bash
source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build
source install/setup.bash
cd ..
```

### Windows: Unity

1. Instalar **Unity Editor v6000.0.73f1 (LTS)**.
2. Instalar o preparar el entorno Python usado por Unity ML-Agents Toolkit v4.0.3.
3. Descomprimir el archivo `.zip` incluido en `Unity/`; dentro se conserva la estructura del proyecto de Unity con `Assets/`, `Packages/` y `ProjectSettings/`.
4. Abrir la carpeta descomprimida desde Unity Hub o desde el editor.
5. Instalar las dependencias del entorno Windows indicadas en la tabla de tecnologías si se van a ejecutar entrenamientos con ML-Agents.

## Ejecución

El punto de entrada común para entrenamiento y evaluación en Ubuntu es `run.py`, que permite seleccionar `mujoco`, `pybullet` o `gazebo` y el modo `train` o `eval`.

### Entrenamiento

```bash
# Entrenar con MuJoCo
python run.py mujoco train

# Entrenar con PyBullet indicando pasos de entrenamiento
python run.py pybullet train --timesteps 200000

# Entrenar con Gazebo/ROS 2
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
python run.py gazebo train --timesteps 50000
```

### Evaluación

```bash
# Evaluar el modelo por defecto de MuJoCo
python run.py mujoco eval

# Evaluar PyBullet con una ruta de modelo concreta, sin la extensión .zip
python run.py pybullet eval --model pybullet_multiagent_policy

# Evaluar Gazebo
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
python run.py gazebo eval --model gazebo_marl_policy
```

### Unity

La ejecución de Unity se realiza desde Windows y no pasa por `run.py`. Para abrir y ejecutar el entorno:

1. Descomprimir el `.zip` incluido en `Unity/`.
2. Abrir la carpeta descomprimida con **Unity Editor v6000.0.73f1 (LTS)** desde Unity Hub.
3. Verificar que el proyecto contiene `Assets/`, `Packages/` y `ProjectSettings/`.
4. Abrir la escena correspondiente desde `Assets/`.
5. Ejecutar la simulación desde el botón **Play** del editor o lanzar el entrenamiento con Unity ML-Agents desde el entorno Python configurado en Windows.

Ejemplo de entrenamiento con ML-Agents desde una terminal de Windows situada en el entorno del proyecto:

```powershell
mlagents-learn <ruta-al-config-yaml> --run-id <nombre-del-experimento>
```

Los entrenamientos guardan modelos en archivos `.zip` y escriben registros de TensorBoard bajo `tb_logs/<simulador>/`. Para inspeccionar las curvas de entrenamiento:

```bash
tensorboard --logdir ./tb_logs
```

## Autoría

- Autor/a: `José Llorens Megias`
- Tutor/a: `María del Pilar Arques Corrales`
- Universidad: `Universidad de Alicante`
- Curso académico: `2025-2026`

## Licencia

Copyright (c) [2026] [José Llorens Megias]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
