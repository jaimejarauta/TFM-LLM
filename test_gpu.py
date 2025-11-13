#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ==========================================================
# Diagnóstico de GPU NVIDIA para Python (CUDA)
# ==========================================================
# Este script comprueba:
# 1) Si el sistema reconoce tu GPU (driver/CUDA)
# 2) Si Python la detecta en diferentes librerías (PyTorch, TensorFlow, CuPy, Numba)
# 3) Si se puede usar (pruebas cortas de cálculo y verificación de resultados)
# 4) Rendimiento comparado CPU vs GPU en una operación simple (matmul)
#
# Uso:
#   python gpu_diagnostico.py
#
# ==========================================================

import os
import sys
import time
import subprocess
from textwrap import indent


def hrule():
    print("\n" + "=" * 70 + "\n")


def try_run(cmd):
    try:
        p = subprocess.run(cmd, shell=True, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as e:
        return 1, "", str(e)


def banner(t):
    print("\n--- " + t + " " + "-" * (60 - len(t)) + "\n")


def fmt_bool(x):
    return "OK" if x else "FAIL"


def pretty_duration(sec):
    if sec < 1e-3:
        return f"{sec * 1e6:.0f} us"
    elif sec < 1:
        return f"{sec * 1e3:.2f} ms"
    else:
        return f"{sec:.2f} s"


def check_nvidia_smi():
    banner("Comprobación del sistema (nvidia-smi)")
    rc, out, err = try_run("nvidia-smi --query-gpu=name,driver_version,cuda_version,memory.total --format=csv,noheader 2>&1")
    if rc == 0 and out:
        print("nvidia-smi detectado:", fmt_bool(True))
        print("GPUs detectadas y detalles:\n" + indent(out, "  "))
        return True
    else:
        rc2, out2, err2 = try_run("nvidia-smi -L 2>&1")
        if rc2 == 0 and out2:
            print("nvidia-smi detectado pero consulta detallada falló:", fmt_bool(True))
            print(indent(out2, "  "))
            return True
        else:
            print("nvidia-smi no detectado o no funcional:", fmt_bool(False))
            if err or out:
                print(indent(err or out, "  "))
            print("Posibles causas:")
            print("  - Drivers NVIDIA no instalados o desactualizados")
            print("  - CUDA Toolkit ausente o incompatible")
            print("  - Si usas WSL, asegúrate de habilitar GPU en WSL")
            return False


def check_pytorch():
    banner("PyTorch")
    try:
        import torch

        print(f"PyTorch versión: {torch.__version__}")
        print(f"Compilado con CUDA: {torch.version.cuda}")
        has_cuda = torch.cuda.is_available()
        print(f"torch.cuda.is_available(): {has_cuda}")
        if has_cuda:
            n = torch.cuda.device_count()
            print(f"GPUs visibles por PyTorch: {n}")
            for i in range(n):
                print(f"  [{i}] {torch.cuda.get_device_name(i)}")

        N = 1024
        A = torch.randn(N, N)
        B = torch.randn(N, N)

        t0 = time.perf_counter()
        C_cpu = A @ B
        t1 = time.perf_counter()

        if has_cuda:
            device = torch.device("cuda:0")
            A_gpu = A.to(device)
            B_gpu = B.to(device)
            torch.cuda.synchronize()
            tg0 = time.perf_counter()
            C_gpu = A_gpu @ B_gpu
            torch.cuda.synchronize()
            tg1 = time.perf_counter()
            C_back = C_gpu.to("cpu")
            max_abs = (C_cpu - C_back).abs().max().item()
            print(f"Diferencia CPU-GPU: {max_abs:.3e}")
            print(f"Tiempo CPU: {pretty_duration(t1 - t0)} | GPU: {pretty_duration(tg1 - tg0)}")
            return has_cuda and max_abs < 1e-3
        else:
            print(f"Tiempo CPU: {pretty_duration(t1 - t0)}")
            return False
    except ImportError:
        print("PyTorch no instalado. Instala con:")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cu124")
        return False
    except Exception as e:
        print("Error en PyTorch:", e)
        return False


def check_tensorflow():
    banner("TensorFlow")
    try:
        import tensorflow as tf
        import numpy as np

        print(f"TensorFlow versión: {tf.__version__}")
        gpus = tf.config.list_physical_devices("GPU")
        print(f"GPUs visibles: {len(gpus)}")
        for g in gpus:
            print(f"  - {g}")

        N = 1024
        A = np.random.randn(N, N).astype("float32")
        B = np.random.randn(N, N).astype("float32")

        with tf.device("/CPU:0"):
            t0 = time.perf_counter()
            C_cpu = tf.matmul(A, B).numpy()
            t1 = time.perf_counter()

        ok = False
        if gpus:
            with tf.device("/GPU:0"):
                tg0 = time.perf_counter()
                C_gpu = tf.matmul(A, B).numpy()
                tg1 = time.perf_counter()
            max_abs = float(np.max(np.abs(C_cpu - C_gpu)))
            print(f"Diferencia CPU-GPU: {max_abs:.3e}")
            print(f"Tiempo CPU: {pretty_duration(t1 - t0)} | GPU: {pretty_duration(tg1 - tg0)}")
            ok = max_abs < 1e-3
        else:
            print(f"Tiempo CPU: {pretty_duration(t1 - t0)}")

        return bool(gpus) and ok
    except ImportError:
        print("TensorFlow no instalado. Usa versión con soporte GPU.")
        return False
    except Exception as e:
        print("Error en TensorFlow:", e)
        return False


def check_cupy():
    banner("CuPy")
    try:
        import cupy as cp
        import numpy as np

        print(f"CuPy versión: {cp.__version__}")
        dev = cp.cuda.Device()
        name = cp.cuda.runtime.getDeviceProperties(dev.id)["name"]
        if isinstance(name, bytes):
            name = name.decode()
        print(f"GPU activa: {dev.id} - {name}")

        N = 200000
        x = np.random.rand(N).astype("float32")
        y = np.random.rand(N).astype("float32")

        t0 = time.perf_counter()
        s_cpu = float((x * y + 2.0).sum())
        t1 = time.perf_counter()

        xg = cp.asarray(x)
        yg = cp.asarray(y)
        cp.cuda.Stream.null.synchronize()
        tg0 = time.perf_counter()
        s_gpu = float(cp.sum(xg * yg + 2.0).get())
        cp.cuda.Stream.null.synchronize()
        tg1 = time.perf_counter()

        max_abs = abs(s_cpu - s_gpu)
        print(f"Diferencia CPU-GPU: {max_abs:.3e}")
        print(f"Tiempo CPU: {pretty_duration(t1 - t0)} | GPU: {pretty_duration(tg1 - tg0)}")
        return max_abs < 1e-3
    except ImportError:
        print("CuPy no instalado. Instala con:")
        print("  pip install cupy-cuda12x")
        return False
    except Exception as e:
        print("Error en CuPy:", e)
        return False


def check_numba():
    banner("Numba CUDA")
    try:
        from numba import cuda
        import numpy as np

        avail = cuda.is_available()
        print(f"cuda.is_available(): {avail}")
        if not avail:
            print("Numba no detecta la GPU.")
            return False

        @cuda.jit
        def saxpy(a, x, y, out):
            i = cuda.grid(1)
            if i < x.size:
                out[i] = a * x[i] + y[i]

        N = 500000
        a = 2.5
        x = np.random.rand(N).astype("float32")
        y = np.random.rand(N).astype("float32")

        t0 = time.perf_counter()
        out_cpu = a * x + y
        t1 = time.perf_counter()

        d_x = cuda.to_device(x)
        d_y = cuda.to_device(y)
        d_out = cuda.device_array_like(x)
        threads = 256
        blocks = (N + threads - 1) // threads

        cuda.synchronize()
        tg0 = time.perf_counter()
        saxpy[blocks, threads](a, d_x, d_y, d_out)
        cuda.synchronize()
        tg1 = time.perf_counter()

        out_gpu = d_out.copy_to_host()
        max_abs = float(np.max(np.abs(out_cpu - out_gpu)))
        print(f"Diferencia CPU-GPU: {max_abs:.3e}")
        print(f"Tiempo CPU: {pretty_duration(t1 - t0)} | GPU: {pretty_duration(tg1 - tg0)}")
        return max_abs < 1e-5
    except ImportError:
        print("Numba no instalado. Instala con: pip install numba")
        return False
    except Exception as e:
        print("Error en Numba:", e)
        return False


def main():
    hrule()
    print("DIAGNOSTICO CUDA / GPU NVIDIA PARA PYTHON")
    hrule()

    sys_ok = check_nvidia_smi()
    hrule()

    results = {"PyTorch": check_pytorch(), "TensorFlow": check_tensorflow(), "CuPy": check_cupy(), "Numba": check_numba()}

    hrule()
    print("RESUMEN:")
    for k, v in results.items():
        print(f"  {k:12s}: {fmt_bool(v)}")

    print("\nSi todo es FAIL, revisa drivers o versión de CUDA.")
    print("Si nvidia-smi funciona pero las librerías no, reinstala versiones con CUDA compatible.")


if __name__ == "__main__":
    main()
