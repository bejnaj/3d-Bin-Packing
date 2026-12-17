"""Prueba experimentos/ajustar_red.py con fisica congelada y pocos objetos (unos minutos, CPU).
1) Sin pasos de aprendizaje la red guardada es igual a la original. 2) Con aprendizaje cambia, sin valores raros.
3) Cortado y reanudado sigue donde quedo, con la memoria intacta y cajas completas.
Uso (raiz): CUDA_VISIBLE_DEVICES= python tests/test_ajuste.py
"""
import os, shutil, subprocess, sys
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experimentos"))
BASE = os.path.join(ROOT, "IR-BPP/models/kitchen_online.pt")


def correr(nombre, *extra):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "experimentos/ajustar_red.py"), "--nombre", nombre, "--procesos", "2",
                        "--dataset", "kitchen", "--locmodel", BASE, "--resolutionA", "0.02", "--resolutionH", "0.01",
                        "--only-simulate-current", *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert r.returncode == 0, r.stdout[-3000:]
    return r.stdout


def dif(a, b):  # los "epsilon" son el ruido sorteado, que no se usa al evaluar
    return max(float((a[k] - b[k]).abs().max()) for k in a if "epsilon" not in k)


def estado(nombre):
    return torch.load(os.path.join(ROOT, "resultados", nombre, "estado.pt"), map_location="cpu")


base = torch.load(BASE, map_location="cpu")
for n in ("prueba_ajuste_0", "prueba_ajuste_1"):
    shutil.rmtree(os.path.join(ROOT, "resultados", n), ignore_errors=True)
correr("prueba_ajuste_0", "--objetos", "150", "--llenar", "100000")
e = estado("prueba_ajuste_0")
assert e["pasos"] == 0 and dif(torch.load(os.path.join(ROOT, "resultados/prueba_ajuste_0/red_000150.pt")), base) == 0
print("1) sin aprender: red identica, %d objetos" % e["objetos"])

op = ("--objetos", "400", "--llenar", "200", "--cada", "8")
correr("prueba_ajuste_1", *op, "--hasta", "260")
a = estado("prueba_ajuste_1")
assert a["pasos"] > 0 and 0 < dif(a["red"], base) < 0.01, dif(a["red"], base)
for m in a["memorias"]:  # cajas completas: cada una parte en 0 y termina en terminal
    t, nt = m["timesteps"].reshape(-1).numpy(), m["nonterminals"].reshape(-1).numpy()
    assert nt[-1] == 0 and (t[1:][nt[:-1] == 0] == 0).all() and (np.diff(t)[nt[:-1] == 1] == 1).all()
print("2) aprende: %d pasos, mayor cambio de un peso %.5f; memoria con cajas completas" % (a["pasos"], dif(a["red"], base)))

s = correr("prueba_ajuste_1", *op)
b = estado("prueba_ajuste_1")
assert "REANUDA en %d objetos, %d pasos" % (a["objetos"], a["pasos"]) in s
assert b["objetos"] >= 400 and b["pasos"] > a["pasos"] and b["arranques"] == 2
for x, y in zip(a["memorias"], b["memorias"]):
    n = len(x["states"])
    assert torch.equal(x["states"], y["states"][:n]) and torch.equal(x["actions"], y["actions"][:n])
assert b["adam"]["state"][0]["step"] == b["pasos"]
print("3) reanuda: %d -> %d objetos, %d -> %d pasos; memoria anterior intacta" % (a["objetos"], b["objetos"], a["pasos"], b["pasos"]))
print("TODO BIEN")
