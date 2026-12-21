"""Estado en vivo para los visores (opción --live de evaluate_a5.py).

En cada paso escribe <carpeta>/<nombre>.json (escritura atómica, pocos KB) con:
  - la caja y la utilización,
  - cada objeto puesto: malla, posición y giro (cuaternión) del cuerpo en PyBullet,
  - el «cálculo» de la decisión que viene: los mejores candidatos de IR-BPP con su nota Q,
  - los empujones probados en el paso anterior (si hay empuje).
Las mallas se exportan una sola vez a <carpeta>/mallas/<nombre>.obj, ya en el marco del cuerpo y en
unidades del mundo (escalado ×100: 1 unidad = 1 cm), así que el visor solo aplica la pose.
No toca la simulación: solo lee. Cuesta menos de un milisegundo por paso.
"""
import json
import os
import re
import time

import numpy as np
import pybullet as p

TOP_CANDIDATOS = 12


class Live:
    def __init__(self, carpeta, nombre):
        self.dir = carpeta
        self.nombre = re.sub(r"[^A-Za-z0-9_.-]", "_", nombre)
        os.makedirs(os.path.join(carpeta, "mallas"), exist_ok=True)
        self.exportadas = set(os.listdir(os.path.join(carpeta, "mallas")))
        self.inicio = time.time()

    def _malla(self, interface, body):
        mesh = interface.meshDict[body]
        nombre = None
        for k, v in interface.shapeMap.items():
            if v[0] is mesh:
                nombre = k
                break
        if nombre is None:
            nombre = "cuerpo_%d" % body
        archivo = re.sub(r"[^A-Za-z0-9_.-]", "_", nombre) + ".obj"
        if archivo not in self.exportadas:
            ruta = os.path.join(self.dir, "mallas", archivo)
            mesh.export(ruta + ".tmp", file_type="obj")
            os.replace(ruta + ".tmp", ruta)
            self.exportadas.add(archivo)
        return archivo

    def escribir(self, env, seq, paso, terminado=False, q=None, empuje=None, extra=None):
        base = env.unwrapped
        it = base.interface
        if it is None:
            return
        escala = float(np.asarray(it.defaultScale).ravel()[0]) if getattr(it, "defaultScale", None) is not None else 1.0
        objetos = []
        nuevo = base.packedId[-1] if getattr(base, "packedId", None) else None
        for body in it.objs:
            if body not in it.meshDict:
                continue  # paredes del contenedor
            pos, orn = p.getBasePositionAndOrientation(body)
            objetos.append({"malla": self._malla(it, body), "pos": [round(v, 4) for v in pos],
                            "quat": [round(v, 5) for v in orn], "nuevo": body == nuevo})
        cand = []
        if q is not None and getattr(base, "candidates", None) is not None:
            q = np.asarray(q, dtype=float)
            ok = np.flatnonzero(np.isfinite(q))
            hm = base.space.heightmapC
            for i in ok[np.argsort(-q[ok])][:TOP_CANDIDATOS]:
                r, lx, ly = [int(v) for v in base.candidates[i][:3]]
                cx, cy = min(2 * lx, hm.shape[0] - 1), min(2 * ly, hm.shape[1] - 1)
                cand.append({"giro": r, "x": round(lx * base.resolutionAct * escala, 3),
                             "y": round(ly * base.resolutionAct * escala, 3),
                             "z": round(float(hm[cx, cy]) * escala, 3), "q": round(float(q[i]), 4)})
        estado = {
            "nombre": self.nombre, "caja": int(seq), "paso": int(paso), "terminado": bool(terminado),
            "utilizacion": round(100 * float(base.get_ratio()), 2),
            "contenedor": [round(float(v), 3) for v in np.asarray(it.bin).ravel()[:3]],
            "objetos": objetos, "candidatos": cand, "empuje": empuje,
            "siguiente": int(base.next_item_ID) if getattr(base, "next_item_ID", None) is not None else None,
            "hora": time.strftime("%Y-%m-%d %H:%M:%S"), "segundos": round(time.time() - self.inicio, 1),
        }
        if extra:
            estado.update(extra)
        ruta = os.path.join(self.dir, self.nombre + ".json")
        with open(ruta + ".tmp", "w") as f:
            json.dump(estado, f, separators=(",", ":"))
        os.replace(ruta + ".tmp", ruta)
