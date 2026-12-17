"""Fisica local: al soltar un objeto se mueven el y los que toca; los demas quedan fijos.

capas = cuantos contactos en cadena se sueltan: 0 = solo el nuevo, 1 = los que toca, 2 = tambien los que tocan esos...
Los contactos se revisan mientras cae (cada `cada` pasos), asi que tambien despierta a los que golpea despues.
Los criterios para terminar son los de IR-BPP (simulateToQuasistatic).
"""
import contextlib

import numpy as np
import pybullet as p


def simulate(interface, new, capas, cada=10, linearTol=0.01, angularTol=0.01, batch=1.0, dt=0.01, maxBatch=5, fijar_al_final=True, stats=None):
    """Supone que los demas objetos de interface.objs estan fijos o los fija; devuelve lo mismo que IR-BPP."""
    masa = interface.__dict__.setdefault("_masas", {})
    for b in interface.objs:
        if b not in masa:
            masa[b] = p.getDynamicsInfo(b, -1)[0]
        if b != new:
            _fijar(b)
    objs, capa = set(interface.objs), {new: 0}

    def despertar():
        cola = sorted(capa, key=capa.get)
        for b in cola:  # crece mientras se recorre: cadena completa en una revision
            if capa[b] >= capas:
                continue
            for c in p.getContactPoints(bodyA=b) or ():
                o = c[2] if c[1] == b else c[1]
                if o in objs and c[8] < 0.02 and (o not in capa or capa[o] > capa[b] + 1):
                    if o not in capa:
                        p.changeDynamics(o, -1, mass=masa[o])
                        cola.append(o)
                    capa[o] = capa[b] + 1

    ok, n = True, int(batch / dt)
    for _ in range(maxBatch):
        for i in range(n):
            p.stepSimulation()
            if capas and i % cada == 0:
                despertar()
        lin, ang = p.getBaseVelocity(new)
        lo, hi = interface.get_wraped_AABB(new)
        mid = (np.asarray(lo) + np.asarray(hi)) / 2
        if mid[0] <= 0 or mid[0] >= interface.bin[0] or mid[1] <= 0 or mid[1] >= interface.bin[1] or mid[2] <= 0:
            ok = False
            break
        if np.dot(lin, lin) <= linearTol ** 2 and np.dot(ang, ang) <= angularTol ** 2:
            break
    if stats is not None:
        stats.append(len(capa))
    if fijar_al_final:
        for b in capa:
            _fijar(b)
    return True, ok


def _fijar(b):
    p.resetBaseVelocity(b, [0, 0, 0], [0, 0, 0])
    p.changeDynamics(b, -1, mass=0.0)


@contextlib.contextmanager
def local_trial(interface, capas, stats=None):
    """Solo dentro del `with`, step() usa la fisica local. Al salir devuelve las masas."""
    antes = {b: p.getDynamicsInfo(b, -1)[0] for b in interface.objs}
    interface.simulateToQuasistatic = lambda givenId=None, **k: simulate(interface, givenId, capas, stats=stats, **k)
    try:
        yield
    finally:
        del interface.simulateToQuasistatic
        interface.__dict__.pop("_masas", None)
        for b, m in antes.items():
            p.changeDynamics(b, -1, mass=m)
