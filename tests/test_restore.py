"""Prueba que guardar/restaurar el estado deja la fisica igual que antes.

No necesita datasets ni modelos: arma un entorno minimo con cajas de PyBullet.
Correr desde la raiz del repositorio, con el entorno conda activo:

    python tests/test_restore.py
"""

import os
import sys

import numpy as np
import pybullet as p

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from a5.lookahead import free_state, restore_state, save_state  # noqa: E402


class _Interface:
    def __init__(self):
        self.objs, self.objsDynamic, self.meshDict = [], [], {}

    def add_box(self, pos, half=0.03):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3)
        body = p.createMultiBody(baseMass=1.0, baseCollisionShapeIndex=col, basePosition=pos)
        self.objs.append(body)
        self.objsDynamic.append(body)
        self.meshDict[body] = None
        return body


class _Space:
    def __init__(self):
        self.heightmapC = np.zeros((32, 32))
        self.item_idx = 0
        self.scene = []
        self.posZmap = np.zeros((8, 16, 16))
        self.posZValid = np.zeros((8, 16, 16))
        self.naiveMask = np.zeros((8, 16, 16))


class _Creator:
    def __init__(self):
        self.item_list = [3, 7]
        self.item_index = 2


class FakeEnv:
    """Lo minimo que save_state/restore_state leen de PackingGame."""

    def __init__(self):
        self.interface = _Interface()
        self.space = _Space()
        self.item_creator = _Creator()
        self.item_vec = np.zeros((1000, 9))
        self.item_idx = 0
        self.packed, self.packedId = [], []
        self.id = None
        self.next_item_ID = 3
        self.next_item_vec = np.zeros(9)
        self.candidates = np.zeros((500, 5))

    def step(self):
        """Agrega un objeto encima, simula, y actualiza el estado de Python."""
        body = self.interface.add_box([0.0, 0.0, 0.25])
        for _ in range(240):
            p.stepSimulation()
        self.space.heightmapC += 0.05
        self.item_idx += 1
        self.packedId.append(body)
        self.item_creator.item_list.pop(0)
        self.item_creator.item_index += 1


def poses(env):
    return {b: p.getBasePositionAndOrientation(b) for b in env.interface.objs}


def main():
    p.connect(p.DIRECT)
    p.setGravity(0, 0, -10)
    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=p.createCollisionShape(
        p.GEOM_BOX, halfExtents=[1, 1, 0.01]), basePosition=[0, 0, -0.01])

    env = FakeEnv()
    for x in (-0.07, 0.0, 0.07):
        env.interface.add_box([x, 0.0, 0.03])
    for _ in range(240):
        p.stepSimulation()

    before = poses(env)
    n_bodies = p.getNumBodies()
    snap = save_state(env)
    env.step()
    assert p.getNumBodies() == n_bodies + 1
    restore_state(env, snap)
    free_state(snap)

    after = poses(env)
    assert p.getNumBodies() == n_bodies, "quedaron cuerpos de la prueba"
    assert env.interface.objs == list(before.keys())
    assert env.item_idx == 0 and env.packedId == []
    assert env.item_creator.item_list == [3, 7] and env.item_creator.item_index == 2
    assert float(env.space.heightmapC.max()) == 0.0
    err = max(np.abs(np.subtract(before[b][0], after[b][0])).max() for b in before)
    assert err < 1e-9, "las posiciones cambiaron: {}".format(err)

    # Repetir para comprobar que la simulacion sigue igual despues de restaurar.
    snap = save_state(env)
    env.step()
    pos_a = poses(env)
    restore_state(env, snap)
    free_state(snap)
    snap = save_state(env)
    env.step()
    pos_b = poses(env)
    restore_state(env, snap)
    free_state(snap)
    diff = max(np.abs(np.subtract(pos_a[b][0], pos_b[b][0])).max() for b in pos_a if b in pos_b)
    print("Diferencia maxima entre dos pruebas identicas: {:.2e} m".format(diff))
    assert diff < 1e-6, "la simulacion no es repetible tras restaurar"

    p.disconnect()
    print("OK: guardar/restaurar funciona")


if __name__ == "__main__":
    main()
