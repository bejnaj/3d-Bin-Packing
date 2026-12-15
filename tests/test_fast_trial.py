"""Prueba que fast_trial congela durante la prueba y despues deja todo como estaba.

    python tests/test_fast_trial.py
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pybullet as p

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from a5.lookahead import fast_trial  # noqa: E402


class Interface:
    bin = np.array([1.0, 1.0, 1.0])

    def __init__(self):
        self.objs = []
        self.steps_full = 0

    def add(self, pos):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.04, 0.03])
        # useMaximalCoordinates, como IR-BPP
        b = p.createMultiBody(1.5, col, basePosition=pos, useMaximalCoordinates=True)
        self.objs.append(b)
        return b

    def get_wraped_AABB(self, b, inner=True):
        return [np.array(x) for x in p.getAABB(b)]

    def simulateToQuasistatic(self, givenId=None, **_):
        self.steps_full += 1
        return True, True


def main():
    p.connect(p.DIRECT)
    p.setGravity(0, 0, -10)
    itf = Interface()
    env = SimpleNamespace(interface=itf)
    old = itf.add([0.3, 0.3, 0.8])
    before = p.getDynamicsInfo(old, -1)
    state = p.saveState()
    z0 = p.getBasePositionAndOrientation(old)[0][2]

    for _ in range(20):
        p.stepSimulation()
    z_ref = p.getBasePositionAndOrientation(old)[0][2]
    p.restoreState(stateId=state)

    with fast_trial(env, freeze=True, max_steps=20):
        new = itf.add([0.7, 0.7, 0.8])
        assert itf.simulateToQuasistatic(givenId=new, linearTol=0.01, angularTol=0.01) == (True, True)
        assert abs(p.getBasePositionAndOrientation(old)[0][2] - z0) < 1e-9, "el objeto congelado se movio"
        assert p.getBasePositionAndOrientation(new)[0][2] < 0.8 - 1e-3, "el objeto nuevo no cayo"
    assert itf.steps_full == 0
    itf.simulateToQuasistatic()
    assert itf.steps_full == 1, "no se devolvio la simulacion completa"

    p.removeBody(new)
    itf.objs.remove(new)
    p.restoreState(stateId=state)
    after = p.getDynamicsInfo(old, -1)
    assert np.allclose(before[0], after[0]) and np.allclose(before[2], after[2]), (before, after)
    for _ in range(20):
        p.stepSimulation()
    z = p.getBasePositionAndOrientation(old)[0][2]
    assert abs(z - z_ref) < 1e-9, ("el objeto no vuelve a caer igual", z, z_ref)
    print("OK: congela, corta y devuelve masa, inercia y movimiento")


if __name__ == "__main__":
    main()
