"""Decidir con 13 medidas de la caja y pesos aprendidos sin fisica (experimentos/geometria/motor.c), dentro del entorno de IR-BPP."""
import ctypes
import os

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experimentos", "geometria")
_F = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")


class Geometry:
    def __init__(self, data, weights):
        self.lib = ctypes.CDLL(os.path.join(HERE, "motor.so"))
        self.lib.cargar.argtypes = [ctypes.c_char_p]
        self.lib.decidir.argtypes = [_F, ctypes.c_int, _F, ctypes.c_float, _F]
        self.lib.cargar(data.encode())
        self.w = np.array(weights, np.float32)
        assert len(self.w) == 13

    def choose(self, b):
        """Deja el lugar elegido como candidato 0 y devuelve 0; None si no cabe en ninguna parte."""
        h, out = np.ascontiguousarray(100 * b.space.heightmapC, np.float32), np.zeros(4, np.float32)
        if not self.lib.decidir(h, int(b.next_item_ID), self.w, float(b.get_ratio()), out):
            return None
        r, x, y = int(out[0]), int(out[1]) // 2, int(out[2]) // 2
        z = b.space.posZmap[r, x, y]
        if not b.space.naiveMask[r, x, y] or (abs(100 * z - out[3]) > 0.05 and not (out[3] == 0 and z <= 0)):
            raise RuntimeError("motor.c e IR-BPP no coinciden: %s, altura %.4f cm" % (out, 100 * z))
        b.candidates[0] = (r, x, y, z, 1)
        return 0
