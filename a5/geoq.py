"""Elegir entre los candidatos de IR-BPP con la nota Q de la red mas las 13 medidas de la caja (motor.c).

nota = w[0] * Q + suma(w[1:] * medidas). Con w = (1, 0, ..., 0) es IR-BPP exacto.
"""
import ctypes
import os

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experimentos", "geometria")
NF = 13
_F = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_I = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")


class GeoQ:
    def __init__(self, data, weights=None):
        self.lib = ctypes.CDLL(os.path.join(HERE, "motor.so"))
        self.lib.cargar.argtypes = [ctypes.c_char_p]
        self.lib.medidas_lote.argtypes = [_F, ctypes.c_int, ctypes.c_int, _I, ctypes.c_float, _F, _I]
        self.lib.cargar(data.encode())
        self.w = None if weights is None else self.set_weights(weights)

    def set_weights(self, weights):
        self.w = np.array(weights, np.float64)
        assert len(self.w) == NF + 1
        return self.w

    def features(self, b, idx):
        """Medidas (len(idx) x 13) de los candidatos idx del entorno b."""
        c = b.candidates[idx]
        rxy = np.ascontiguousarray(np.stack([c[:, 0], 2 * c[:, 1], 2 * c[:, 2]], 1).astype(np.int32))
        h = np.ascontiguousarray(100 * b.space.heightmapC, np.float32)
        f = np.zeros((len(idx), NF), np.float32)
        ok = np.zeros(len(idx), np.int32)
        self.lib.medidas_lote(h, int(b.next_item_ID), len(idx), rxy, float(b.get_ratio()), f, ok)
        return f, ok.astype(bool)

    def choose(self, b, q):
        """q: notas de la red (numpy, -inf = no valido). Devuelve el indice del candidato."""
        idx = np.flatnonzero(np.isfinite(q))
        if len(idx) == 0 or not self.w[1:].any():
            return int(np.argmax(q))
        f, ok = self.features(b, idx)
        s = self.w[0] * q[idx] + f.astype(np.float64) @ self.w[1:]
        s[~ok] = -np.inf
        return int(idx[np.argmax(s)])
