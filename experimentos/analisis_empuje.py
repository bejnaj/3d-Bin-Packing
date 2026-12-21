import json, glob, re, os, csv
import numpy as np
DIRS = ["+x", "-x", "+y", "-y"]; SP = [3, 10]
def load(name):
    """lista de (caja, entrada) desde json final o, si la caja no termino, desde el log verboso"""
    out = []
    for d in sorted(glob.glob("resultados/%s/t00*" % name)):
        s = int(d[-2:]); js = glob.glob(d + "/empujes_*.json")
        if js: out += [(s, e) for e in json.load(open(js[0]))]
    done = {s for s, _ in out}
    for lg in sorted(glob.glob("resultados/logs/%s/t00*.log" % name)):
        s = int(lg[-6:-4])
        if s in done: continue
        for line in open(lg):
            if line.startswith("empuje "): out.append((s, json.loads(line.split(" ", 2)[2])))
    return out
def util(name):
    r = {}
    for f in glob.glob("resultados/%s/t00*/episodios.csv" % name):
        for row in csv.DictReader(open(f)): r[int(row["secuencia"])] = (100 * float(row["util_sin_rescate"]), int(row["objetos"]))
    return r
E0 = util("E0_dev")
for name, lab in [("empuje_dev", "v1 (mapa de alturas, sin filtro)"), ("empuje_v2_hm", "HM + filtro 10°"),
                  ("empuje_v2_q", "Q + filtro, umbral 0,02 (prueba)"), ("empuje_v2_q02", "Q + filtro, umbral 0,02 (41-60)"), ("empuje_v2_q05", "Q + filtro, umbral 0,05 (41-60)")]:
    L = load(name)
    if not L: continue
    v0k = "h0" if "h0" in L[0][1] else "v0"
    pasos = [e for _, e in L if e.get(v0k) is not None]
    eleg = [e for e in pasos if e["elegido"] is not None]
    print("\n== %s: %d pasos, empujó en %d (%.0f %%)" % (lab, len(pasos), len(eleg), 100 * len(eleg) / max(1, len(pasos))))
    # desplazamiento e inclinación por velocidad, en TODAS las pruebas
    for k, v in enumerate(SP):
        dist = [t[1] for e in pasos for t in e["pruebas"][4 * k:4 * k + 4]]
        msg = "  %2d cm/s: desplazamiento mediana %.1f cm (p90 %.1f)" % (v, np.median(dist), np.percentile(dist, 90))
        tl = [t[2] for e in pasos for t in e["pruebas"][4 * k:4 * k + 4] if len(t) > 2]
        if tl: msg += "; inclina >10°: %.0f %%, >30°: %.0f %%" % (100 * np.mean(np.array(tl) > 10), 100 * np.mean(np.array(tl) > 30))
        print(msg)
    if eleg:
        sp = [SP[e["elegido"] // 4] for e in eleg]; dr = [DIRS[e["elegido"] % 4] for e in eleg]
        d = [e["pruebas"][e["elegido"]][1] for e in eleg]
        print("  elegidos: %d a 3 cm/s, %d a 10 cm/s; direcciones %s; desplazamiento mediana %.1f cm" % (sp.count(3), sp.count(10), {x: dr.count(x) for x in DIRS}, np.median(d)))
        if v0k == "v0" and eleg[0].get("crit") == "q":
            g = [e["pruebas"][e["elegido"]][0] - e["v0"] for e in eleg]
            print("  ganancia de nota Q esperada: mediana %.3f, max %.3f" % (np.median(g), max(g)))
    U = util(name)
    for s in sorted(U):
        e0 = E0.get(s, (float("nan"), 0))
        n = sum(1 for c, e in L if c == s and e.get(v0k) is not None and e["elegido"] is not None)
        print("  caja %d: %.1f %% con %d objetos (IR-BPP %.1f %% con %d), empujones %d" % (s, U[s][0], U[s][1], e0[0], e0[1], n))
