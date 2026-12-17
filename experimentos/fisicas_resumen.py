import csv, sys
from collections import defaultdict
from statistics import mean, median
for f in sys.argv[1:]:
    d = defaultdict(dict)
    for r in csv.DictReader(open(f)): d[(r["caja"], r["objeto_n"])][r["modo"]] = r
    d = [x for x in d.values() if len(x) == 7]
    print("==", f, len(d), "estados")
    for m in d[0]:
        g = lambda k: [float(x[m][k]) for x in d if x[m][k] not in ("", "nan")]
        s, c = g("seg"), [float(x["completa"]["seg"]) for x in d]
        print("%-18s %6.2f s (%4.1fx) | mapa distinto media %.3f mediana %.3f cm | altura media %+.3f | nuevo %.3f cm | validez distinta %d | movidos %s" % (
            m, mean(s), sum(c) / sum(s), mean(g("dif_mapa_cm")), median(g("dif_mapa_cm")), mean(g("dif_alt_media_cm")), median(g("dif_nuevo_cm")),
            sum(x[m]["valido"] != x["completa"]["valido"] for x in d), "%.1f" % mean(g("movidos")) if g("movidos") else "-"))
