"""Desde el mismo estado, suelta el mismo objeto con varias formas de simular y las compara con la fisica completa.
«completa otra vez» mide el piso de ruido: guardar y restaurar no repite exacto la fisica (es caotica).
Uso: python experimentos/comparar_fisicas.py SALIDA.csv DESDE HASTA CADA --dataset kitchen --locmodel ... (opciones de IR-BPP)"""
import contextlib, csv, os, sys, time
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sal, d, e, cada = os.path.abspath(sys.argv[1]), *map(int, sys.argv[2:5])
resto = sys.argv[5:]; resto = [os.path.abspath(v) if resto[i-1] == "--locmodel" else v for i, v in enumerate(resto)]
os.chdir(os.path.join(R, "IR-BPP")); sys.path[:0] = [R, os.getcwd()]; sys.argv = [sys.argv[0], "--evaluate"] + resto
import gym, torch, pybullet as p  # noqa: E402
from agent import Agent  # noqa: E402
from arguments import get_args  # noqa: E402
from tools import get_mask_from_state, registration_envs  # noqa: E402
from a5.lookahead import fast_trial, free_state, q_values, restore_state, save_state  # noqa: E402
from a5.local_physics import local_trial  # noqa: E402

registration_envs(); args = get_args(); args.elementWise = False; args.device = torch.device("cpu"); torch.set_num_threads(1)
env = gym.make(args.envName, args=args); b = env.unwrapped
args.action_space, args.level, args.model = env.action_space.n, "location", args.locmodel
dqn = Agent(args); dqn.online_net.eval()


@contextlib.contextmanager
def solver(tipo, it):
    p.setPhysicsEngineParameter(constraintSolverType=tipo, numSolverIterations=it, globalCFM=0.0001)
    try: yield
    finally: p.setPhysicsEngineParameter(constraintSolverType=p.CONSTRAINT_SOLVER_LCP_PGS, numSolverIterations=10, globalCFM=0.0001)


vivos = []
MODOS = [("completa", lambda: contextlib.nullcontext()), ("completa otra vez", lambda: contextlib.nullcontext()),
         ("fijos", lambda: fast_trial(env, freeze=True)), ("local 1", lambda: local_trial(b.interface, 1, vivos)),
         ("local 2", lambda: local_trial(b.interface, 2, vivos)), ("local 3", lambda: local_trial(b.interface, 3, vivos)),
         ("solver rapido", lambda: solver(p.CONSTRAINT_SOLVER_LCP_SI, 50))]
f = open(sal, "w", newline=""); w = csv.writer(f)
w.writerow(["caja", "objeto_n", "modo", "seg", "valido", "dif_mapa_cm", "dif_alt_media_cm", "dif_nuevo_cm", "movidos"])
for s in range(d, e + 1):
    if b.interface is not None: b.interface.close(); b.interface = None
    st, done, n = env.reset(index=s), False, 0
    while not done:
        t = torch.FloatTensor(st).reshape(1, -1); a = int(q_values(dqn, t, get_mask_from_state(t, args, 1)).argmax())
        if n % cada == cada - 1 and b.space.naiveMask.sum() > 0:
            snap, ref = save_state(env), None
            for nombre, ctx in MODOS:
                del vivos[:]
                with ctx():
                    t0 = time.perf_counter(); _, _, _, info = env.step(a); seg = time.perf_counter() - t0
                    h = b.space.heightmapC.copy(); pos = np.array(p.getBasePositionAndOrientation(b.id)[0]) if info["Valid"] else np.full(3, np.nan)
                restore_state(env, snap)
                if ref is None: ref = (h, pos)
                w.writerow([s, n + 1, nombre, round(seg, 3), int(info["Valid"]), round(100 * np.abs(h - ref[0]).mean(), 4),
                            round(100 * (h.mean() - ref[0].mean()), 4), round(float(np.linalg.norm(pos - ref[1])), 4), vivos[0] if vivos else ""])
            free_state(snap); f.flush()
        st, _, done, _ = env.step(a); n += 1
    print("caja", s, n, "objetos", flush=True)
print("FIN")
