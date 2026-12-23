"""Evalua IR-BPP con y sin A5 ("probar antes de soltar") en las mismas secuencias.

Uso (desde la raiz de este repositorio, con el entorno conda activo):

  # IR-BPP original, 20 secuencias de prueba
  python evaluate_a5.py --k 1 --episodes 20 \
      --locmodel IR-BPP/models/kitchen.pt --dataset kitchen

  # A5 con 5 candidatos y regla de mapa de alturas
  python evaluate_a5.py --k 5 --value heightmap --episodes 200 \
      --locmodel IR-BPP/models/kitchen.pt --dataset kitchen

  # Prueba de sanidad: k=1 pero simulando y restaurando (debe igualar a k=1)
  python evaluate_a5.py --k 1 --force-trial --episodes 20 ...

Los argumentos de IR-BPP (--dataset, --locmodel, --device, --resolutionA, ...)
se pasan igual que en su main.py. Los de A5 son los de este archivo.
Resultados: carpeta resultados/<nombre>/ con episodios.csv y resumen.json.
"""

import argparse
import contextlib
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
IRBPP_DIR = os.path.join(ROOT, "IR-BPP")


def parse_a5_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--k", type=int, default=1, help="Candidatos a probar (1 = IR-BPP original)")
    parser.add_argument("--rank", choices=["q", "height"], default="q",
                        help="Como elegir los K candidatos: por Q de la red o por altura (baseline simple)")
    parser.add_argument("--value", choices=["none", "heightmap", "q"], default="heightmap",
                        help="Como puntuar el contenedor resultante")
    parser.add_argument("--beta", type=float, default=1.0, help="Peso de la rugosidad en --value heightmap")
    parser.add_argument("--samples", type=int, default=3, help="Objetos al azar para --value q")
    parser.add_argument("--force-trial", action="store_true",
                        help="Simular y restaurar aunque k=1 (prueba de sanidad)")
    parser.add_argument("--void-weight", type=float, default=0.0,
                        help="Restar a la nota de la red este peso x 10 x el hueco tapado que deja cada "
                             "candidato (geometria, sin simular). 0 = no usar")
    parser.add_argument("--rot-avg", action="store_true",
                        help="Promediar la nota de la red con la caja vista en 4 giros (sin simular)")
    parser.add_argument("--rollouts", type=int, default=0,
                        help="Futuros al azar por candidato, jugados por la red hasta llenar la caja (0 = no usar)")
    parser.add_argument("--rollout-horizon", type=int, default=0,
                        help="Cortar cada futuro tras estos objetos y sumar el valor de la red (0 = hasta el final)")
    parser.add_argument("--rollout-min-t", type=float, default=0.0,
                        help="Cambiar la eleccion de la red solo si la mejora supera esto por su error estandar")
    parser.add_argument("--rescue", type=int, default=0,
                        help="Cuando IR-BPP cerraria la caja, buscar lugar con grilla de 1 cm y estos giros "
                             "(multiplo de 8, p. ej. 32; 0 = no usar)")
    parser.add_argument("--rearrange", type=int, default=0,
                        help="Con --rescue: si el objeto no cabe ni con el rescate, mover uno ya puesto a otro lugar "
                             "(a5/rearrange.py), probando hasta estas opciones con la fisica (0 = no usar)")
    parser.add_argument("--solo-asentar", action="store_true",
                        help="Control de --rearrange: en vez de mover un objeto, solo dejar asentar la caja y reintentar")
    parser.add_argument("--asentar-primero", action="store_true",
                        help="Con --rearrange: primero dejar asentar y reintentar; si no cabe, mover un objeto")
    parser.add_argument("--fine", action="store_true",
                        help="La red elige tambien entre lugares de la grilla de 1 cm (con --k 1, sin --refine)")
    parser.add_argument("--faces", choices=["q", "low"], default=None,
                        help="Elegir tambien la cara de apoyo: q = la red, low = la pose que queda mas abajo "
                             "(con --k 1; cambia las reglas de IR-BPP)")
    parser.add_argument("--faces-min", type=float, default=0.05, help="Probabilidad minima de una pose estable")
    parser.add_argument("--geo-weights", default=None,
                        help="Decidir con 13 medidas de la caja en vez de la red: archivo con la linea PESOS de motor.c")
    parser.add_argument("--geoq-weights", default=None,
                        help="Archivo con una linea 'PESOS w1..w13': nota = Q de la red + pesos x medidas (a5/geoq.py)")
    parser.add_argument("--geo-data", default=None, help="Datos del conjunto para motor.c (exportar.py)")
    parser.add_argument("--physics", choices=["full", "fast", "local", "none"], default="full",
                        help="full = la de IR-BPP; fast = mueve todo con otro calculo de contactos; local = mueve solo el "
                             "objeto nuevo y 2 capas de contactos; none = queda donde topa, sin moverse. Las tres ultimas son para probar ideas, no para el resultado final")
    parser.add_argument("--fix-clouds", action="store_true",
                        help="Corregir las nubes de puntos que no calzan con la malla (50 objetos concavos de Kitchen)")
    parser.add_argument("--refine", action="store_true",
                        help="Afinar el lugar elegido (1 cm y giros de 11,25 grados) para apoyar mas abajo")
    parser.add_argument("--refine-log", action="store_true",
                        help="Con --refine: simular tambien el lugar original y guardar la comparacion")
    parser.add_argument("--trial-freeze", action="store_true",
                        help="Pruebas rapidas: los objetos ya puestos quedan fijos (el soltado real no cambia)")
    parser.add_argument("--trial-max-steps", type=int, default=0,
                        help="Pruebas rapidas: tope de pasos de fisica por prueba (0 = completa)")
    parser.add_argument("--push-speeds", default="",
                        help="Empujar tras colocar: velocidades a probar, p. ej. 2,6 (mundo x100: 1 = 1 cm/s; vacio = no empujar)")
    parser.add_argument("--push-min-gain", type=float, default=0.05,
                        help="Con --push-speeds: mejora minima frente a no empujar (hm: m por celda de 1 cm2, 0,05 = 5 cm3; q: nota Q)")
    parser.add_argument("--push-crit", default="hm", choices=["hm", "q"],
                        help="Con --push-speeds: hm = bajar el mapa de alturas (v1); q = mejor nota Q del objeto siguiente (v2)")
    parser.add_argument("--push-max-tilt", type=float, default=None,
                        help="Con --push-speeds: descartar empujones que inclinen algun objeto mas de estos grados (v2)")
    parser.add_argument("--episodes", type=int, default=20, help="Cuantas secuencias de prueba evaluar")
    parser.add_argument("--start-index", type=int, default=1,
                        help="Primera secuencia (1 = la misma con la que parte test() de IR-BPP)")
    parser.add_argument("--name", type=str, default=None, help="Nombre de la corrida (carpeta de resultados)")
    parser.add_argument("--a5-seed", type=int, default=0, help="Semilla para el muestreo de --value q")
    parser.add_argument("--log-cierre", action="store_true",
                        help="Guardar cierre_XXXX.pkl: mapa de alturas en cada paso y poses al cerrarse la caja (solo lee)")
    parser.add_argument("--desde-cierre", default="",
                        help="Partir de las cajas ya cerradas de esta corrida (resultados/X/t*/cierre_XXXX.pkl), para probar "
                             "--rearrange sin repetir la caja. Aproximado: los objetos parten quietos. No es resultado final")
    parser.add_argument("--live", default="",
                        help="Carpeta para el estado en vivo de los visores (p. ej. resultados/live); vacío = no escribir")
    parser.add_argument("--keep-physics", action="store_true",
                        help="No reiniciar PyBullet entre secuencias (comportamiento original de IR-BPP)")
    parser.add_argument("--perturb", type=float, default=0.0,
                        help="Mover el primer objeto de cada secuencia hasta esta distancia (m) en x e y, "
                             "para medir cuanto cambia el resultado por diferencias minimas (0 = sin cambio)")
    parser.add_argument("--perturb-seed", type=int, default=0, help="Semilla de --perturb")
    parser.add_argument("--log-trials", action="store_true",
                        help="Guardar cada prueba (estado, candidato, resultado) en resultados/<nombre>/pruebas/, "
                             "datos para entrenar B2")
    parser.add_argument("--log-random", type=int, default=0,
                        help="Con --log-trials: pruebas extra con N candidatos al azar fuera de los K, solo para "
                             "registrar casos malos (nunca se eligen; cuestan tiempo de simulacion)")
    a5_args, rest = parser.parse_known_args()
    return a5_args, rest


@contextlib.contextmanager
def safe_open(path):
    """Escribe en un temporal, lo fuerza al disco y lo renombra: un corte de luz nunca deja el archivo a medias."""
    with open(path + ".tmp", "w", newline="") as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)
    d = os.open(os.path.dirname(path), os.O_RDONLY)
    os.fsync(d)
    os.close(d)


def main():
    a5_args, rest = parse_a5_args()

    # Las rutas de modelos se leen desde la carpeta donde se corre el comando,
    # antes de cambiarse a IR-BPP/ (si no, "IR-BPP/models/x.pt" no se encuentra).
    for i, a in enumerate(rest):
        for flag in ("--locmodel", "--ordmodel"):
            if a == flag and i + 1 < len(rest):
                rest[i + 1] = os.path.abspath(rest[i + 1])
            elif a.startswith(flag + "="):
                rest[i] = flag + "=" + os.path.abspath(a.split("=", 1)[1])

    if a5_args.live:  # antes del chdir, o el estado en vivo termina en IR-BPP/resultados/live
        a5_args.live = os.path.abspath(a5_args.live)
    # IR-BPP usa rutas relativas (./dataset, ./logs) e imports locales.
    os.chdir(IRBPP_DIR)
    sys.path.insert(0, IRBPP_DIR)
    sys.path.insert(0, ROOT)
    sys.argv = [sys.argv[0]] + rest + ["--evaluate"]

    import gym
    import torch
    from agent import Agent
    from arguments import get_args
    from tools import get_mask_from_state, registration_envs

    from a5.lookahead import choose_action
    from a5.fine_candidates import fine_step
    from a5.refine import refine_step
    from a5.rescue import needs_rescue, try_rescue
    from a5.push import push_after
    from a5.rearrange import try_rearrange, try_settle
    from a5.rollout import choose_rollout

    registration_envs()
    args = get_args()

    # El codigo publico de IR-BPP lee estos atributos pero arguments.py no los
    # define (KeyError al crear el entorno). Valores por defecto equivalentes a
    # la evaluacion original: simulacion global y mascara no elementwise.
    if not hasattr(args, "only_simulate_current"):
        args.only_simulate_current = False
    if not hasattr(args, "elementWise"):
        args.elementWise = False

    if torch.cuda.is_available() and not args.disable_cuda:
        args.device = torch.device("cuda:{}".format(args.device))
        torch.cuda.set_device(args.device)
    else:
        args.device = torch.device("cpu")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if (a5_args.solo_asentar or a5_args.asentar_primero) and a5_args.rearrange <= 0:
        raise SystemExit("--solo-asentar y --asentar-primero necesitan --rearrange.")
    if a5_args.rearrange > 0 and a5_args.rescue <= 0:
        raise SystemExit("--rearrange necesita --rescue.")
    if args.hierachical or args.bufferSize > 1:
        raise SystemExit("A5 solo esta implementado para el caso online (bufferSize 1).")
    if args.locmodel is None:
        raise SystemExit("Falta --locmodel (ruta al modelo preentrenado).")
    if args.non_blocking:
        raise SystemExit("Desactiva --non_blocking para evaluar A5.")

    if a5_args.fix_clouds:
        from a5.clouds import fix_clouds
        print("Nubes corregidas:", len(fix_clouds(args)))
    geo = None
    if a5_args.geo_weights:
        from a5.geometry import Geometry
        with open(os.path.join(ROOT, a5_args.geo_weights)) as f:
            pesos = [x for x in f if x.startswith("PESOS")][-1].split()[1:]
        geo = Geometry(os.path.join(ROOT, a5_args.geo_data), [float(x) for x in pesos])
    geoq = None
    if a5_args.geoq_weights:
        from a5.geoq import GeoQ
        from a5.lookahead import q_values
        with open(os.path.join(ROOT, a5_args.geoq_weights)) as f:
            pesos = [x for x in f if x.startswith("PESOS")][-1].split()[1:]
        geoq = GeoQ(os.path.join(ROOT, a5_args.geo_data), [1.0] + [float(x) for x in pesos])
    faces = None
    if a5_args.faces:
        from a5.faces import add_faces, choose_face
        faces = add_faces(args, a5_args.faces_min)
    env = gym.make(args.envName, args=args)
    args.action_space = env.action_space.n
    args.level = "location"
    args.model = args.locmodel
    dqn = Agent(args)
    dqn.online_net.eval()

    cfg = {
        "k": a5_args.k,
        "rank": a5_args.rank,
        "value": a5_args.value,
        "beta": a5_args.beta,
        "samples": a5_args.samples,
        "force_trial": a5_args.force_trial,
        "void_weight": a5_args.void_weight,
        "rot_avg": a5_args.rot_avg,
        "rollouts": a5_args.rollouts,
        "rollout_horizon": a5_args.rollout_horizon,
        "rollout_min_t": a5_args.rollout_min_t,
        "rescue": a5_args.rescue,
        "rearrange": a5_args.rearrange,
        "solo_asentar": a5_args.solo_asentar,
        "asentar_primero": a5_args.asentar_primero,
        "desde_cierre": a5_args.desde_cierre,
        "refine": a5_args.refine,
        "fine": a5_args.fine,
        "physics": a5_args.physics,
        "push_speeds": a5_args.push_speeds,
        "push_min_gain": a5_args.push_min_gain,
        "push_crit": a5_args.push_crit,
        "push_max_tilt": a5_args.push_max_tilt,
        "geo_weights": a5_args.geo_weights,
        "geoq_weights": a5_args.geoq_weights,
        "fix_clouds": a5_args.fix_clouds,
        "faces": a5_args.faces,
        "faces_min": a5_args.faces_min,
        "trial_freeze": a5_args.trial_freeze,
        "trial_max_steps": a5_args.trial_max_steps,
        "log_random": a5_args.log_random if a5_args.log_trials else 0,
    }
    rng = np.random.RandomState(a5_args.a5_seed)
    push_speeds = [float(v) for v in a5_args.push_speeds.split(",") if v.strip()]

    name = a5_args.name or "{}_k{}_{}_{}{}".format(
        args.dataset, a5_args.k, a5_args.rank, a5_args.value,
        "_trial" if a5_args.force_trial else "")
    out_dir = os.path.join(ROOT, "resultados", name)
    os.makedirs(out_dir, exist_ok=True)

    # Ruido de medicion: un desplazamiento minimo del primer objeto de cada secuencia.
    # Si el resultado cambia mucho, la fisica amplifica diferencias minimas.
    perturb_state = {"pendiente": False}
    if a5_args.perturb > 0:
        from environment.physics0.Interface import Interface
        perturb_rng = np.random.RandomState(a5_args.perturb_seed)
        original_add = Interface.addObject

        def add_perturbed(self, name, targetFLB=[0.0, 0.0, 0.0], *a, **kw):
            if perturb_state["pendiente"]:
                perturb_state["pendiente"] = False
                targetFLB = np.array(targetFLB, dtype=float).copy()
                targetFLB[:2] += perturb_rng.uniform(-a5_args.perturb, a5_args.perturb, size=2)
            return original_add(self, name, targetFLB, *a, **kw)

        Interface.addObject = add_perturbed

    if a5_args.physics != "full":
        import pybullet
        from environment.physics0.Interface import Interface
        if a5_args.physics == "fast":
            original_init = Interface.__init__

            def fast_init(self, *a, **kw):
                original_init(self, *a, **kw)
                pybullet.setPhysicsEngineParameter(constraintSolverType=pybullet.CONSTRAINT_SOLVER_LCP_SI,
                                                   numSolverIterations=50, globalCFM=0.0001)

            Interface.__init__ = fast_init
        elif a5_args.physics == "none":
            def no_physics(self, givenId=None, **kw):
                pybullet.changeDynamics(givenId, -1, mass=0.0)
                pybullet.performCollisionDetection()
                return True, True

            Interface.simulateToQuasistatic = no_physics
        else:
            from a5.local_physics import simulate
            Interface.simulateToQuasistatic = lambda self, givenId=None, **kw: simulate(self, givenId, 2, **kw)

    trials_dir = os.path.join(out_dir, "pruebas")
    if a5_args.log_trials:
        import gzip
        import pickle
        os.makedirs(trials_dir, exist_ok=True)
    # Generador aparte para elegir los candidatos al azar: no altera el de --value q.
    log_rng = np.random.RandomState(a5_args.a5_seed + 12345)

    rows = []
    t_all = time.perf_counter()
    for ep in range(a5_args.episodes):
        seq = a5_args.start_index + ep
        # La fisica es caotica: el estado interno que dejan las secuencias anteriores
        # cambia el resultado (secuencia 11: 50,3 % tras las 1-10, 44,1 % sola).
        # Reiniciar PyBullet hace que cada secuencia de lo mismo sin importar el orden.
        base = env.unwrapped
        if not a5_args.keep_physics and base.interface is not None:
            base.interface.close()
            base.interface = None
        state = env.reset(index=seq)
        if a5_args.desde_cierre:
            from a5.rearrange import cargar_cierre
            state = cargar_cierre(env, os.path.join(ROOT, "resultados", a5_args.desde_cierre), seq)
        perturb_state["pendiente"] = a5_args.perturb > 0
        done, reward_sum, steps = False, 0.0, 0
        stats = {}
        decision_times = []
        trial_log = [] if a5_args.log_trials else None
        rescues = []
        rearranges = []
        fine_log = []
        face_log = []
        refine_log = [] if a5_args.refine_log else None
        push_log = []
        live = None
        if a5_args.live:
            from a5.live import Live
            from a5.lookahead import q_values as _live_q
            live = Live(a5_args.live, "%s_caja%04d" % (name, seq))

        def live_paso(terminado=False):
            if live is None:
                return
            q = None
            if not terminado:
                st = torch.FloatTensor(state).reshape((1, -1)).to(args.device)
                azar = np.random.get_state(), torch.get_rng_state()  # la red sortea puntos: mirar no debe cambiar la corrida
                q = _live_q(dqn, st, get_mask_from_state(st, args, args.bufferSize)).cpu().numpy()
                np.random.set_state(azar[0]); torch.set_rng_state(azar[1])
            live.escribir(env, seq, steps, terminado, q=q, empuje=push_log[-1] if push_log else None,
                          extra={"corrida": name})

        cierre = {"secuencia": seq, "mapas": [], "ids": []} if a5_args.log_cierre else None
        while not done:
            live_paso()
            if cierre is not None:
                b = env.unwrapped
                cierre["mapas"].append(b.space.heightmapC.copy()); cierre["ids"].append(int(b.next_item_ID))
            if faces is not None:
                t0 = time.perf_counter()
                state_t = torch.FloatTensor(state).reshape((1, -1)).to(args.device)
                action = choose_face(env, dqn, state_t, args, faces, a5_args.faces, stats, face_log)
                if action is not None:
                    decision_times.append(time.perf_counter() - t0)
                    state, reward, done, _ = env.step(action)
                    reward_sum += reward
                    steps += 1
                    continue
                # No cabe en ninguna pose: sigue el cierre normal (o el rescate) con la pose dada.
            if a5_args.rescue > 0 and needs_rescue(env):
                out = try_rescue(env, a5_args.rescue, rescues)
                # Si el objeto rescatado se sale, la caja se cierra: no vale como "saltarselo".
                if out is not None and rescues[-1]["adentro"]:
                    state, reward, done, _ = out
                    reward_sum += reward
                    steps += 1
                    continue
                if out is not None:
                    if cierre is not None:
                        cierre["rescate_caido"] = True
                    break
                if a5_args.rearrange > 0:
                    out = None
                    if a5_args.solo_asentar or a5_args.asentar_primero:
                        out = try_settle(env, dqn, args, a5_args.rescue, rearranges)
                    if out is None and not a5_args.solo_asentar:
                        out = try_rearrange(env, dqn, args, a5_args.rescue, a5_args.rearrange, rearranges)
                    if out is not None:
                        state, reward, done, _ = out
                        reward_sum += reward
                        steps += 1
                        continue
                if cierre is not None:  # nada cabe: la caja se cierra en este paso
                    b = env.unwrapped
                    pos, orn = b.interface.getAllPositionAndOrientation(inner=False)
                    cierre.update(poses=[np.array(v) for v in pos], quats=[np.array(v) for v in orn],
                                  objetos=[int(b.item_vec[i, 0]) for i in range(b.item_idx)], util=float(b.get_ratio()),
                                  trayectoria=[None if v is None else int(v) for v in b.item_creator.traj])
            state_t = torch.FloatTensor(state).reshape((1, -1)).to(args.device)
            mask = get_mask_from_state(state_t, args, args.bufferSize)
            t0 = time.perf_counter()
            if geo is not None:
                action = geo.choose(env.unwrapped)
                decision_times.append(time.perf_counter() - t0)
                # Sin lugar: IR-BPP cierra la caja con cualquier accion.
                state, reward, done, _ = env.step(0 if action is None else action)
                reward_sum += reward
                steps += 1
                continue
            if geoq is not None:
                action = geoq.choose(env.unwrapped, q_values(dqn, state_t, mask).cpu().numpy().astype(np.float64))
                decision_times.append(time.perf_counter() - t0)
                state, reward, done, _ = env.step(action)
                reward_sum += reward
                steps += 1
                continue
            if a5_args.fine:
                state, reward, done, _ = fine_step(env, dqn, state_t, mask, args, stats, fine_log)
                decision_times.append(time.perf_counter() - t0)  # incluye la fisica del soltado
                reward_sum += reward
                steps += 1
                continue
            if a5_args.rollouts > 0:
                # Semilla por secuencia y paso: el resultado no depende del orden ni de los tramos.
                step_rng = np.random.RandomState([a5_args.a5_seed, seq, steps])
                action = choose_rollout(env, dqn, state_t, mask, args, cfg, step_rng, stats, log=trial_log)
            else:
                action = choose_action(env, dqn, state_t, mask, args, cfg, rng, stats,
                                       log=trial_log, log_rng=log_rng)
            decision_times.append(time.perf_counter() - t0)
            if a5_args.refine:
                state, reward, done, _ = refine_step(env, action, stats, refine_log)
            else:
                state, reward, done, _ = env.step(action)
            if push_speeds and not done:
                state = push_after(env, state, push_speeds, a5_args.push_min_gain, push_log,
                                   crit=a5_args.push_crit, dqn=dqn, args=args, max_tilt=a5_args.push_max_tilt)
                if os.environ.get("PUSH_VERBOSE"):
                    print("empuje", steps, json.dumps(push_log[-1]), flush=True)
            reward_sum += reward
            steps += 1

        live_paso(terminado=True)
        if cierre is not None:
            import pickle
            with open(os.path.join(out_dir, "cierre_{:04d}.pkl".format(seq)), "wb") as f:
                pickle.dump(cierre, f)
        ratio = env.unwrapped.get_ratio()
        if trial_log is not None:
            with gzip.open(os.path.join(trials_dir, "seq_{:04d}.pkl.gz".format(seq)), "wb") as f:
                pickle.dump({"secuencia": seq, "dataset": args.dataset, "config": cfg,
                             "utilizacion_final": ratio, "decisiones": trial_log}, f)
        if fine_log:
            with open(os.path.join(out_dir, "fina_{:04d}.json".format(seq)), "w") as f:
                json.dump(fine_log, f)
        if face_log:
            with open(os.path.join(out_dir, "caras_{:04d}.json".format(seq)), "w") as f:
                json.dump(face_log, f)
        if refine_log is not None:
            with open(os.path.join(out_dir, "afinado_{:04d}.json".format(seq)), "w") as f:
                json.dump(refine_log, f)
        if push_log:
            with open(os.path.join(out_dir, "empujes_{:04d}.json".format(seq)), "w") as f:
                json.dump(push_log, f)
        if a5_args.rescue > 0:
            with open(os.path.join(out_dir, "rescates_{:04d}.json".format(seq)), "w") as f:
                json.dump(rescues, f, indent=1)
        if a5_args.rearrange > 0:
            with open(os.path.join(out_dir, "reacomodos_{:04d}.json".format(seq)), "w") as f:
                json.dump(rearranges, f, indent=1)
        rows.append({
            "secuencia": seq,
            "utilizacion": ratio,
            "objetos": steps,
            "recompensa": reward_sum,
            "seg_por_decision": float(np.mean(decision_times)) if decision_times else 0.0,
            "pruebas": stats.get("trials", 0),
            "pruebas_extra": stats.get("extra_trials", 0),
            "cambios_vs_irbpp": stats.get("changed", 0),
            # De 3 por decision: cuantos giros eligen lo mismo que la vista original.
            "giros_de_acuerdo": stats.get("rot_agree", 0),
            "rescatados": sum(r.get("adentro", False) for r in rescues),
            # Utilizacion con la que IR-BPP habria cerrado esta misma caja.
            "util_sin_rescate": rescues[0]["util_antes"] if rescues else ratio,
            "reacomodos": sum(r["logrado"] for r in rearranges),
            # Utilizacion de IR-BPP + rescate en esta misma caja.
            "util_sin_reacomodo": rearranges[0]["util_antes"] if rearranges else ratio,
        })
        print("[{}/{}] secuencia {}  utilizacion {:.4f}  objetos {}  {:.3f} s/decision".format(
            ep + 1, a5_args.episodes, seq, ratio, steps, rows[-1]["seg_por_decision"]))

    env.close()

    with safe_open(os.path.join(out_dir, "episodios.csv")) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    util = np.array([r["utilizacion"] for r in rows])
    summary = {
        "dataset": args.dataset,
        "modelo": args.locmodel,
        "a5": cfg,
        "reinicia_fisica_por_secuencia": not a5_args.keep_physics,
        "perturbacion_m": a5_args.perturb,
        "semilla_perturbacion": a5_args.perturb_seed,
        "registro_pruebas": a5_args.log_trials,
        "episodios": len(rows),
        "secuencias": [a5_args.start_index, a5_args.start_index + len(rows) - 1],
        "utilizacion_media": float(util.mean()),
        "utilizacion_desv": float(util.std(ddof=1)) if len(util) > 1 else 0.0,
        "error_estandar": float(util.std(ddof=1) / np.sqrt(len(util))) if len(util) > 1 else 0.0,
        "seg_por_decision_media": float(np.mean([r["seg_por_decision"] for r in rows])),
        "tiempo_total_seg": time.perf_counter() - t_all,
    }
    # Siempre al final: si existe, la corrida esta completa.
    with safe_open(os.path.join(out_dir, "resumen.json")) as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nUtilizacion media: {:.4f} (+- {:.4f} error estandar) en {} secuencias".format(
        summary["utilizacion_media"], summary["error_estandar"], summary["episodios"]))
    print("Tiempo medio por decision: {:.3f} s".format(summary["seg_por_decision_media"]))
    print("Resultados en {}".format(out_dir))


if __name__ == "__main__":
    main()
