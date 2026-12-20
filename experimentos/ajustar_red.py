"""Ajusta la red preentrenada de IR-BPP con objetos al azar (nunca las cajas de prueba). Ver plan_ajuste_red.md.

N procesos llenan cajas en CPU con la red (con su ruido, como al entrenar IR-BPP) y este proceso aprende con
Agent.learn() de IR-BPP sin cambios. Mandan solo cajas completas: un corte nunca deja una caja a medias en memoria.
Guarda en resultados/<nombre>/ el estado completo cada --guardar-min minutos; el mismo comando reanuda desde ahi.
Conserva tambien el guardado anterior (estado_anterior.pt), por si el ultimo queda danado. Al apagar el PC o detener
el proceso (SIGTERM) guarda antes de salir. Si no avanza en 20 min (p. ej. GPU colgada) se cierra para relanzarlo.
Redes en resultados/<nombre>/red_<objetos>.pt, listas para --locmodel.

Fisica completa por defecto; --only-simulate-current congela los objetos ya puestos.
Uso (raiz): python experimentos/ajustar_red.py --nombre ajuste_x --objetos 10000 --llenar 2000 --cada 1 \
    --dataset kitchen --locmodel IR-BPP/models/kitchen_online.pt --resolutionA 0.02 --resolutionH 0.01
"""
import argparse, csv, json, os, queue, signal, sys, threading, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def leer_opciones():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--objetos", type=int, required=True, help="Objetos colocados en total (incluye los de --llenar)")
    ap.add_argument("--llenar", type=int, default=5000, help="Objetos antes de empezar a aprender")
    ap.add_argument("--cada", type=int, default=4, help="Un paso de aprendizaje cada tantos objetos")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--guardar-min", type=float, default=15)
    ap.add_argument("--fisica-rapida", action="store_true",
                    help="Solver LCP_SI con 50 iteraciones (= evaluate_a5.py --physics fast; ~5x mas rapido en Kitchen)")
    ap.add_argument("--hito", type=int, default=0, help="Guardar tambien la red cada tantos objetos (para elegir la mejor)")
    ap.add_argument("--hasta", type=int, default=0, help="Parar (guardando) al llegar a estos objetos; para probar la reanudacion")
    return ap.parse_known_args()


def jugar(i, semilla, args, pesos, version, candado, cola):
    """Proceso de CPU: llena cajas y manda cada caja completa a la cola."""
    import gym, torch
    from agent import Agent
    from tools import get_mask_from_state
    torch.set_num_threads(1); torch.manual_seed(semilla); np.random.seed(semilla)
    args.device = torch.device("cpu")
    env = gym.make(args.envName, args=args)
    dqn, vista, n = Agent(args), -1, 0
    dqn.train()
    while True:
        b = env.unwrapped
        if b.interface is not None:  # misma regla que evaluate_a5.py: PyBullet nuevo en cada caja
            b.interface.close(); b.interface = None
        s, done, caja = env.reset(), False, []
        while not done:
            if version.value != vista:
                with candado:
                    dqn.online_net.load_state_dict(pesos); vista = version.value
            if n % 4 == 0:
                dqn.reset_noise()
            n += 1
            st = torch.FloatTensor(s).reshape(1, -1)
            a = dqn.act(st, get_mask_from_state(st, args, 1)).item()
            s2, r, done, info = env.step(a)
            if info["Valid"]:  # como IR-BPP: si el objeto se sale de la caja no se aprende de el
                caja.append((np.asarray(s, np.float32), a, float(r), bool(done)))
            s = s2
        cola.put((i, caja, float(info["ratio"])))


def guardar_memoria(m):
    t = m.transitions
    n = t.size if t.full.value else t.index.value
    d = {k: getattr(t, k)[:n].clone() for k in ("timesteps", "states", "actions", "rewards", "nonterminals")}
    return dict(d, sum_tree=t.sum_tree.clone(), index=t.index.value, full=t.full.value, max=float(t.max), t=m.t)


def cargar_memoria(m, d):
    t = m.transitions
    for k in ("timesteps", "states", "actions", "rewards", "nonterminals"):
        getattr(t, k)[:len(d[k])] = d[k]
    t.sum_tree[:] = d["sum_tree"]; t.index.value, t.full.value, t.max, m.t = d["index"], d["full"], d["max"], d["t"]


def escribir(obj, path):
    """Guarda y recien entonces reemplaza el archivo anterior: un corte no lo deja roto."""
    import torch
    with open(path + ".tmp", "wb") as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    if path.endswith("estado.pt") and os.path.exists(path):
        os.replace(path, path.replace("estado.pt", "estado_anterior.pt"))
    os.replace(path + ".tmp", path)
    d = os.open(os.path.dirname(path), os.O_RDONLY); os.fsync(d); os.close(d)


def leer_estado(out):
    """El ultimo guardado sano, o None si nunca se guardo. Si hay guardados pero ninguno sirve, se detiene."""
    import torch
    hay = [p for p in (os.path.join(out, n) for n in ("estado.pt", "estado_anterior.pt")) if os.path.exists(p)]
    for p in hay:
        try:
            est = torch.load(p, map_location="cpu")
            print("Guardado leido:", os.path.basename(p), flush=True)
            return est
        except Exception as e:
            print("GUARDADO DANADO:", p, repr(e)[:200], flush=True)
            os.replace(p, p + ".danado")  # que el proximo guardado no lo ponga encima del sano
    if hay:
        raise SystemExit("Ningun guardado se puede leer: no se parte de cero sin avisar")
    return None


def main():
    o, rest = leer_opciones()
    rest = [os.path.abspath(v) if rest[i - 1] == "--locmodel" else v for i, v in enumerate(rest)]
    out = os.path.join(ROOT, "resultados", o.nombre); os.makedirs(out, exist_ok=True)
    os.chdir(os.path.join(ROOT, "IR-BPP")); sys.path[:0] = [ROOT, os.getcwd()]
    sys.argv = [sys.argv[0]] + rest
    import gym, torch
    import torch.multiprocessing as mp
    from agent import Agent
    from arguments import get_args
    from memory import ReplayMemory
    from tools import registration_envs
    registration_envs(); args = get_args()
    if o.fisica_rapida:  # antes de crear entornos: los procesos hijos (fork) heredan el cambio
        import pybullet
        from environment.physics0.Interface import Interface
        _init = Interface.__init__

        def init_rapido(self, *a, **kw):
            _init(self, *a, **kw)
            pybullet.setPhysicsEngineParameter(constraintSolverType=pybullet.CONSTRAINT_SOLVER_LCP_SI,
                                               numSolverIterations=50, globalCFM=0.0001)

        Interface.__init__ = init_rapido
    if args.evaluate or args.bufferSize > 1 or not args.locmodel:
        raise SystemExit("Sin --evaluate, con 1 objeto a la vista y con --locmodel")
    torch.set_num_threads(1)
    args.elementWise, args.distributed, args.learning_rate = False, False, o.lr
    env = gym.make(args.envName, args=args)
    args.action_space, args.level, args.model, obs_len = env.action_space.n, "location", args.locmodel, env.unwrapped.obs_len

    ruta = os.path.join(out, "estado.pt")
    config = dict({k: v for k, v in vars(o).items() if k not in ("guardar_min", "hasta")}, modelo=args.locmodel,
                  fisica="congelada" if args.only_simulate_current else ("rapida" if o.fisica_rapida else "completa"),
                  semilla=args.seed)
    for k in ("fisica_rapida", "hito"):  # opciones nuevas: no cambian la configuracion de ajustes viejos si van apagadas
        if not config[k]:
            del config[k]
    est = leer_estado(out)
    if est and est["config"] != config:
        raise SystemExit("resultados/%s tiene otra configuracion: %s" % (o.nombre, est["config"]))
    n_obj, pasos, cajas, arranques = (est[k] for k in ("objetos", "pasos", "cajas", "arranques")) if est else (0, 0, 0, 0)

    # Pesos compartidos en CPU. Los procesos se crean antes de usar la GPU y comparten las mallas ya cargadas.
    pesos = {k: v.clone().share_memory_() for k, v in (est["red"] if est else torch.load(args.locmodel, map_location="cpu")).items()}
    ctx = mp.get_context("fork")
    version, candado, cola = ctx.Value("l", 0), ctx.Lock(), ctx.Queue(maxsize=8)
    procs = [ctx.Process(target=jugar, daemon=True, args=(i, args.seed + 1000 * i + 100000 * arranques, args, pesos, version, candado, cola))
             for i in range(o.procesos)]
    for q in procs:
        q.start()

    args.device = torch.device("cuda:0" if torch.cuda.is_available() and not args.disable_cuda else "cpu")
    torch.manual_seed(args.seed + arranques); np.random.seed(args.seed + arranques)
    dqn = Agent(args); dqn.train()
    mems = [ReplayMemory(args, int(np.ceil(min(o.objetos, args.memory_capacity) / o.procesos * 1.2)), obs_len) for _ in procs]
    if est:
        dqn.online_net.load_state_dict(est["red"]); dqn.target_net.load_state_dict(est["red_objetivo"])
        dqn.optimiser.load_state_dict(est["adam"])
        for m, d in zip(mems, est["memorias"]):
            cargar_memoria(m, d)
        print("REANUDA en %d objetos, %d pasos" % (n_obj, pasos), flush=True)
    est = None

    cpu = lambda red: {k: v.detach().cpu().clone() for k, v in red.state_dict().items()}

    def guardar():
        escribir({"config": config, "red": cpu(dqn.online_net), "red_objetivo": cpu(dqn.target_net), "adam": dqn.optimiser.state_dict(),
                  "memorias": [guardar_memoria(m) for m in mems], "objetos": n_obj, "pasos": pasos, "cajas": cajas,
                  "arranques": arranques + 1}, ruta)

    def publicar():
        with candado:
            for k, v in dqn.online_net.state_dict().items():
                pesos[k].copy_(v.cpu())
            version.value += 1

    meta = min(o.hasta or o.objetos, o.objetos)
    t0 = ult_guardado = ult_aviso = time.time()
    n0, perdidas, utils, t_aprende = n_obj, [], [], 0.0
    log = open(os.path.join(out, "progreso.csv"), "a", newline=""); w = csv.writer(log)
    if log.tell() == 0:
        w.writerow(["hora", "objetos", "pasos", "cajas", "util_ultimas_cajas_con_ruido", "perdida", "seg_por_objeto", "seg_por_paso"])
    parar, latido = [], [time.time()]
    signal.signal(signal.SIGTERM, lambda *_: parar.append(1))

    def vigilar():
        while True:
            time.sleep(30)
            if time.time() - latido[0] > 1200:
                print("SIN AVANCE en 20 min: se cierra para relanzar desde el ultimo guardado", flush=True)
                for q in procs:
                    q.kill()
                os._exit(3)

    threading.Thread(target=vigilar, daemon=True).start()
    while n_obj < meta:
        if parar:
            guardar(); print("DETENIDO con guardado en", n_obj, "objetos", flush=True)
            raise SystemExit(143)
        try:
            i, caja, util = cola.get(timeout=5)
        except queue.Empty:
            if not all(q.is_alive() for q in procs):
                guardar(); raise SystemExit("Se cayo un proceso de fisica; estado guardado. El mismo comando reanuda.")
            continue
        for s, a, r, d in caja:
            mems[i].append(torch.from_numpy(s), torch.tensor([a]), torch.tensor([r]), d)
        latido[0] = time.time()
        antes, n_obj, cajas = n_obj, n_obj + len(caja), cajas + 1
        utils.append(util)
        # learn() reparte el lote en partes iguales: todas las memorias deben tener datos.
        if n_obj >= o.llenar and min(m.transitions.size if m.transitions.full.value else m.transitions.index.value for m in mems) > 50:
            ta = time.time()
            for _ in range(n_obj // o.cada - max(antes, o.llenar) // o.cada):
                dqn.reset_noise(); perdidas.append(dqn.learn(mems).mean().item()); pasos += 1
                if not np.isfinite(perdidas[-1]):
                    raise SystemExit("Perdida no finita en el paso %d; no se guarda" % pasos)
                if pasos % args.target_update == 0:
                    dqn.update_target_net()
            t_aprende += time.time() - ta
            publicar()
        hitos = {o.objetos // 2} | (set(range(o.hito, o.objetos, o.hito)) if o.hito else set())
        for hito in sorted(hitos):
            if antes < hito <= n_obj:
                escribir(cpu(dqn.online_net), os.path.join(out, "red_%06d.pt" % hito))
        if time.time() - ult_aviso > 60 or n_obj >= meta:
            ult_aviso = time.time()
            fila = [time.strftime("%d-%m %H:%M"), n_obj, pasos, cajas, round(100 * np.mean(utils[-200:]), 2),
                    round(float(np.mean(perdidas[-500:])), 4) if perdidas else "", round((time.time() - t0) / (n_obj - n0), 3),
                    round(t_aprende / max(len(perdidas), 1), 3)]
            w.writerow(fila); log.flush(); print("AVANCE", *fila, flush=True)
        if time.time() - ult_guardado > 60 * o.guardar_min:
            guardar(); ult_guardado = time.time()
    guardar()
    if n_obj >= o.objetos:
        escribir(cpu(dqn.online_net), os.path.join(out, "red_%06d.pt" % o.objetos))
        with open(os.path.join(out, "resumen_ajuste.json"), "w") as f:
            json.dump(dict(config, objetos_hechos=n_obj, pasos=pasos, cajas=cajas), f, indent=1)
    print("LISTO", n_obj, "objetos,", pasos, "pasos,", cajas, "cajas, %.1f min" % ((time.time() - t0) / 60), flush=True)
    for q in procs:
        q.terminate()


if __name__ == "__main__":
    main()
