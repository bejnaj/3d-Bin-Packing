"""Cuanto costaria ajustar la red en este PC. No entrena: no guarda ninguna red.

1) --modo cajas: IR-BPP llena cajas con los objetos ya puestos congelados (asi se entrena IR-BPP) y
   mide segundos por objeto y utilizacion, para compararla con E0 (fisica completa) en las mismas cajas.
2) --modo paso: tiempo de un paso de aprendizaje (lote de 64) con datos repetidos de una caja.
Uso (raiz): CUDA_VISIBLE_DEVICES= python experimentos/medir_entrenamiento.py --modo cajas --desde 41 --cajas 5 \
    --dataset kitchen --locmodel IR-BPP/models/kitchen_online.pt --resolutionA 0.02 --resolutionH 0.01
"""
import argparse, json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--modo", default="cajas"); ap.add_argument("--desde", type=int, default=41)
ap.add_argument("--cajas", type=int, default=5); ap.add_argument("--pasos", type=int, default=20)
a, rest = ap.parse_known_args()
rest = [os.path.abspath(v) if rest[i - 1] == "--locmodel" else v for i, v in enumerate(rest)]
os.chdir(os.path.join(ROOT, "IR-BPP")); sys.path[:0] = [ROOT, os.getcwd()]
sys.argv = [sys.argv[0]] + rest + ["--evaluate"]
import gym, torch  # noqa: E401,E402
from agent import Agent  # noqa: E402
from arguments import get_args  # noqa: E402
from tools import get_mask_from_state, registration_envs  # noqa: E402

registration_envs(); args = get_args()
args.only_simulate_current, args.elementWise = True, False
args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1); torch.manual_seed(args.seed); np.random.seed(args.seed)
env = gym.make(args.envName, args=args)
args.action_space, args.level, args.model = env.action_space.n, "location", args.locmodel
dqn = Agent(args); dqn.online_net.eval()
estados, filas = [], []
for seq in range(a.desde, a.desde + a.cajas):
    b = env.unwrapped
    if b.interface is not None:
        b.interface.close(); b.interface = None
    s, done, n, t0 = env.reset(index=seq), False, 0, time.perf_counter()
    while not done:
        st = torch.FloatTensor(s).reshape(1, -1).to(args.device)
        estados.append(st.cpu())
        s, _, done, info = env.step(dqn.act(st, get_mask_from_state(st, args, 1)).item()); n += 1
    filas.append({"caja": seq, "util": float(info["ratio"]), "objetos": n, "seg": time.perf_counter() - t0})
    print("CAJA", json.dumps(filas[-1]), flush=True)
    if a.modo == "paso":
        break
if a.modo == "paso":
    class Mem:
        def sample(self, k):
            i = np.random.randint(len(estados) - 1, size=k); d = args.device
            x = torch.cat([estados[j] for j in i]).to(d); y = torch.cat([estados[j + 1] for j in i]).to(d)
            return i, x, torch.zeros(k, dtype=torch.long, device=d), torch.ones(k, device=d), y, torch.ones(k, 1, device=d), torch.ones(k, device=d)
        def update_priorities(self, i, p): pass
    dqn.train(); ts = []
    for _ in range(a.pasos):
        t = time.perf_counter(); dqn.reset_noise(); dqn.learn([Mem()]).sum().item(); ts.append(time.perf_counter() - t)
    print("PASO", args.device, "mediana %.3f s" % np.median(ts[2:]),
          "memoria GPU %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9 if args.device.type == "cuda" else 0))
