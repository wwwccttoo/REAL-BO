import os, sys, time, pickle, shutil

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "simulator"))
sys.path.insert(0, ".")
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

try:
    import dijitso.params as _djp
    _djp_orig = _djp.default_params
    def _djp_patched():
        d = _djp_orig()
        conda_cxx = shutil.which('x86_64-apple-darwin13.4.0-clang++')
        if conda_cxx:
            d['build']['cxx'] = conda_cxx
        elif shutil.which('clang++'):
            d['build']['cxx'] = shutil.which('clang++')
        return d
    _djp.default_params = _djp_patched
except ImportError:
    pass

LOG = f'/tmp/cavity_obs_s{SEED}.log'
OUT = f'/tmp/cavity_obs_s{SEED}.pkl'
L = open(LOG, 'w')
def log(m): L.write(f'{m}\n'); L.flush()
log(f'seed={SEED} cwd={os.getcwd()}')

import numpy as np
import source as cb

N_INIT = 8; N_ITER = 50

oracle = cb.CavityOracle.from_yaml('configs/obstacle_demo.yaml')
dim = oracle.dim
log(f'dim={dim}')

# --- Obstacle patch: 2 fixed discs + sidewall penalty ---
R_DISC = 0.12
Y_LOW = 0.11
Y_HIGH = 0.89
SIGMA = 1.0e6
D_SAFE_SIDE = 0.2
ALPHA_SIDE = 5.0e3

def disc_stack(params):
    return cb.vertical_disc_stack(
        params, y_fracs=[Y_LOW, Y_HIGH], r=R_DISC,
        constant_volume=oracle.constant_volume,
    )

_orig_solve = oracle.solve

def _solve_with_stack(q):
    params, Re, Lambda, _ = oracle._unpack(q)
    fluid = oracle._fluid if oracle._fluid is not None else cb.Newtonian(Re=Re)
    sol = cb.solve_cavity(
        params, Re=Re, n=oracle.n_mesh, Lambda=Lambda,
        fluid=fluid, w_init=oracle.interpolator.lookup(q),
        constant_volume=oracle.constant_volume,
        obstacles=disc_stack(params), obstacle_sigma=SIGMA,
    )
    oracle.interpolator.add(
        q, sol.dof_vector,
        n=oracle.n_mesh, constant_volume=oracle.constant_volume,
    )
    return sol

oracle.solve = _solve_with_stack

oracle.objective = cb.Objective(
    terms=[
        cb.Term(fn=cb.terms.dissipation, weight=+1.0, name='D'),
        cb.Term(fn=cb.terms.make_gap_penalty(d_star=0.4, alpha=250.0), weight=-1.0, name='gap'),
        cb.Term(fn=cb.terms.make_obstacle_wall_penalty(
            d_safe=D_SAFE_SIDE, alpha=ALPHA_SIDE, include_lids=False),
            weight=-1.0, name='sidewall'),
    ],
    goal='max',
)
oracle.interpolator = cb.Interpolator(bounds=oracle.bounds)
log(f'obstacle patch applied: 2 discs r={R_DISC}, sidewall penalty d_safe={D_SAFE_SIDE} alpha={ALPHA_SIDE}')

# --- BO setup (aligned with plain cavity: qNEI, 64/256/256) ---
import torch
from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.optim import optimize_acqf
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.transforms import unnormalize
from botorch.sampling import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood

bounds = torch.tensor(oracle.bounds.T, dtype=torch.double)
sb = torch.zeros(2, dim, dtype=torch.double)
sb[1] = 1.0

init_x_norm = draw_sobol_samples(bounds=sb, n=N_INIT, q=1, seed=SEED).squeeze(1)
X = unnormalize(init_x_norm, bounds)
Y_list = []
for i in range(N_INIT):
    t0 = time.perf_counter()
    q = X[i].detach().numpy().copy()
    y = oracle.evaluate(q)
    Y_list.append(y)
    log(f'[init {i+1}/{N_INIT}] J={y:+.4f} t={time.perf_counter()-t0:.1f}s')
Y = torch.tensor(Y_list, dtype=torch.double).unsqueeze(-1)

for k in range(N_ITER):
    gp = SingleTaskGP(X, Y, input_transform=Normalize(d=dim, bounds=bounds),
                      outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([256]))
    acq = qNoisyExpectedImprovement(model=gp, X_baseline=X, sampler=sampler)
    t0 = time.perf_counter()
    cand, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=64, raw_samples=256)
    t_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    q_new = cand.squeeze(0).detach().numpy().copy()
    y_new = oracle.evaluate(q_new)
    t_e = time.perf_counter() - t0
    X = torch.cat([X, cand])
    Y = torch.cat([Y, torch.tensor([[y_new]], dtype=torch.double)])
    log(f'[bo {k+1}/{N_ITER}] J={y_new:+.4f} best={float(Y.max()):+.4f} suggest={t_s:.1f}s eval={t_e:.1f}s')
    with open(OUT, 'wb') as f:
        pickle.dump({'train_X': X, 'train_Y': Y, 'iteration': k+1, 'seed': SEED}, f)

log(f'DONE best={float(Y.max()):.4f}')
L.close()
os._exit(0)
