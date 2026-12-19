"""Isolated inverse prototype: frozen GP proposals, unchanged PWE acceptance."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.stats import qmc
from run_gp_inverse_v1 import kernel
from invdes.inverse.edge_target import target_edges, solve_edges, assess_edges
from invdes.inverse.quadrature_forward import QuadratureForward

class FrozenGP:
    """Reconstruct saved hyperparameters; never optimize or use test labels."""
    def __init__(self, frozen):
        self.x = np.asarray(frozen['x'], dtype=float)
        y = np.asarray(frozen['y'], dtype=float)
        self.mean, self.scale = y.mean(0), np.maximum(y.std(0), 1e-9)
        self.models = []
        for i, t in enumerate(frozen['gp_hyperparameters']):
            t = np.asarray(t)
            c = cho_factor(kernel(self.x, self.x, t) + np.eye(len(y))*(1e-9+np.exp(2*t[3])), lower=True)
            self.models.append((t, cho_solve(c, (y[:, i]-self.mean[i])/self.scale[i])))

    def predict(self, x):
        return np.column_stack([self.mean[i]+self.scale[i]*(kernel(np.atleast_2d(x), self.x, t)@alpha)
                                for i, (t, alpha) in enumerate(self.models)])

def propose(model, target):
    target = target_edges(*target)
    candidates = []
    for start in qmc.Sobol(2, scramble=True, seed=20261117).random_base2(4):
        fit = least_squares(lambda x: (model.predict(x)[0]-target)/.05, start,
                            bounds=(0, 1), max_nfev=200)
        predicted = model.predict(fit.x)[0]
        if np.isfinite(predicted).all():
            candidates.append(dict(x=fit.x.tolist(), predicted_edges_GHz=predicted.tolist(),
                                   max_error_GHz=float(max(abs(predicted-target)))))
    if not candidates:
        raise ValueError('No finite proposal')
    return sorted(candidates, key=lambda c: c['max_error_GHz'])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--f1', type=float, required=True)
    parser.add_argument('--f2', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--minutes', type=float, default=30)
    args = parser.parse_args()
    target = target_edges(args.f1, args.f2)
    if not np.isfinite(args.minutes) or args.minutes <= 0:
        parser.error('minutes must be finite and positive')
    source = ROOT/'results/gp_inverse_v1/model_freeze.json'
    if not source.exists():
        parser.error('Frozen development model not ready; generation continues. No partial model used.')
    raw = source.read_bytes()
    config = json.loads((ROOT/'configs/pure_pwe_math_inverse_v1.json').read_text())
    proposals = propose(FrozenGP(json.loads(raw)), target)
    args.output.mkdir(parents=True, exist_ok=False)
    bounds = np.asarray(config['side_multiplier_bounds'])*config['a_um']/np.sqrt(3)
    for row in proposals:
        row['sides_um'] = (bounds[:, 0]+np.diff(bounds).ravel()*row['x']).tolist()
    report = dict(target_edges_GHz=target.tolist(), proposals=proposals,
                  model_sha256=hashlib.sha256(raw).hexdigest(), status='proposal_only', success=False)
    def save():
        (args.output/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    save()
    if not args.verify:
        return
    began = time.monotonic()
    def guard():
        if time.monotonic()-began > args.minutes*60:
            raise TimeoutError('Runtime budget reached; checkpoints retained')
    fingerprint = hashlib.sha256(json.dumps(dict(config=config, model=report['model_sha256'],
        target=target.tolist(), implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()
    forward = QuadratureForward(config, args.output, fingerprint, 'cuda', guard)
    try:
        search = solve_edges(lambda x: forward(x, cutoff=20), target, proposals[0]['x'], budget=4)
        m20 = forward(search['x'], cutoff=20)
        m25 = forward(search['x'], cutoff=25)
        assessment = assess_edges(m20, m25, target, .05)
        success = bool(search['matched'] and assessment['matches_at_M25'] and assessment['passes_empirical_refinement_guard'])
        report.update(search=search, assessment=assessment, sides_um=m25['sides_um'],
                      success=success, status='verified' if success else 'unresolved')
    except Exception as exc:
        report.update(status='stopped', error=str(exc))
        raise
    finally:
        save()

if __name__ == '__main__':
    main()
