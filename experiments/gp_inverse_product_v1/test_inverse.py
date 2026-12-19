import numpy as np
import pytest
from inverse import propose, FrozenGP
from run_gp_inverse_v1 import GP

def test_frozen_predictions_equal_original():
    x = np.random.default_rng(12).random((12, 2))
    y = np.column_stack([300+5*x[:, 0], 320+3*x[:, 1]])
    trained = GP(x, y)
    frozen = FrozenGP(dict(x=x.tolist(), y=y.tolist(), gp_hyperparameters=[m[0].tolist() for m in trained.models]))
    query = np.random.default_rng(15).random((7, 2))
    np.testing.assert_allclose(frozen.predict(query), trained.predict(query), rtol=0, atol=1e-10)

class Linear:
    def predict(self, x):
        x = np.atleast_2d(x)
        return np.column_stack([300+10*x[:, 0], 320+10*x[:, 1]])

def test_reachable_and_unreachable():
    rows = propose(Linear(), [303, 327])
    assert rows[0]['max_error_GHz'] < 1e-6
    np.testing.assert_allclose(rows[0]['x'], [.3, .7], atol=1e-6)
    rows = propose(Linear(), [350, 360])
    assert rows[0]['max_error_GHz'] > .05
    assert all(0 <= v <= 1 for r in rows for v in r['x'])

def test_invalid_edges():
    with pytest.raises(ValueError):
        propose(Linear(), [330, 300])
