import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from eval.prior_shift import reweight, em_priors


def test_reweight_identity_when_priors_equal():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    s = np.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(reweight(p, s, s), p)


def test_reweight_rows_sum_to_one_and_shift_toward_target():
    p = np.full((4, 3), 1 / 3)
    out = reweight(p, np.full(3, 1 / 3), np.array([0.8, 0.1, 0.1]))
    np.testing.assert_allclose(out.sum(1), 1)
    assert (out[:, 0] > out[:, 1]).all()


def test_em_recovers_a_known_mix():
    rng = np.random.default_rng(0)
    src = np.array([0.5, 0.5])
    # x | y ~ N(+-1, 1): the posterior under a 50/50 prior is sigmoid(2x); target mix is 90/10
    y = (rng.random(4000) < 0.1).astype(int)
    x = rng.normal(np.where(y == 1, 1.0, -1.0), 1.0)
    p1 = 1 / (1 + np.exp(-2 * x))
    probs = np.stack([1 - p1, p1], 1)
    est = em_priors(probs, src)
    assert abs(est[1] - 0.1) < 0.04


def test_monk_bucket():
    from eval.skin_tone_audit import monk_bucket
    assert monk_bucket(None) == "unknown"
    assert [monk_bucket(v) for v in ("1", "3", "4", "6", "7", "10")] == [
        "light_1-3", "light_1-3", "medium_4-6", "medium_4-6", "dark_7-10", "dark_7-10"]
