"""Glow in-model oracle helpers (decision log 2026-12-04): the fan fit recovers a known fan, the
field angle's convention, and placing kernels at sources (no bank, no GPU)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "experiments" / "03_train_network"))
_PATH = _ROOT / "experiments" / "03_train_network" / "glow_oracle.py"
_spec = importlib.util.spec_from_file_location("glow_oracle", _PATH)
go = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(go)

K = 127


def _geometry():
    yy, xx = np.mgrid[:K, :K]
    r = np.hypot(xx - K // 2, yy - K // 2)
    mask = go.cl.coma_masks(K)["glow"] & (r >= go.GLOW_R0)
    return r, np.rint(r).astype(int), mask


def test_field_phi_convention():
    phi = go.field_phi(K, (1.0, 0.0))                  # field direction +x
    c = K // 2
    assert phi[c, c + 10] == pytest.approx(0.0)        # outward
    assert abs(phi[c, c - 10]) == pytest.approx(np.pi)  # inward
    assert phi[c + 10, c] == pytest.approx(np.pi / 2)  # y down: +y is +90 deg
    d = np.array([1.0, 1.0]) / np.sqrt(2)
    assert go.field_phi(K, d)[c + 10, c + 10] == pytest.approx(0.0)


@pytest.mark.parametrize("theta_deg", [12, 20, 31])
def test_fan_fit_recovers_a_fan(theta_deg):
    r, ring, mask = _geometry()
    d = np.array([0.6, -0.8])
    phi = go.field_phi(K, d)
    th = np.radians(theta_deg)
    a_out, a_in = 1e-6 * np.exp(-r / 20), 0.6e-6 * np.exp(-r / 15)   # outward brighter
    g_out = np.exp(-phi ** 2 / (2 * th ** 2))
    g_in = np.exp(-(np.abs(phi) - np.pi) ** 2 / (2 * th ** 2))
    one = np.where(np.abs(phi) < np.pi / 2, a_out * g_out, a_in * g_in) * mask
    A = one[..., None] * np.array([1.0, 0.9, 0.7])
    F, fitted = go.fan_fit(A, phi, ring, mask)
    assert np.degrees(fitted) == pytest.approx(theta_deg, abs=0.5)
    # exact up to the ring quantisation: a_out(r) varies within an integer ring
    assert np.abs(F - A)[mask].sum() < 0.02 * A[mask].sum()
    assert (F >= 0).all() and (F[~mask] == 0).all()


def test_add_and_replace_at_sources_crop_at_the_border():
    shape = (40, 50, 3)
    k = np.zeros((K, K, 3))
    k[K // 2, K // 2] = 1.0
    k[K // 2, K // 2 + 3] = 0.5
    out = go.add_at_sources(np.zeros(shape), [(2, 5), (48, 30)], np.full((2, 3), 10.0), [k, k])
    assert out[5, 2, 0] == 10.0 and out[5, 5, 0] == 5.0
    assert out[30, 48, 0] == 10.0 and out.sum() == pytest.approx(3 * (10 + 10 + 5))  # (48+3) cropped
    ref = np.full(shape, 7.0)
    mask = np.zeros((K, K), bool)
    mask[K // 2, K // 2 + 1] = True
    rep = go.replace_at_sources(out, ref, [(2, 5)], mask)
    assert rep[5, 3, 0] == 7.0 and rep[5, 2, 0] == 10.0


def test_round_fit_returns_ring_means():
    """The shortfall oracle's round basis (decision log 2026-12-04, re-plan): a round kernel comes
    back as itself, and any kernel as the mean of each integer ring inside the mask."""
    _, ring, mask = _geometry()
    round_k = (np.exp(-ring / 12.0) * mask)[..., None] * np.array([1.0, 0.8, 0.5])
    R = go.round_fit(round_k, ring, mask)
    assert np.allclose(R, round_k)
    rng = np.random.default_rng(0)
    A = rng.random((K, K, 3)) * mask[..., None]
    R = go.round_fit(A, ring, mask)
    sel = mask & (ring == 20)
    assert np.allclose(R[sel], A[sel].mean(axis=0))
    assert (R[~mask] == 0).all()


def test_crop_at_sources_inverts_add():
    k = np.random.default_rng(1).random((K, K, 3))
    frame = go.add_at_sources(np.zeros((400, 500, 3)), [(200, 150)], np.ones((1, 3)), [k])
    assert np.allclose(go.crop_at_sources(frame, [(200, 150)], K)[0], k)


def test_fan_fit_log_recovers_a_fan():
    """--fit log (decision log 2026-12-04): a target that is exactly a fan, with the model at 0,
    is recovered with the training loss near 0, and the log fit never ends above its start."""
    r, ring, mask = _geometry()
    d = np.array([0.6, -0.8])
    phi = go.field_phi(K, d)
    th = np.radians(20)
    a_out = 1e-6 * np.exp(-np.rint(r) / 20)                        # constant on each integer ring
    g = np.where(np.abs(phi) < np.pi / 2, np.exp(-phi ** 2 / (2 * th ** 2)),
                 0.5 * np.exp(-(np.abs(phi) - np.pi) ** 2 / (2 * th ** 2)))
    exact = ((a_out * g) * mask)[..., None] * np.array([1.0, 0.9, 0.7])
    base = np.zeros_like(exact)
    start = go.mask_log_loss(exact, base, go.fan_fit(exact, phi, ring, mask)[0], mask)
    F, fitted, loss = go.fan_fit_log(exact, base, exact, phi, ring, mask)
    assert loss <= start * (1 + 1e-9) + 1e-9     # both ~0 here: an absolute floor for rounding
    assert loss / (mask.sum() * 3) < 1e-3                          # mean |log error| per value
    assert np.degrees(fitted) == pytest.approx(20, abs=1)
    assert go.mask_log_loss(exact, base, F, mask) == pytest.approx(loss, rel=1e-9)
