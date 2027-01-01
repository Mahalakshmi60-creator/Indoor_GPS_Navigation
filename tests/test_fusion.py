"""Tests for EKF covariance validity, particle normalization, ESS resampling, and map penalties."""

from __future__ import annotations

import numpy as np

from indoor_nav.fusion.ekf import NavigationEKF
from indoor_nav.fusion.map_constraints import MapConstraintModel
from indoor_nav.fusion.particles import NavigationParticleFilter
from indoor_nav.mapping.probabilistic_map import create_synthetic_corridor_map


def test_ekf_maintains_symmetric_psd_covariance() -> None:
    ekf = NavigationEKF(init_xy=(1.0, 2.0), init_yaw_rad=0.0)
    for _ in range(25):
        ekf.predict_displacement(
            delta_xy=np.array([0.4, 0.1]),
            delta_cov_2x2=np.array([[0.05, 0.01], [0.01, 0.04]]),
            delta_yaw_rad=0.02,
        )
        ekf.update_heading(0.25, yaw_std_rad=0.2)
    cov = ekf.state.cov
    assert np.allclose(cov, cov.T, atol=1e-9)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert np.all(np.isfinite(ekf.state.mean))


def test_particle_filter_normalization_and_resampling() -> None:
    pf = NavigationParticleFilter(num_particles=200, init_xy=(2.0, 2.0), seed=9)
    pf.predict_displacement(np.array([0.5, 0.0]), delta_cov_2x2=np.eye(2) * 0.04)
    # Create skewed log-weights to force low ESS and resampling
    lw = np.full(200, -10.0)
    lw[0] = 0.0
    pf.normalize_weights_from_log(lw)
    assert np.isclose(np.sum(pf.weights), 1.0)
    assert pf.effective_sample_size() < 20.0
    resampled = pf.resample_if_needed()
    assert resampled
    assert np.isclose(np.sum(pf.weights), 1.0)
    assert np.isclose(pf.effective_sample_size(), 200.0)


def test_map_constraint_penalties_wall_free_unknown_softened() -> None:
    pmap = create_synthetic_corridor_map(width_m=18.0, height_m=14.0, resolution_m_per_px=0.10, uncertain_wall_zone=True)
    mc = MapConstraintModel(pmap, wall_penalty_strength=3.5, unknown_penalty_strength=0.25, softening_confidence_floor=0.15)

    pts = np.array(
        [
            [2.0, 2.0],   # confidently free corridor
            [8.0, 6.0],   # confidently occupied central wall
            [12.2, 6.0],  # uncertain wall patch
            [-5.0, -5.0], # out of bounds
        ]
    )
    scores = mc.score_positions(pts)
    assert scores[0] > scores[2] > scores[1]  # free > uncertain wall > confident wall
    assert np.all(np.isfinite(scores))       # no hard -inf rejection
