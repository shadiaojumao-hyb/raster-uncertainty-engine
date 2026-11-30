"""End-to-end demo of the `raster_uncertainty` Python module.

Run from the repository root after `maturin develop --release`:

    python examples/python_demo.py
"""

from __future__ import annotations

import numpy as np

import raster_uncertainty as rue

rng = np.random.default_rng(7)
H = W = 128


def banner(title: str) -> None:
    print(f"\n=== {title} ===")


def _dual_eps() -> float:
    """Recover |dLST/deps| from the engine's dual-number variance algebra.

    With only sigma_eps != 0 the returned variance is exactly (dLST/deps * sigma_eps)^2.
    """
    rad = np.array([[9.5]])
    _, var = rue.lst(rad, 0.985, 0.72, 291.0, 0.0, 1.0, 0.0, 0.0)
    return float(np.sqrt(var[0, 0]))


def main() -> None:
    print(f"raster_uncertainty version: {rue.version()}")

    # ---------------------------------------------------------------- bandmath
    banner("1. fused calibration + NDVI + analytic covariance")
    dn = np.empty((2, H, W), dtype=np.float64)
    dn[0] = rng.uniform(0.20, 0.35, size=(H, W))  # red
    dn[1] = rng.uniform(0.45, 0.75, size=(H, W))  # nir
    dn_var = rng.uniform(1e-5, 4e-5, size=(2, H, W))

    gain = np.array([1.02, 0.98])
    offset = np.array([0.01, -0.005])
    gain_std = np.array([0.01, 0.01])
    offset_std = np.array([0.002, 0.002])

    ndvi, ndvi_var = rue.ndvi(
        dn, dn_var, gain, offset, gain_std, offset_std, red_band=0, nir_band=1
    )
    print(f"ndvi  shape={ndvi.shape} range=[{ndvi.min():.4f}, {ndvi.max():.4f}]")
    print(f"ndvi sigma mean={np.sqrt(ndvi_var).mean():.3e} (analytic)")

    # Full per-pixel band covariance cube [B, B, H, W] must agree with the
    # independent-variance layout when the off-diagonal blocks are zero.
    cov_cube = np.zeros((2, 2, H, W))
    cov_cube[0, 0] = dn_var[0]
    cov_cube[1, 1] = dn_var[1]
    ndvi_full, ndvi_full_var = rue.ndvi_full(
        dn, cov_cube, gain, offset, gain_std, offset_std, red_band=0, nir_band=1
    )
    print(
        f"ndvi_full parity: nominal={np.array_equal(ndvi, ndvi_full)}, "
        f"max variance diff={np.abs(ndvi_var - ndvi_full_var).max():.1e}"
    )

    cal, cal_var = rue.calibrate(
        dn, dn_var, gain, offset, gain_std, offset_std, red_band=0, nir_band=1
    )
    print(f"calibrated band 0: mean={cal[0].mean():.4f}, sigma={np.sqrt(cal_var[0]).mean():.3e}")

    # ----------------------------------------------------------------- autodiff
    banner("2. LST retrieval with dual-number gradients")
    radiance = 9.45 + 0.10 * np.sin(np.linspace(0, 8, W))[None, :] + 0.05 * np.cos(
        np.linspace(0, 6, H)
    )[:, None]
    eps, tau, ta = 0.985, 0.72, 291.0
    lst, lst_var = rue.lst(
        radiance,
        eps,
        tau,
        ta,
        sigma_radiance=0.01 * radiance.mean(),
        sigma_eps=0.005,
        sigma_tau=0.01,
        sigma_ta=0.5,
    )
    print(f"LST mean={lst.mean():.3f} K, sigma mean={np.sqrt(lst_var).mean():.3f} K")

    # The same gradient, re-derived with a central difference in Python.
    h = 1e-4
    hi = rue.lst(radiance, eps + h, tau, ta, 0.0, 0.0, 0.0, 0.0)[0][0, 0]
    lo = rue.lst(radiance, eps - h, tau, ta, 0.0, 0.0, 0.0, 0.0)[0][0, 0]
    eps_fd = (hi - lo) / (2.0 * h)
    dual = _dual_eps()
    print(
        f"|dLST/deps|: dual={dual:.6e}, finite-diff={abs(eps_fd):.6e}, "
        f"rel err={abs(dual - abs(eps_fd)) / abs(eps_fd):.2e}"
    )

    # ------------------------------------------------------------------ spatial
    banner("3. spatial-autocorrelation propagation")
    smooth = 250.0 + 4.0 * np.sin(np.arange(H)[:, None] * 0.01) + 3.0 * np.cos(
        np.arange(W)[None, :] * 0.013
    )
    smooth_var = np.full((H, W), 0.64)

    _, g_var = rue.spatial(
        smooth, smooth_var, r0=2.0, correlation="gaussian", operator="gaussian", window=5
    )
    _, s_var = rue.spatial(
        smooth, smooth_var, r0=2.0, correlation="exponential", operator="sobel", window=3
    )
    _, slope_var = rue.spatial(
        smooth, smooth_var, r0=3.0, correlation="gaussian", operator="slope", window=3, cellsize=30.0
    )
    print(f"gaussian5x5: nominal sigma={np.sqrt(g_var).mean():.4f}")
    print(f"sobel      : gradient sigma={np.sqrt(s_var).mean():.4f}")
    print(f"horn slope : sigma={np.sqrt(slope_var).mean():.4f} deg equivalent")

    # --------------------------------------------------------------- monte carlo
    banner("4. streaming spatial Monte-Carlo (Welford + Chan)")
    base = np.full((64, 64), 0.5)
    mc_sigma = np.full((64, 64), 0.02)

    lin_mean, lin_var, _, _ = rue.monte_carlo(
        base, mc_sigma, iterations=20_000, seed=1234, range=2.0, operator="linear"
    )
    print(f"linear   : mean ~ {lin_mean.mean():.6f}, sigma ~ {np.sqrt(lin_var).mean():.6f} (input 0.02)")

    mean, var, flip, entropy = rue.monte_carlo(
        base, mc_sigma, iterations=20_000, seed=1234, range=2.0, operator="threshold", threshold=0.5
    )
    print(f"threshold: P(class=1) ~ {mean.mean():.4f}, sigma ~ {np.sqrt(var).mean():.4f}")
    print(f"flip rate mean={flip.mean():.4f}, entropy mean={entropy.mean():.4f} (ln2={np.log(2):.4f})")

    # Determinism: identical seed produces bit-identical moments.
    again = rue.monte_carlo(
        base, mc_sigma, iterations=20_000, seed=1234, range=2.0, operator="threshold", threshold=0.5
    )
    print(
        "bit-identical rerun:",
        all(np.array_equal(a, b) for a, b in zip((mean, var, flip, entropy), again)),
    )

    # --------------------------------------------------------------- morphology
    banner("5. morphological operators in the Monte-Carlo engine")
    speckle = (rng.random((48, 48)) > 0.45).astype(np.float64)
    for op in ("erode", "dilate", "open"):
        m, v, *_ = rue.monte_carlo(
            speckle, np.full_like(speckle, 1e-6), iterations=8, seed=3, operator=op
        )
        print(f"{op:6s}: mean cover={m.mean():.4f}, variance avg={v.mean():.3e}")


if __name__ == "__main__":
    main()