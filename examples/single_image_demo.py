"""End-to-end demo: one plain single-band raster in, uncertainty products out.

Run from the repository root after `maturin develop --release`:

    python examples/single_image_demo.py

The script only requires numpy. It builds a synthetic 256x256 radiance scene
(water / vegetation / bare soil patches plus a smooth gradient and sensor
noise), then exercises the zero-prior workflow:

    blind noise + range estimation
        -> spatially correlated error propagation
        -> variance attribution / dominant-source map
        -> zonal totals with correlated uncertainty
"""

import numpy as np

import raster_uncertainty as ru


def make_scene(h=256, w=256, noise_sigma=3.5, seed=7):
    """Synthetic at-sensor radiance [W m-2 sr-1 um-1] with known noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    yy, xx = y / h, x / w

    # Water in the lower-left, vegetation in the upper-right, bare soil between.
    water = ((yy - 0.75) ** 2 + (xx - 0.25) ** 2) < 0.045
    veg = ((yy - 0.25) ** 2 + (xx - 0.75) ** 2) < 0.06
    soil = ~(water | veg)

    clean = np.empty((h, w), dtype=np.float64)
    clean[water] = 8.4 + 0.02 * (x[water] - 128.0) / 128.0
    clean[veg] = 10.2 + 0.03 * (y[veg] - 128.0) / 128.0
    clean[soil] = 9.4 + 0.5 * np.sin(0.03 * y[soil]) * np.cos(0.025 * x[soil])

    noisy = clean + noise_sigma * rng.standard_normal((h, w))
    zones = np.zeros((h, w), dtype=np.uint32)
    zones[water] = 1
    zones[veg] = 2
    zones[soil] = 3
    return noisy, zones, clean


def main():
    image, zones, _ = make_scene()
    print(f"module version      : {ru.version()}")
    print(f"scene               : {image.shape}, dtype={image.dtype}, C={image.flags['C_CONTIGUOUS']}")

    # 1) One-click pipeline: the only mandatory input is the image itself.
    result = ru.analyze_single_image_pipeline(
        image,
        block=32,
        max_lag=5,
        flat_fraction=0.05,
        threshold=float(np.median(image)),
        zone_mask=zones,
    )

    print("\n--- blind estimation (zero prior) ---")
    print(f"estimated sigma     : {result['global_sigma']:.4f}  (injected 3.5)")
    print(f"estimated range r0  : {result['r0']:.3f} px")
    var = result["variance"]
    print(f"variance map        : mean={var.mean():.4f}, p5={np.percentile(var, 5):.4f}, "
          f"p95={np.percentile(var, 95):.4f}")

    # 2) Correlated propagation through a 3x3 Gaussian filter.
    smoothed = result["smoothed"]
    smoothed_var = result["smoothed_variance"]
    print("\n--- spatially correlated propagation ---")
    print(f"smoothed            : mean={smoothed.mean():.4f}, std={smoothed.std():.4f}")
    print(f"output sd           : mean={np.sqrt(np.maximum(smoothed_var, 0)).mean():.4f}")

    prob = result["flip_probability"]
    if prob is not None:
        print(f"P(filtered > median): mean={prob.mean():.4f}, "
              f"pixels>0.9={int((prob > 0.9).sum())}, pixels<0.1={int((prob < 0.1).sum())}")

    # 3) Zonal totals: naive vs spatially correlated uncertainty.
    print("\n--- zonal totals (correlation-aware) ---")
    print(f"{'zone':>4} {'pixels':>7} {'sum':>12} {'mean':>9} "
          f"{'naive sd':>10} {'corr sd':>10} {'inflation':>10}")
    for zone in result["zones"]:
        inflation = zone["correlated_std"] / zone["naive_std"] if zone["naive_std"] else float("nan")
        print(f"{zone['zone_id']:>4} {zone['pixel_count']:>7} {zone['zone_sum']:>12.2f} "
              f"{zone['zone_mean']:>9.4f} {zone['naive_std']:>10.4f} "
              f"{zone['correlated_std']:>10.4f} {inflation:>9.2f}x")

    # 4) Independent estimate_noise call, exposing lag correlations.
    var_map, sigma, r0, lags = ru.estimate_noise(image, block=32, max_lag=5, flat_fraction=0.05)
    print("\n--- estimate_noise ---")
    print(f"sigma={sigma:.4f}, r0={r0:.3f}, lag rho={np.round(lags, 4)}")

    # 5) Variance attribution for the 4-parameter mono-window LST model.
    #    The estimated radiance sigma feeds the attribution as input uncertainty.
    lst = ru.lst(image, 0.985, 0.72, 291.0, 0.05, 0.005, 0.01, 0.5)
    shares, lst_var, dominant = ru.attribute_lst(
        image,
        eps=0.985,
        tau=0.72,
        ta=291.0,
        sigma_radiance=0.05,
        sigma_eps=0.005,
        sigma_tau=0.01,
        sigma_ta=0.5,
    )
    names = ["radiance", "emissivity", "transmittance", "air temperature"]
    print("\n--- per-pixel variance attribution (LST) ---")
    for i, name in enumerate(names):
        print(f"  {name:<16} share mean={shares[i].mean():.3f}  "
              f"p95={np.percentile(shares[i], 95):.3f}")
    print(f"  shares sum error  : {np.abs(shares.sum(axis=0) - 1.0).max():.2e}")
    print(f"  LST variance mean : {lst_var.mean():.4f}")
    print("  dominant source   :", {name: int((dominant == i).sum()) for i, name in enumerate(names)})

    # 6) Bounded Monte Carlo (reflectance-like quantity) never leaves [0, 1].
    refl = np.clip((image - image.min()) / (image.max() - image.min()), 0.0, 1.0)
    mc = ru.monte_carlo_bounded(
        refl.astype(np.float64),
        np.full_like(refl, 0.05),
        iterations=500,
        seed=2026,
        operator="threshold",
        threshold=0.5,
        domain="unit",
    )
    mean, mc_var, flip_rate, entropy = mc
    print("\n--- bounded Monte Carlo (unit interval) ---")
    print(f"  output mean range : [{mean.min():.4f}, {mean.max():.4f}]")
    print(f"  flip rate mean    : {flip_rate.mean():.4f}, entropy mean={entropy.mean():.4f}")
    print(f"  all finite/in [0,1]: {bool(np.isfinite(mean).all() and (mean >= 0).all() and (mean <= 1).all())}")


if __name__ == "__main__":
    main()