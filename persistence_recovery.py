"""Reproduce the December conditional persistence estimate and its control."""

import argparse
import json
import math
import platform
from pathlib import Path
from statistics import median

import numpy as np

from filter import forecast_trace
from model import GaussianHMM
from simulate import simulate


def symmetric_model(rho, variance_ratio):
    stay = (1 + rho) / 2
    transitions = {"quiet": [stay, 1 - stay], "agitated": [1 - stay, stay]}
    return GaussianHMM(0, transitions, {"quiet": 1, "agitated": math.sqrt(variance_ratio)})


def likelihood_profile(readings, grid, variance_ratio):
    scores = []
    for rho in grid:
        forecasts = forecast_trace(symmetric_model(rho, variance_ratio), readings)
        scores.append(sum(step.log_score for step in forecasts))
    return scores


def run():
    grid = [i / 20 for i in range(20)]
    true_rho = 0.70
    series_length = 500
    variance_ratio = 9
    generating_model = symmetric_model(true_rho, variance_ratio)
    fits = []
    for seed in range(20):
        readings, _ = simulate(generating_model, series_length, seed)
        scores = likelihood_profile(readings, grid, variance_ratio)
        best = int(np.argmax(scores))
        fits.append({"seed": seed, "rho_hat": grid[best], "max_log_likelihood": scores[best]})

    control_seed = 0
    control_readings, _ = simulate(symmetric_model(true_rho, 1), series_length, control_seed)
    control_scores = likelihood_profile(control_readings, grid, 1)
    normal_score = -0.5 * (series_length * math.log(2 * math.pi) + sum(y*y for y in control_readings))
    np.testing.assert_allclose(control_scores, normal_score, rtol=0, atol=1e-10)

    estimates = [fit["rho_hat"] for fit in fits]
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "settings": {
            "true_rho": true_rho, "series_length": series_length, "grid": grid,
            "mean": 0, "stationary_quiet_probability": 0.5,
            "quiet_variance": 1, "agitated_variance": variance_ratio,
        },
        "fits": fits,
        "summary": {
            "series": len(fits), "median": median(estimates),
            "minimum": min(estimates), "maximum": max(estimates),
        },
        "equal_variance_control": {
            "seed": control_seed, "variance_ratio": 1,
            "log_likelihood_by_grid_point": control_scores,
            "log_likelihood_range": max(control_scores) - min(control_scores),
            "standard_normal_log_likelihood": normal_score,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Destination JSON file")
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"]))
    print("Equal-variance log-likelihood range:", result["equal_variance_control"]["log_likelihood_range"])
