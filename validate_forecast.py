import csv
from dataclasses import asdict
from itertools import product
from math import exp, isclose, isfinite, pi, sqrt
from sys import stdout

from filter import forecast_trace
from model import GaussianHMM
from simulate import simulate


def path_mass(hmm, states, readings):
    names = ("quiet", "agitated")
    mass = hmm.stationary_probs()[states[0]]
    for t, (state, y) in enumerate(zip(states, readings)):
        name = names[state]
        if t:
            mass *= hmm.transition_prob[names[states[t - 1]]][state]
        if y is not None:
            sd = hmm.sigma[name]
            mass *= exp(-0.5 * ((y - hmm.mean) / sd) ** 2) / (sd * sqrt(2 * pi))
    return mass


def close(actual, expected):
    if not isclose(actual, expected, abs_tol=1e-13, rel_tol=1e-12):
        raise AssertionError((actual, expected))


def check(hmm, ys):
    rows = list(forecast_trace(hmm, ys))
    for t, row in enumerate(rows):
        paths = list(product(range(2), repeat=t + 1))
        before = [path_mass(hmm, s, ys[:t] + [None]) for s in paths]
        after = [path_mass(hmm, s, ys[:t + 1]) for s in paths]
        prior = sum(w for s, w in zip(paths, before) if s[-1] == 0) / sum(before)
        close(row.prior_quiet, prior)
        close(row.variance, prior * hmm.sigma["quiet"] ** 2 + (1-prior) * hmm.sigma["agitated"] ** 2)
        close(row.posterior_quiet, sum(w for s, w in zip(paths, after) if s[-1] == 0) / sum(after))
        if ys[t] is None:
            assert row.log_score is None and row.density is None
        else:
            close(exp(row.log_score), sum(after) / sum(before))
            close(row.density, sum(after) / sum(before))
    return rows


if __name__ == "__main__":
    example = GaussianHMM(0, {"quiet": [0.9, 0.1], "agitated": [0.2, 0.8]}, {"quiet": 1, "agitated": 3})
    readings, _ = simulate(example, 6, 42)
    readings[2:4] = [None, None]
    rows = check(example, readings)
    for rho, ratio in [(0, 9), (0.95, 1)]:
        stay = (1 + rho) / 2
        control = GaussianHMM(0, {"quiet": [stay, 1-stay], "agitated": [1-stay, stay]}, {"quiet": 1, "agitated": sqrt(ratio)})
        check(control, readings)
    assert isfinite(next(forecast_trace(example, [1000])).log_score)
    assert next(forecast_trace(example, [float("nan")])).log_score is None
    writer = csv.DictWriter(stdout, ["t", "reading", *asdict(rows[0])])
    writer.writeheader()
    for t, (reading, row) in enumerate(zip(readings, rows), 1):
        writer.writerow({"t": t, "reading": reading, **asdict(row)})
