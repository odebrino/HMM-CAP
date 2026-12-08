import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from filter import forecast_trace, mixture_update
from model import GaussianHMM
from simulate import simulate


def score_trajectory(hmm, config, seed):
    warmup = config["warmup"]
    ys, _ = simulate(hmm, warmup + config["scored"], seed)
    gains = []
    for t, (y, forecast) in enumerate(zip(ys, forecast_trace(hmm, ys))):
        if t >= warmup:
            marginal, _ = mixture_update(hmm, y, config["quiet_probability"])
            gains.append(forecast.log_score - marginal)
    return float(np.mean(gains)), max(map(abs, gains))


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def make_figure(path, summary):
    fig, ax = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    for index, ratio in enumerate(sorted({r["ratio"] for r in summary})):
        color = ["#455665", "#155789", "#a45519"][index % 3]
        marker = ["s", "o", "^"][index % 3]
        group = [r for r in summary if r["ratio"] == ratio]
        ax.errorbar([r["rho"] for r in group], [r["gain"] for r in group],
                    yerr=[1.96*r["mcse"] for r in group], color=color, marker=marker,
                    markerfacecolor="white", capsize=4, label=f"Variance ratio {ratio}")
    ax.set(xlabel="Regime persistence (ρ)", ylabel="Mean log-score gain (nats per reading)",
           title="Forecast gain from known regime persistence")
    ax.set_xticks(sorted({r["rho"] for r in summary}))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(config, output):
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    replications, summary = [], []
    p = config["quiet_probability"]
    for i, ratio in enumerate(config["variance_ratios"]):
        for j, rho in enumerate(config["persistence"]):
            a12, a21 = (1-rho)*(1-p), (1-rho)*p
            transitions = {"quiet": [1-a12, a12], "agitated": [a21, 1-a21]}
            sd = math.sqrt(config["quiet_variance"])
            hmm = GaussianHMM(config["mean"], transitions, {"quiet": sd, "agitated": sd*math.sqrt(ratio)})
            gains, maximum = [], 0.0
            seeds = np.random.SeedSequence([config["seed"], i, j]).spawn(config["replications"])
            for index, sequence in enumerate(seeds):
                seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
                mean, max_abs = score_trajectory(hmm, config, seed)
                gains.append(mean)
                maximum = max(maximum, max_abs)
                replications.append(dict(ratio=ratio, rho=rho, replication=index+1, seed=seed, gain=mean))
            if (rho == 0 or ratio == 1) and maximum > 1e-12:
                raise ArithmeticError(f"Control mismatch: {maximum}")
            summary.append(dict(ratio=ratio, rho=rho, gain=float(np.mean(gains)),
                                mcse=float(np.std(gains, ddof=1)/math.sqrt(len(gains))),
                                max_abs_per_reading=maximum))
    write_table(output/"trajectory_gains.csv", replications)
    write_table(output/"gain_summary.csv", summary)
    make_figure(output/"oracle_gain.png", summary)
    record = dict(settings=config, runtime_seconds=time.perf_counter()-started,
                  numpy=np.__version__, matplotlib=matplotlib.__version__)
    (output/"run.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("december_oracle.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.output)
