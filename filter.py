import math
from dataclasses import dataclass

import numpy as np


def gaussian_log_density(y, mean, sigma):
    z = (y - mean) / sigma
    return -0.5 * z * z - math.log(sigma) - 0.5 * math.log(2 * math.pi)


def gaussian_density(y, mean, sigma):
    return math.exp(gaussian_log_density(y, mean, sigma))


def mixture_update(hmm, y, prior_quiet):
    quiet = gaussian_log_density(y, hmm.mean, hmm.sigma["quiet"])
    agitated = gaussian_log_density(y, hmm.mean, hmm.sigma["agitated"])
    if prior_quiet == 0:
        return agitated, 0.0
    if prior_quiet == 1:
        return quiet, 1.0
    quiet += math.log(prior_quiet)
    agitated += math.log1p(-prior_quiet)
    score = float(np.logaddexp(quiet, agitated))
    return score, math.exp(quiet - score)


def update_quiet_prob(hmm, y, prior_quiet):
    if y is None or math.isnan(y):
        return prior_quiet
    return mixture_update(hmm, y, prior_quiet)[1]


def predict_quiet_prob(hmm, posterior_quiet):
    quiet_to_quiet = hmm.transition_prob["quiet"][0]
    agitated_to_quiet = hmm.transition_prob["agitated"][0]
    return posterior_quiet * quiet_to_quiet + (1 - posterior_quiet) * agitated_to_quiet


@dataclass(frozen=True)
class Forecast:
    prior_quiet: float
    variance: float
    density: float | None
    log_score: float | None
    posterior_quiet: float


def forecast_trace(hmm, observations):
    """Issue a forecast before each reading and carry the transition across gaps."""
    prior = hmm.stationary_probs()[0]
    for y in observations:
        variance = prior * hmm.sigma["quiet"] ** 2 + (1 - prior) * hmm.sigma["agitated"] ** 2
        if y is None or math.isnan(y):
            score, density, posterior = None, None, prior
        else:
            score, posterior = mixture_update(hmm, y, prior)
            density = math.exp(score)
        yield Forecast(prior, variance, density, score, posterior)
        prior = predict_quiet_prob(hmm, posterior)


def filter_quiet_probs(hmm, observations):
    return [step.posterior_quiet for step in forecast_trace(hmm, observations)]
