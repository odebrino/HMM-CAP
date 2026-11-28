import math

def gaussian_density(y, mean, sigma):

    z = (y - mean) / sigma
    density = (math.exp((-z ** 2) / 2)) / (sigma * math.sqrt(2 * math.pi))

    return density

def update_quiet_prob(hmm, y, prior_quiet):

    quiet_density = gaussian_density(y, hmm.mean, hmm.sigma["quiet"])
    agitated_density = gaussian_density(y, hmm.mean, hmm.sigma["agitated"])

    quiet_weight = quiet_density * prior_quiet
    agitated_weight = agitated_density * (1 - prior_quiet)

    p_quiet_given_y = quiet_weight / (quiet_weight + agitated_weight)

    return p_quiet_given_y

def predict_quiet_prob(hmm, posterior_quiet):

    quiet_to_quiet = hmm.transition_prob["quiet"][0]
    agitated_to_quiet = hmm.transition_prob["agitated"][0]

    quiet_weight = posterior_quiet * quiet_to_quiet
    agitated_weight = (1 - posterior_quiet) * agitated_to_quiet

    return quiet_weight + agitated_weight

def filter_quiet_probs(hmm, observations):

    filtered_quiet_probs = []
    prior_quiet = hmm.stationary_probs()[0]

    for y in observations:

        posterior_quiet = update_quiet_prob(hmm, y, prior_quiet)
        filtered_quiet_probs.append(posterior_quiet)

        prior_quiet = predict_quiet_prob(hmm, posterior_quiet)

    return filtered_quiet_probs
