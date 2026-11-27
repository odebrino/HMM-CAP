import numpy as np
from model import GaussianHMM

def simulate(hmm, readings, seed):
    """ Simulates an observation and state from determined probabilities of change of state. """

    observations = []
    states = []

    rng = np.random.default_rng(seed = seed)
    possible_states = ["quiet", "agitated"]

    agitated_to_quiet = hmm.transition_prob["agitated"][0]
    quiet_to_agitated = hmm.transition_prob["quiet"][1]
    prob_quiet = agitated_to_quiet/(agitated_to_quiet + quiet_to_agitated)
    prob_agitated = 1 - prob_quiet
    state = rng.choice(a = possible_states,  p = [prob_quiet, prob_agitated])

    for x in range(readings):

        observation = rng.normal(hmm.mean, scale = hmm.sigma[state])
        observations.append(observation)
        states.append(state)
        state = rng.choice(a = possible_states, p = hmm.transition_prob[state])

    return(observations, states)

if __name__ == "__main__":

    transition_prob = {"quiet": [0.9, 0.1], "agitated": [0.2, 0.8]}
    sigma = {"quiet": 1.0, "agitated": 3.0}

    hmm = GaussianHMM(0, transition_prob = transition_prob, sigma = sigma)
    observations, states = simulate(hmm, 5, 42)

    print(observations)
    print(states)
