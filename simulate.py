import numpy as np

def simulate(readings, seed):
    """ Simulates an observation and state from determined probabilities of change of state. """

    observations = []
    states = []

    rng = np.random.default_rng(seed = seed)
    possible_states = ["quiet", "agitated"]
    transition_prob = {"quiet": [0.9, 0.1], "agitated": [0.2, 0.8]}

    agitated_to_quiet = transition_prob["agitated"][0]
    quiet_to_agitated = transition_prob["quiet"][1]
    prob_quiet = agitated_to_quiet/(agitated_to_quiet + quiet_to_agitated)
    prob_agitated = 1 - prob_quiet
    state = rng.choice(a = possible_states,  p = [prob_quiet, prob_agitated])

    for x in range(readings):

        if state == "quiet":
            sigma = 1.0
        else:
            sigma = 3.0

        observation = rng.normal(loc = 0, scale = sigma)
        observations.append(observation)
        states.append(state)
        state = rng.choice(a = possible_states, p = transition_prob[state])

    return(observations, states)

if __name__ == "__main__":
    observations, states = simulate(5, 42)
    print(observations)
    print(states)
