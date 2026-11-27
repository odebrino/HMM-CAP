class GaussianHMM:
    """ """

    def __init__(self, mean, transition_prob, sigma):
        self.mean = mean
        self.transition_prob = transition_prob
        self.sigma = sigma
