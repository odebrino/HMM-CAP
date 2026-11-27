class GaussianHMM:
    """ """

    def __init__(self, mean, transition_prob, sigma):
        self.mean = mean
        self.transition_prob = transition_prob
        self.sigma = sigma

    def stationary_probs(self):
 
        agitated_to_quiet = self.transition_prob["agitated"][0]
        quiet_to_agitated = self.transition_prob["quiet"][1]

        prob_quiet = agitated_to_quiet/(agitated_to_quiet + quiet_to_agitated)
        prob_agitated = 1 - prob_quiet

        return(prob_quiet, prob_agitated)
