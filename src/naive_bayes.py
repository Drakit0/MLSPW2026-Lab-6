import numpy as np


class NaiveBayesClassifier:
    """
    Naive Bayes Classifier for binary features.
    
    This classifier implements the Naive Bayes algorithm with Laplace smoothing
    for binary classification tasks.
    """
    
    def __init__(self, alpha: float = 1.0):
        """
        Initializes the Naive Bayes Classifier.

        Args:
            alpha (float): Laplace smoothing parameter. Defaults to 1.0.

        Attributes:
            alpha (float): Smoothing parameter for Laplace smoothing.
            classes (np.ndarray): Unique classes found in the training data.
            priors (dict): Prior probabilities P(y) for each class.
            likelihoods (dict): Likelihood probabilities P(x_i|y) for each feature given each class.
        """
        self.alpha = alpha
        self.classes = None
        self.priors = None
        self.likelihoods = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Fits the Naive Bayes classifier to the training data.
        
        This method computes:
        1. Prior probabilities P(y) for each class
        2. Likelihood probabilities P(x_i|y) for each feature given each class
        
        The likelihoods are computed with Laplace smoothing to avoid zero probabilities:
        P(x_i=1|y) = (count(x_i=1, y) + alpha) / (count(y) + 2*alpha)

        Args:
            X (np.ndarray): The input features, with shape (m, n), where m is the number of examples 
                           and n is the number of features. Features should be binary (0 or 1).
            y (np.ndarray): The true labels of the data, with shape (m,).

        Updates:
            self.classes: Unique classes in y.
            self.priors: Dictionary mapping each class to its prior probability.
            self.likelihoods: Dictionary mapping each class to an array of feature likelihoods.
        """
        # TODO: Get unique classes from y
        self.classes = None
        
        # TODO: Compute prior probabilities P(y) for each class
        # Hint: P(y=c) = count(y=c) / total_samples
        self.priors = None
        
        # TODO: Compute likelihoods P(x_i=1|y) for each feature and class with Laplace smoothing
        # Hint: For each class c, compute (sum of feature values for class c + alpha) / (count of class c + 2*alpha)
        self.likelihoods = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts class labels for samples in X.
        
        For each sample, computes the posterior probability for each class using:
        log P(y|x) ∝ log P(y) + Σ log P(x_i|y)
        
        Returns the class with highest posterior probability.

        Args:
            X (np.ndarray): The input features, with shape (m, n), where m is the number of samples 
                           and n is the number of features.

        Returns:
            np.ndarray: Array of shape (m,) containing the predicted class label for each sample.
        """
        # TODO: Implement prediction
        # For each sample:
        #   1. Compute log posterior for each class: log P(y) + sum of log P(x_i|y)
        #   2. Return the class with highest log posterior
        # Hint: For binary features, P(x_i|y) = likelihood if x_i=1, else (1-likelihood)
        predictions = None
        
        return predictions

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts probability estimates for all classes for samples in X.
        
        Computes normalized probabilities by exponentiating log posteriors and normalizing.

        Args:
            X (np.ndarray): The input features, with shape (m, n), where m is the number of samples 
                           and n is the number of features.

        Returns:
            np.ndarray: Array of shape (m, n_classes) containing the probability of each class 
                       for each sample.
        """
        # TODO: Implement probability prediction
        # 1. Compute log posteriors for each class
        # 2. Convert to probabilities using softmax: exp(log_posterior) / sum(exp(log_posteriors))
        probabilities = None
        
        return probabilities

    def _compute_log_posterior(self, x: np.ndarray) -> dict:
        """
        Computes the log posterior probability for a single sample.
        
        Uses the formula: log P(y|x) ∝ log P(y) + Σ log P(x_i|y)

        Args:
            x (np.ndarray): A single sample with shape (n,) where n is the number of features.

        Returns:
            dict: Dictionary mapping each class to its log posterior probability.
        """
        log_posteriors = {}
        
        for c in self.classes:
            # TODO: Compute log prior
            log_prior = None
            
            # TODO: Compute log likelihood sum
            # For each feature i: if x[i]=1, add log(likelihood[i]), else add log(1-likelihood[i])
            log_likelihood = None
            
            log_posteriors[c] = log_prior + log_likelihood
        
        return log_posteriors
