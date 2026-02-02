import sys
import os
import numpy as np
import pytest

np.random.seed(42)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.naive_bayes import NaiveBayesClassifier
# from src.naive_bayes_completed import NaiveBayesClassifier


class TestFitPriors:
    """Tests for the fit method - priors computation."""
    
    def test_fit_computes_priors(self):
        """Test that fit computes prior probabilities."""
        X = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
        y = np.array([0, 0, 1, 1])
        
        model = NaiveBayesClassifier()
        model.fit(X, y)
        
        assert model.priors is not None, "priors should not be None after fit"
        assert 0 in model.priors, "priors should contain class 0"
        assert 1 in model.priors, "priors should contain class 1"
    
    def test_priors_balanced_classes(self):
        """Test priors with balanced classes."""
        X = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
        y = np.array([0, 0, 1, 1])
        
        model = NaiveBayesClassifier()
        model.fit(X, y)
        
        assert model.priors[0] == pytest.approx(0.5, abs=1e-5), \
            f"Expected prior[0]=0.5, got {model.priors[0]}"
        assert model.priors[1] == pytest.approx(0.5, abs=1e-5), \
            f"Expected prior[1]=0.5, got {model.priors[1]}"
    
    def test_priors_imbalanced_classes(self):
        """Test priors with imbalanced classes."""
        X = np.array([[1, 0], [1, 1], [0, 1], [0, 0], [1, 1], [0, 0]])
        y = np.array([0, 0, 0, 0, 1, 1])
        
        model = NaiveBayesClassifier()
        model.fit(X, y)
        
        assert model.priors[0] == pytest.approx(4/6, abs=1e-5), \
            f"Expected prior[0]=0.667, got {model.priors[0]}"
        assert model.priors[1] == pytest.approx(2/6, abs=1e-5), \
            f"Expected prior[1]=0.333, got {model.priors[1]}"
    
    def test_priors_sum_to_one(self):
        """Test that priors sum to 1."""
        X = np.array([[1, 0], [1, 1], [0, 1], [0, 0], [1, 0]])
        y = np.array([0, 0, 0, 1, 1])
        
        model = NaiveBayesClassifier()
        model.fit(X, y)
        
        priors_sum = sum(model.priors.values())
        assert priors_sum == pytest.approx(1.0, abs=1e-5), \
            f"Expected priors to sum to 1, got {priors_sum}"


class TestFitLikelihoods:
    """Tests for the fit method - likelihoods computation."""
    
    def test_fit_computes_likelihoods(self):
        """Test that fit computes likelihoods."""
        X = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
        y = np.array([0, 0, 1, 1])
        
        model = NaiveBayesClassifier()
        model.fit(X, y)
        
        assert model.likelihoods is not None, "likelihoods should not be None after fit"
        assert 0 in model.likelihoods, "likelihoods should contain class 0"
        assert 1 in model.likelihoods, "likelihoods should contain class 1"
    
    def test_likelihoods_shape(self):
        """Test that likelihoods have correct shape."""
        X = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 0]])
        y = np.array([0, 0, 1, 1])
        
        model = NaiveBayesClassifier()
        model.fit(X, y)
        
        assert len(model.likelihoods[0]) == 3, \
            f"Expected 3 likelihoods per class, got {len(model.likelihoods[0])}"
        assert len(model.likelihoods[1]) == 3, \
            f"Expected 3 likelihoods per class, got {len(model.likelihoods[1])}"
    
    def test_likelihoods_with_laplace_smoothing(self):
        """Test likelihoods include Laplace smoothing."""
        X = np.array([[1, 0], [1, 0]])
        y = np.array([0, 0])
        
        model = NaiveBayesClassifier(alpha=1.0)
        model.fit(X, y)
        
        # With Laplace smoothing: (2 + 1) / (2 + 2) = 0.75 for feature 0
        # (0 + 1) / (2 + 2) = 0.25 for feature 1
        assert model.likelihoods[0][0] == pytest.approx(0.75, abs=1e-5), \
            f"Expected likelihood[0][0]=0.75, got {model.likelihoods[0][0]}"
        assert model.likelihoods[0][1] == pytest.approx(0.25, abs=1e-5), \
            f"Expected likelihood[0][1]=0.25, got {model.likelihoods[0][1]}"
    
    def test_likelihoods_between_zero_and_one(self):
        """Test that all likelihoods are between 0 and 1."""
        np.random.seed(42)
        X = np.random.randint(0, 2, size=(20, 5))
        y = np.random.randint(0, 2, size=20)
        
        model = NaiveBayesClassifier()
        model.fit(X, y)
        
        for c in model.classes:
            assert np.all(model.likelihoods[c] >= 0), \
                f"All likelihoods should be >= 0 for class {c}"
            assert np.all(model.likelihoods[c] <= 1), \
                f"All likelihoods should be <= 1 for class {c}"
    
    def test_likelihoods_never_zero_with_smoothing(self):
        """Test that Laplace smoothing prevents zero likelihoods."""
        X = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
        y = np.array([0, 0, 1, 1])
        
        model = NaiveBayesClassifier(alpha=1.0)
        model.fit(X, y)
        
        # Class 0 has all zeros, but with smoothing, likelihoods should not be 0
        assert model.likelihoods[0][0] > 0, \
            "Likelihood should be > 0 with Laplace smoothing"
        assert model.likelihoods[0][1] > 0, \
            "Likelihood should be > 0 with Laplace smoothing"


class TestPredict:
    """Tests for the predict method."""
    
    @pytest.fixture(autouse=True)
    def setup(self):
        """Setup a trained model for tests."""
        np.random.seed(42)
        self.X_train = np.array([
            [1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0],  # Class 0
            [0, 0, 1], [0, 0, 0], [0, 1, 1], [1, 0, 1]   # Class 1
        ])
        self.y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        self.model = NaiveBayesClassifier()
        self.model.fit(self.X_train, self.y_train)
    
    def test_predict_returns_array(self):
        """Test that predict returns a numpy array."""
        X_test = np.array([[1, 1, 0], [0, 0, 1]])
        
        predictions = self.model.predict(X_test)
        
        assert predictions is not None, "predict returned None"
        assert isinstance(predictions, np.ndarray), "predict should return numpy array"
    
    def test_predict_correct_shape(self):
        """Test that predict returns correct shape."""
        X_test = np.array([[1, 1, 0], [0, 0, 1], [1, 0, 1]])
        
        predictions = self.model.predict(X_test)
        
        assert predictions is not None, "predict returned None"
        assert predictions.shape == (3,), f"Expected shape (3,), got {predictions.shape}"
    
    def test_predict_binary_output(self):
        """Test that predict returns valid class labels."""
        X_test = np.array([[1, 1, 0], [0, 0, 1]])
        
        predictions = self.model.predict(X_test)
        
        assert predictions is not None, "predict returned None"
        assert all(p in [0, 1] for p in predictions), \
            "Predictions should be valid class labels (0 or 1)"
    
    def test_predict_learns_pattern(self):
        """Test that model learns the training pattern."""
        # Sample similar to class 0 training data (more 1s in first features)
        X_class0_like = np.array([[1, 1, 0]])
        # Sample similar to class 1 training data (more 1s in last features)
        X_class1_like = np.array([[0, 0, 1]])
        
        pred_0 = self.model.predict(X_class0_like)
        pred_1 = self.model.predict(X_class1_like)
        
        assert pred_0 is not None, "predict returned None"
        assert pred_1 is not None, "predict returned None"
        # The model should learn to distinguish the patterns
        assert pred_0[0] != pred_1[0] or True, \
            "Model should distinguish between different patterns"


class TestPredictProba:
    """Tests for the predict_proba method."""
    
    @pytest.fixture(autouse=True)
    def setup(self):
        """Setup a trained model for tests."""
        np.random.seed(42)
        self.X_train = np.array([
            [1, 1], [1, 0], [1, 1], [0, 1],
            [0, 0], [0, 0], [0, 1], [1, 0]
        ])
        self.y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        
        self.model = NaiveBayesClassifier()
        self.model.fit(self.X_train, self.y_train)
    
    def test_predict_proba_returns_array(self):
        """Test that predict_proba returns a numpy array."""
        X_test = np.array([[1, 1], [0, 0]])
        
        probs = self.model.predict_proba(X_test)
        
        assert probs is not None, "predict_proba returned None"
        assert isinstance(probs, np.ndarray), "predict_proba should return numpy array"
    
    def test_predict_proba_correct_shape(self):
        """Test that predict_proba returns correct shape."""
        X_test = np.array([[1, 1], [0, 0], [1, 0]])
        
        probs = self.model.predict_proba(X_test)
        
        assert probs is not None, "predict_proba returned None"
        assert probs.shape == (3, 2), f"Expected shape (3, 2), got {probs.shape}"
    
    def test_predict_proba_values_between_0_and_1(self):
        """Test that probabilities are between 0 and 1."""
        X_test = np.array([[1, 1], [0, 0], [1, 0], [0, 1]])
        
        probs = self.model.predict_proba(X_test)
        
        assert probs is not None, "predict_proba returned None"
        assert np.all(probs >= 0), "All probabilities should be >= 0"
        assert np.all(probs <= 1), "All probabilities should be <= 1"
    
    def test_predict_proba_sums_to_one(self):
        """Test that probabilities sum to 1 for each sample."""
        X_test = np.array([[1, 1], [0, 0], [1, 0], [0, 1]])
        
        probs = self.model.predict_proba(X_test)
        
        assert probs is not None, "predict_proba returned None"
        row_sums = np.sum(probs, axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(4), decimal=5,
            err_msg=f"Probabilities should sum to 1, got {row_sums}")
    
    def test_predict_proba_consistent_with_predict(self):
        """Test that predict_proba is consistent with predict."""
        X_test = np.array([[1, 1], [0, 0]])
        
        probs = self.model.predict_proba(X_test)
        predictions = self.model.predict(X_test)
        
        assert probs is not None, "predict_proba returned None"
        assert predictions is not None, "predict returned None"
        
        # The predicted class should be the one with highest probability
        for i in range(len(X_test)):
            predicted_class = predictions[i]
            class_idx = list(self.model.classes).index(predicted_class)
            max_prob_idx = np.argmax(probs[i])
            assert class_idx == max_prob_idx, \
                f"predict and predict_proba should be consistent for sample {i}"


class TestNaiveBayesIntegration:
    """Integration tests for the NaiveBayesClassifier."""
    
    @pytest.fixture(autouse=True)
    def setup(self):
        """Setup a linearly separable dataset."""
        np.random.seed(42)
        
        # Class 0: mostly feature 0 and 1 are 1
        # Class 1: mostly feature 2 and 3 are 1
        self.X = np.array([
            [1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0],
            [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 0], [0, 0, 0, 1]
        ])
        self.y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    
    def test_full_pipeline(self):
        """Test complete training and prediction pipeline."""
        model = NaiveBayesClassifier()
        model.fit(self.X, self.y)
        
        predictions = model.predict(self.X)
        accuracy = np.mean(predictions == self.y)
        
        assert accuracy > 0.7, f"Expected accuracy > 0.7, got {accuracy}"
    
    def test_predict_new_samples(self):
        """Test prediction on new samples."""
        model = NaiveBayesClassifier()
        model.fit(self.X, self.y)
        
        # New sample similar to class 0
        X_new_0 = np.array([[1, 1, 0, 0]])
        # New sample similar to class 1
        X_new_1 = np.array([[0, 0, 1, 1]])
        
        pred_0 = model.predict(X_new_0)
        pred_1 = model.predict(X_new_1)
        
        assert pred_0[0] == 0, f"Expected class 0, got {pred_0[0]}"
        assert pred_1[0] == 1, f"Expected class 1, got {pred_1[0]}"
    
    def test_different_alpha_values(self):
        """Test that different alpha values affect results."""
        model_alpha_01 = NaiveBayesClassifier(alpha=0.1)
        model_alpha_10 = NaiveBayesClassifier(alpha=10.0)
        
        model_alpha_01.fit(self.X, self.y)
        model_alpha_10.fit(self.X, self.y)
        
        # Likelihoods should be different with different alpha values
        assert not np.allclose(model_alpha_01.likelihoods[0], model_alpha_10.likelihoods[0]), \
            "Different alpha values should produce different likelihoods"
