# Lab 6: Naive Bayes Classification

## 📋 Overview

In this lab, you will implement a **Naive Bayes** classifier from scratch and compare it with scikit-learn implementations. Naive Bayes is a probabilistic supervised learning algorithm based on Bayes' theorem with the "naive" assumption of conditional independence between features.

## 📁 Project Structure

```
Lab 6/
├── README.md                 # This file
├── Bayes.ipynb               # Main notebook for the lab (Questions & Analysis)
├── requirements.txt          # Python dependencies
├── resources/
│   └── data/
│       └── superheroes.csv   # Dataset for the lab
├── src/
│   ├── __init__.py           # Package initialization
│   ├── naive_bayes.py        # Naive Bayes implementation (TO COMPLETE)
│   ├── metrics.py            # Evaluation metrics
│   └── functions.py          # Helper functions (train_test_split, plotting)
└── tests/
    ├── test_naive_bayes.py   # Unit tests for Naive Bayes implementation
```

## 🚀 Getting Started

### Prerequisites

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Lab

1. Complete the TODO sections in `src/naive_bayes.py`.
2. Run the tests to verify your implementations.
3. Open `Bayes.ipynb` and complete the analysis and questions provided.

## 📝 Tasks to Complete

### Required Tasks (in `src/naive_bayes.py`)

1. **`fit(X, y)`** - Train the Naive Bayes classifier by computing priors and likelihoods
2. **`predict(X)`** - Return class predictions for new samples
3. **`predict_proba(X)`** - Return probability estimates for all classes
4. **`_compute_class_prior(y)`** - Calculate prior probabilities P(y)
5. **`_compute_likelihoods(X, y)`** - Calculate feature likelihoods P(x|y) with Laplace smoothing

### Required Analysis (in `Bayes.ipynb`)

6. **Dataset Observations Question** - Identify unusual aspects of the dataset
7. **Results Analysis Question** - Analyze and compare model performances
8. **Model Improvement Question** - Discuss how to improve model performance
9. **Laplace Smoothing Question** - Explain Laplace smoothing with a practical example

### Extra Challenges (Optional)

10. **Extra II** - Compare with Logistic Regression from Lab 4

## 📊 Grading Criteria

- **Tests (70%)** - Automated tests in `tests/` directory
    - `fit` (priors computation) - 10%
    - `fit` (likelihoods computation) - 20%
    - `predict` - 20%
    - `predict_proba` - 20%
- **Code Quality (10%)** - Clean, readable, well-documented code
- **Notebook Answers (20%)** - Conclusions and analysis in `Bayes.ipynb`

- **Extra I: Comparison with Logistic Regression** - Compare performance (10%)

## 📚 Theoretical Background

### Bayes' Theorem

$$
P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}
$$

### Naive Bayes Classification

For classification, given features $x_1, x_2, \ldots, x_n$ and class $y$:

$$
P(y | x_1, x_2, \ldots, x_n) = \frac{P(x_1, x_2, \ldots, x_n | y) \cdot P(y)}{P(x_1, x_2, \ldots, x_n)}
$$

With the naive independence assumption:

$$
P(x_1, x_2, \ldots, x_n | y) = \prod_{i=1}^{n} P(x_i | y)
$$

### Laplace Smoothing

To handle zero probabilities, Laplace smoothing adds a small constant $\alpha$ (typically 1):

$$
P(x_i | y) = \frac{\text{count}(x_i, y) + \alpha}{\text{count}(y) + \alpha \cdot |V|}
$$

where $|V|$ is the number of possible values for feature $x_i$.
