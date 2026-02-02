import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def train_test_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, 
                     stratify: np.ndarray = None, random_state: int = None):
    """
    Splits arrays or matrices into random train and test subsets.

    Args:
        X (np.ndarray): Input features matrix, where rows represent samples and columns represent features.
        y (np.ndarray): Target labels array, aligned with the samples in X.
        test_size (float or int): Determines the size of the test set. If float, it represents a proportion 
                                  of the dataset; if int, it specifies the number of samples.
        stratify (np.ndarray): If provided, the function will ensure the class proportions in train and test 
                               sets mirror those of the provided array.
        random_state (int): Seed for the random number generator to ensure reproducible splits.

    Returns:
        tuple: X_train, X_test, y_train, y_test arrays containing the split of features and labels.
    """
    if random_state is not None:
        np.random.seed(random_state)

    n_samples = X.shape[0]
    if isinstance(test_size, float):
        n_test = int(n_samples * test_size)
    else:
        n_test = test_size
    n_train = n_samples - n_test

    indices = np.arange(n_samples)
    if stratify is None:
        np.random.shuffle(indices)
    else:
        unique_classes, y_indices = np.unique(stratify, return_inverse=True)
        class_counts = np.bincount(y_indices)
        test_counts = np.round(class_counts * test_size).astype(int)

        train_indices, test_indices = [], []
        for class_index in range(len(unique_classes)):
            class_indices = indices[y_indices == class_index]
            np.random.shuffle(class_indices)
            boundary = test_counts[class_index]
            test_indices.extend(class_indices[:boundary])
            train_indices.extend(class_indices[boundary:])

        indices = train_indices + test_indices

    X_train = X[indices[:n_train]]
    X_test = X[indices[n_train:]]
    y_train = y[indices[:n_train]]
    y_test = y[indices[n_train:]]

    return X_train, X_test, y_train, y_test


def load_superheroes_dataset():
    """
    Creates and returns the superheroes and villains dataset.
    
    Returns:
        pd.DataFrame: DataFrame containing the superheroes dataset with features and labels.
    """
    characters = [
        ('Batman', 1, 1, 1, 1, 0, 1, 70),
        ('Superman', 1, 0, 1, 1, 1, 0, 95),
        ('Spiderman', 0, 1, 0, 1, 1, 0, 85),
        ('Flash', 0, 0, 0, 1, 1, 0, 90),
        ('Riddler', 0, 1, 0, 0, 0, 1, 65),
        ('Penguin', 0, 0, 0, 0, 0, 1, 50),
        ('Joker', 0, 1, 0, 0, 0, 1, 60),
        ('Homelander', 1, 0, 1, 0, 1, 0, 98),
        ('Green Lantern', 1, 0, 0, 1, 1, 0, 88),
        ('Daredevil', 0, 1, 0, 1, 1, 0, 75),
        ('Loki', 1, 1, 0, 0, 1, 1, 85),
        ('Doctor Doom', 1, 1, 1, 0, 1, 1, 80),
        ('Iron Man', 0, 0, 0, 1, 1, 1, 85),
        ('Thor', 1, 0, 0, 1, 1, 0, 95),
        ('Hulk', 0, 0, 0, 1, 1, 0, 100),
        ('Black Widow', 0, 0, 0, 1, 1, 1, 75),
        ('Hawkeye', 0, 0, 0, 1, 1, 1, 70),
        ('Captain America', 1, 0, 0, 1, 1, 0, 90),
        ('Thanos', 0, 0, 0, 0, 1, 0, 95),
        ('Ultron', 0, 0, 0, 0, 1, 0, 85)
    ]

    columns = ['Name', 'Cape', 'Mask', 'Underwear Outside', 'Good', 'Has Superpowers', 'Uses Gadgets', 'Strength']
    
    return pd.DataFrame(characters, columns=columns)


def plot_class_distribution(y: np.ndarray, class_names: list = None):
    """
    Plot the distribution of classes in the dataset.

    Args:
        y (np.ndarray): Array of class labels.
        class_names (list): Optional list of class names for display.
    """
    unique, counts = np.unique(y, return_counts=True)
    
    if class_names is None:
        class_names = [str(c) for c in unique]
    
    plt.figure(figsize=(8, 5))
    plt.bar(class_names, counts, color=['red', 'green'])
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.title('Class Distribution')
    plt.show()


def plot_feature_importance(likelihoods: dict, feature_names: list):
    """
    Plot feature likelihoods for each class.

    Args:
        likelihoods (dict): Dictionary mapping classes to arrays of feature likelihoods.
        feature_names (list): List of feature names.
    """
    classes = list(likelihoods.keys())
    n_features = len(feature_names)
    
    x = np.arange(n_features)
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, c in enumerate(classes):
        offset = width * (i - len(classes)/2 + 0.5)
        ax.bar(x + offset, likelihoods[c], width, label=f'Class {c}')
    
    ax.set_xlabel('Features')
    ax.set_ylabel('Likelihood P(feature=1|class)')
    ax.set_title('Feature Likelihoods by Class')
    ax.set_xticks(x)
    ax.set_xticklabels(feature_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(cm: list, class_names: list = None):
    """
    Plot a confusion matrix as a heatmap.

    Args:
        cm (list): Confusion matrix as [[TN, FP], [FN, TP]].
        class_names (list): Optional list of class names.
    """
    if class_names is None:
        class_names = ['Negative', 'Positive']
    
    cm_array = np.array(cm)
    
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm_array, cmap='Blues')
    
    ax.set_xticks(np.arange(2))
    ax.set_yticks(np.arange(2))
    ax.set_xticklabels(['Predicted ' + n for n in class_names])
    ax.set_yticklabels(['Actual ' + n for n in class_names])
    
    for i in range(2):
        for j in range(2):
            text = ax.text(j, i, cm_array[i, j], ha='center', va='center', 
                          color='white' if cm_array[i, j] > cm_array.max()/2 else 'black',
                          fontsize=14)
    
    ax.set_title('Confusion Matrix')
    plt.colorbar(im)
    plt.tight_layout()
    plt.show()
