'''
Course : CMSC 599 Independent Study
Project: Implementation of Support Vector Machine Algorithm
Programmer: Dinakar Kolli, Brady Carbaugh
Professor: Dr. Jee
File Created: Nov 9, 2025
File Updated: Dec 9, 2025
'''

import pandas as pd                                                         # To load and work with CSV data
import numpy as np                                                          # For mathematical operations and arrays
from itertools import combinations                                          # To generate all feature combinations
from sklearn.preprocessing import StandardScaler                            # To scale features


class SupportVectorMachine:

    def __init__(self, kernel='linear', gamma=1.1, degree=3, coef0=1.0, n_iters=10):
    
        self.kernel = kernel                                                # Which kernel function to use
        self.gamma = gamma                                                  # Controls curve/shape of poly, rbf, sigmoid kernels
        self.degree = degree                                                # Used only in polynomial kernel
        self.coef0 = coef0                                                  # Constant added inside poly/sigmoid kernels
        self.n_iters = n_iters                                              # How many times the algorithm passes over the training data

        self.X_train = None
        self.y_train = None
        self.alpha = None                                                   # Track how many times each sample was misclassified

    def compute_kernel(self, X1, X2=None):

        if X2 is None:
            X2 = X1
                                                                            # Linear kernel - dot product
        if self.kernel == 'linear':
            return X1 @ X2.T

                                                                            # Polynomial kernel
        elif self.kernel == 'poly':
            return (self.gamma * (X1 @ X2.T) + self.coef0) ** self.degree

                                                                            # RBF kernel - uses distance between points
        elif self.kernel == 'rbf':
            X1_sq = np.sum(X1 ** 2, axis=1).reshape(-1, 1)
            X2_sq = np.sum(X2 ** 2, axis=1).reshape(1, -1)
            dist_sq = X1_sq + X2_sq - 2 * (X1 @ X2.T)                       # Efficient pairwise distance
            return np.exp(-self.gamma * dist_sq)

                                                                            # Sigmoid kernel
        elif self.kernel == 'sigmoid':
            return np.tanh(self.gamma * (X1 @ X2.T) + self.coef0)

        else:
            raise ValueError("Unknown kernel type! Use: linear, poly, rbf, sigmoid.")

    def fit(self, X, y):
        """
          1. Predict using current model
          2. If prediction is wrong - increase alpha for that sample
          3. Repeat for n_iters passes over the data
        """

        self.X_train = X
        self.y_train = y
        n_samples = X.shape[0]                                                             
        self.alpha = np.zeros(n_samples)                                    # Initially, no training point is used to correct mistakes
        K = self.compute_kernel(X)                                          # Compute similarities between all training samples

        for iteration in range(self.n_iters):

            pred = np.sign(K @ (self.alpha * y))                            # Compute prediction using sign( sum(alpha_i * y_i * K(x, x_i)) )
            pred[pred == 0] = -1                                            # Treat 0 as negative
            mistakes = (pred != y)                                          # Find which predictions are wrong
            self.alpha[mistakes] += 1                                       # Increase alpha for misclassified points


    def predict(self, X):

        K_test = self.compute_kernel(X, self.X_train)
        decision_scores = K_test @ (self.alpha * self.y_train)
        pred = np.sign(decision_scores)
        pred[pred == 0] = -1
        return pred


def compute_confusion_matrix(y_true, y_pred):
 
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == -1) & (y_pred == -1))
    FP = np.sum((y_true == -1) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == -1))
    return TP, FP, FN, TN


def compute_metrics(y_true, y_pred):


    TP, FP, FN, TN = compute_confusion_matrix(y_true, y_pred)

    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    cm = np.array([[TP, FP],
                   [FN, TN]])

    return accuracy, precision, recall, f1, cm

df = pd.read_csv("Weather Test Data.csv")
print("File loaded successfully!\n")

label_col = "RainToday"                                                         
df[label_col] = df[label_col].map({"Yes": 1, "No": -1})                         # Convert Yes/No labels to +1/-1
df = df.dropna()                                                                # Remove any row with missing data

leakage_cols = ['Rainfall', 'Rainfall9am', 'Rainfall3pm']                       # These columns directly give rainfall measurement - they leak future information

feature_cols = [
    col for col in df.columns
    if col not in leakage_cols
    and col != label_col
    and np.issubdtype(df[col].dtype, np.number)
]                                                                               # Select numeric columns except leakage and target column

print("Using numeric features (after removing leakage):")
print(feature_cols, "\n")

y = df[label_col].values                                                        # Target variable

def evaluate(combo_size, kernel_type):

    print(f"Testing ALL {combo_size}-feature combinations using {kernel_type.upper()} kernel")

    scaler = StandardScaler()

    combo_count = 0
    for combo in combinations(feature_cols, combo_size):
        combo_count += 1
        print(f"[{combo_count}] Using features: {combo}")
        X = df[list(combo)].values                                              # Extract the selected features
        X = scaler.fit_transform(X)                                             # Feature scaling for kernel-based models
        split_idx = int(0.7 * len(X))                                           # Train-test split (70% train, 30% test)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Train Kernel Perceptron
        model = SupportVectorMachine(
            kernel=kernel_type,
            gamma=0.5,
            degree=3,
            coef0=1,
            n_iters=5
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)                                            # Predict on test data


        accuracy, precision, recall, f1, cm = compute_metrics(y_test, preds)

        print(f"    Accuracy  : {accuracy*100:6.2f}%")
        print(f"    Precision : {precision:.3f}")
        print(f"    Recall    : {recall:.3f}")
        print(f"    F1 Score  : {f1:.3f}")
        print(f"    Confusion Matrix:\n{cm}\n")

    print(f"Total combinations tested: {combo_count}\n")


print("Starting feature combination experiments...\n")

evaluate(2, kernel_type="linear")
evaluate(3, kernel_type="poly")
evaluate(5, kernel_type="rbf")
evaluate(7, kernel_type="sigmoid")

print("\nAll experiments completed successfully!")
