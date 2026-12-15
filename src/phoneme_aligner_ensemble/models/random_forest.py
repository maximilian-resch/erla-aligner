"""
Random Forest model.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from .base import BaseModel


class RandomForestModel(BaseModel):
    """
    Random Forest regressor used for prediction of phoneme starting points
    """

    def __init__(self, **kwargs):
        """Initialize model."""
        self.model = RandomForestRegressor(**kwargs)

    def fit(self, X, y):
        """
        Train the Random Forest.

        Args:
            X: Training dataset_builder.
            y: Training labels.
        """
        self.model.fit(X,y)

    def predict(self, X):
        """
        Predict labels.

        Args:
            X: Feature matrix.

        Returns:
            Predicted labels.
        """
        return self.model.predict(X)

    def predict_with_uncertainty(self, X):
        """
        use variation in individual tree predictions as uncertainty
        """
        tree_predictions = np.stack([tree.predict(X) for tree in self.model.estimators_])
        mean_prediction = tree_predictions.mean(axis=0)
        uncertainty = tree_predictions.std(axis=0)
        return mean_prediction, uncertainty