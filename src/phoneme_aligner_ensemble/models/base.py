"""
Base interface for prediction models.
"""

from abc import ABC, abstractmethod

class BaseModel(ABC):
    """
    Abstract base class for prediction models.
    """

    @abstractmethod
    def fit(self, X, y):
        """Train the model."""
        pass

    @abstractmethod
    def predict(self, X):
        """Predict labels."""
        pass