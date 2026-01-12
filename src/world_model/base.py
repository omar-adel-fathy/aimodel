from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import torch

class BaseWorldModel(ABC):
    """
    Abstract base class for the World Model.
    Responsible for simulating physics and structure dynamics.
    """

    @abstractmethod
    def step(self, state: Any, action: Optional[Any] = None) -> Any:
        """
        Advance the world state by one step.

        Args:
            state: The current state of the world (e.g., graph, embeddings).
            action: Optional action/control input.

        Returns:
            The next state of the world.
        """
        pass

    @abstractmethod
    def encode(self, observation: Any) -> Any:
        """
        Encode raw observations into the internal world state.
        """
        pass

    @abstractmethod
    def decode(self, state: Any) -> Any:
        """
        Decode the state into an observable representation (e.g. for loss calculation).
        Note: High-fidelity rendering is handled by the Renderer.
        """
        pass
