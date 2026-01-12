from abc import ABC, abstractmethod
from typing import Any, Dict
import networkx as nx

class BaseSceneGraph(ABC):
    """
    Abstract base class for Scene Graph management.
    Responsible for maintaining the structural representation of the world.
    """

    def __init__(self):
        self.graph = nx.DiGraph()

    @abstractmethod
    def add_object(self, obj_id: str, attributes: Dict[str, Any]):
        """
        Add an object to the scene graph.
        """
        pass

    @abstractmethod
    def add_relation(self, source_id: str, target_id: str, relation_type: str, attributes: Dict[str, Any] = None):
        """
        Add a relationship between two objects.
        """
        pass

    @abstractmethod
    def to_torch_geometric(self) -> Any:
        """
        Convert the NetworkX graph to a PyTorch Geometric data object
        for processing by the GNN.
        """
        pass
