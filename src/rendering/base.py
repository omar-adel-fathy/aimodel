from abc import ABC, abstractmethod
from typing import Any, List, Optional
import torch

class BaseRenderer(ABC):
    """
    Abstract base class for the Renderer.
    Responsible for generating images or video from the world state.
    """

    @abstractmethod
    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        """
        Generate an image based on the world state and a text prompt.
        Uses models like Stable Diffusion.
        """
        pass

    @abstractmethod
    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> Any:
        """
        Generate a video based on a trajectory of world states and a text prompt.
        Uses models like Open-Sora.
        """
        pass
