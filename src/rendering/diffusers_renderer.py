from typing import Any, List, Optional
import torch
from diffusers import StableDiffusionPipeline, DiffusionPipeline
from src.rendering.base import BaseRenderer

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for Text-to-Image and Text-to-Video generation.
    """
    def __init__(self, model_id: str = "runwayml/stable-diffusion-v1-5",
                 video_model_id: str = "damo-vilab/text-to-video-ms-1.7b",
                 device: Optional[str] = None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_id = model_id
        self.video_model_id = video_model_id

        # Lazy loading to save resources if only one is used
        self._image_pipeline = None
        self._video_pipeline = None

    @property
    def image_pipeline(self):
        if self._image_pipeline is None:
            print(f"Loading Image Pipeline: {self.model_id}...")
            self._image_pipeline = StableDiffusionPipeline.from_pretrained(
                self.model_id
            ).to(self.device)
        return self._image_pipeline

    @property
    def video_pipeline(self):
        if self._video_pipeline is None:
            print(f"Loading Video Pipeline: {self.video_model_id}...")
            try:
                # Assuming a standard pipeline availability or using DiffusionPipeline to auto-detect
                self._video_pipeline = DiffusionPipeline.from_pretrained(
                    self.video_model_id
                ).to(self.device)
            except Exception as e:
                print(f"Failed to load video pipeline: {e}")
                # Fallback or error handling
                raise e
        return self._video_pipeline

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        """
        Render an image from the world state.

        Args:
            world_state: torch_geometric.data.Data object (graph)
            prompt: Text prompt
        """
        # Enhance prompt with state info
        # simplistic: count objects.
        # In a real system, we'd project 3D positions to 2D layout and use ControlNet.
        num_objects = world_state.x.shape[0] if hasattr(world_state, 'x') else 0
        enhanced_prompt = f"{prompt}, scene containing {num_objects} objects"

        # Generate
        output = self.image_pipeline(enhanced_prompt, **kwargs)
        return output.images[0]

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> Any:
        """
        Render a video from a trajectory.

        Args:
            trajectory: List of world states
            prompt: Text prompt
        """
        # In a real implementation using Open-Sora or similar,
        # we would use the trajectory to condition the generation (e.g. via sparse control).

        # For now, we just pass the prompt to the T2V model
        output = self.video_pipeline(prompt, **kwargs)

        # Video pipeline outputs vary (frames, tensor, video file path)
        # Assuming typical diffusers output
        return output.frames
