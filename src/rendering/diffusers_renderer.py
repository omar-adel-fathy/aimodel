from typing import Any, List, Optional
import torch
from .base import BaseRenderer

try:
    from diffusers import StableDiffusionPipeline, DiffusionPipeline
except ImportError:
    StableDiffusionPipeline = None
    DiffusionPipeline = None

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for Text-to-Image and Text-to-Video.
    """
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if self.image_pipeline is None:
            if StableDiffusionPipeline is None:
                raise ImportError("diffusers library is not installed.")
            print("Loading Stable Diffusion Pipeline...")
            # Using a standard model. In production, this would be cached.
            # We use float16 for speed if on CUDA.
            dtype = torch.float16 if self.device == 'cuda' else torch.float32
            self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=dtype
            ).to(self.device)

    def _load_video_pipeline(self):
        if self.video_pipeline is None:
            if DiffusionPipeline is None:
                raise ImportError("diffusers library is not installed.")
            print("Loading Text-to-Video Pipeline...")
            dtype = torch.float16 if self.device == 'cuda' else torch.float32
            # Using a public text-to-video model compatible with Diffusers
            # Example: damo-vilab/text-to-video-ms-1.7b
            self.video_pipeline = DiffusionPipeline.from_pretrained(
                "damo-vilab/text-to-video-ms-1.7b",
                torch_dtype=dtype,
                variant="fp16" if self.device == 'cuda' else None
            ).to(self.device)

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        """
        Render a single image.

        Args:
            world_state: The current state of the world (e.g. Data object).
                         Ideally, we would project this state into a conditioning signal (ControlNet).
                         For now, we largely rely on the prompt, but we could augment the prompt
                         with state description.
            prompt: Text prompt.
        """
        # Feature: Augment prompt with object count or basic info from world_state if available
        augmented_prompt = prompt
        if hasattr(world_state, 'x'):
            num_objects = world_state.x.shape[0]
            augmented_prompt = f"{prompt}, containing {num_objects} objects"

        # Check if we are in a mock/test environment to avoid heavy download/inference
        if kwargs.get('mock', False):
            print(f"[Mock] Rendering image with prompt: {augmented_prompt}")
            return "mock_image_output"

        self._load_image_pipeline()
        image = self.image_pipeline(augmented_prompt).images[0]
        return image

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> Any:
        """
        Render a video from a trajectory.

        Args:
            trajectory: List of world states.
            prompt: Text prompt.
        """
        # Check for mock
        if kwargs.get('mock', False):
            print(f"[Mock] Rendering video with prompt: {prompt} over {len(trajectory)} frames")
            return "mock_video_output"

        self._load_video_pipeline()
        video_frames = self.video_pipeline(prompt, num_frames=len(trajectory)).frames
        return video_frames
