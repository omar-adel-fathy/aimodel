import torch
from typing import Any, List, Optional
from PIL import Image
import numpy as np

from src.rendering.base import BaseRenderer

# Try imports
try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline, DiffusionPipeline
except ImportError:
    StableDiffusionPipeline = None
    TextToVideoSDPipeline = None
    DiffusionPipeline = None

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for Text-to-Image and Text-to-Video.
    """
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu',
                 image_model_id="runwayml/stable-diffusion-v1-5",
                 video_model_id="damo-vilab/text-to-video-ms-1.7b"):
        self.device = device
        self.image_model_id = image_model_id
        self.video_model_id = video_model_id
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if self.image_pipeline is None:
            if StableDiffusionPipeline is None:
                raise ImportError("diffusers not installed.")
            print(f"Loading Stable Diffusion Pipeline ({self.image_model_id})...")
            self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                self.image_model_id,
                torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
            )
            self.image_pipeline.to(self.device)

    def _load_video_pipeline(self):
        if self.video_pipeline is None:
            if TextToVideoSDPipeline is None:
                raise ImportError("diffusers not installed.")
            print(f"Loading Text-to-Video Pipeline ({self.video_model_id})...")
            # Using ModelScope/ZeroScope or similar standard T2V in diffusers
            # The prompt suggested "Open-Sora 2.0, CogVideoX".
            # If we want to support CogVideoX, we check if available.
            try:
                # Attempt to load CogVideoX if requested or default to standard
                # For this implementation, we stick to a known working T2V pipeline in diffusers 0.36
                # "damo-vilab/text-to-video-ms-1.7b" is standard.
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained(
                    self.video_model_id,
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
                )
            except Exception as e:
                print(f"Failed to load video pipeline: {e}")
                # Fallback or re-raise
                raise e
            self.video_pipeline.to(self.device)

    def _describe_state(self, world_state: Any) -> str:
        """
        Generate a text description of the world state to condition the model.
        Assumes world_state is a PyTorch Geometric Data object with feature layout:
        Pos [0:3], Color [12:15]
        """
        if not hasattr(world_state, 'x'):
            return ""

        description_parts = []
        # Limit to first few objects to avoid overflowing context window
        num_objects = min(world_state.x.shape[0], 5)

        for i in range(num_objects):
            pos = world_state.x[i, 0:3].tolist()
            color = world_state.x[i, 12:15].tolist()
            # Simple heuristic description
            # Convert rgb to simplified color name? Or just use "colored"
            # For now, just explicit coords.
            desc = f"object at position ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}) with color ({color[0]:.1f}, {color[1]:.1f}, {color[2]:.1f})"
            description_parts.append(desc)

        return " ".join(description_parts)

    def _describe_trajectory(self, trajectory: List[Any]) -> str:
        """
        Generate a description of the motion based on start and end states.
        """
        if not trajectory:
            return ""

        start_state = trajectory[0]
        end_state = trajectory[-1]

        # Simple delta description for first object
        if start_state.x.shape[0] > 0:
            start_pos = start_state.x[0, 0:3]
            end_pos = end_state.x[0, 0:3]
            delta = end_pos - start_pos

            direction = ""
            if abs(delta[0]) > abs(delta[1]):
                direction = "right" if delta[0] > 0 else "left"
            else:
                direction = "up" if delta[1] > 0 else "down"

            return f"moving {direction}"
        return "moving"

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        self._load_image_pipeline()

        state_desc = self._describe_state(world_state)
        full_prompt = f"{prompt}, {state_desc}"

        # Run pipeline
        image = self.image_pipeline(full_prompt, **kwargs).images[0]
        return image

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> Any:
        self._load_video_pipeline()

        motion_desc = self._describe_trajectory(trajectory)
        full_prompt = f"{prompt}, {motion_desc}, cinematic, high quality"

        # Run pipeline
        video_frames = self.video_pipeline(full_prompt, **kwargs).frames
        return video_frames
