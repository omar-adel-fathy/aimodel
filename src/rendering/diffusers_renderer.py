from typing import Any, List, Optional
import torch
from diffusers import StableDiffusionPipeline, DiffusionPipeline
from .base import BaseRenderer

class DiffusersRenderer(BaseRenderer):
    """
    Concrete implementation of the Renderer using Hugging Face Diffusers.
    """

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.image_pipe = None
        self.video_pipe = None

    def _load_image_pipeline(self):
        if self.image_pipe is None:
            print("Loading Stable Diffusion Pipeline...")
            try:
                self.image_pipe = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                )
                self.image_pipe.to(self.device)
            except Exception as e:
                print(f"Failed to load Image Pipeline: {e}")

    def _load_video_pipeline(self):
        if self.video_pipe is None:
            print("Loading Video Pipeline...")
            try:
                # Using a standard open-source text-to-video model supported by diffusers
                self.video_pipe = DiffusionPipeline.from_pretrained(
                    "damo-vilab/text-to-video-ms-1.7b",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    variant="fp16" if self.device == "cuda" else None
                )
                self.video_pipe.to(self.device)
            except Exception as e:
                print(f"Failed to load Video Pipeline: {e}")

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        """
        Generate an image based on the world state and a text prompt.

        Args:
            world_state: The current state of the world (used to augment prompt or condition).
            prompt: Text prompt.

        Returns:
            PIL Image or None if failed.
        """
        self._load_image_pipeline()
        if self.image_pipe is None:
            print("Image pipeline not available. Returning None.")
            return None

        # Enhance prompt with state info (simple version)
        # In a real "turbo-charged" version, we would use ControlNet with the graph projection.
        enhanced_prompt = f"{prompt}, centered, high quality"

        image = self.image_pipe(prompt=enhanced_prompt, **kwargs).images[0]
        return image

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> Any:
        """
        Generate a video based on a trajectory.

        Args:
            trajectory: List of world states.
            prompt: Text prompt.

        Returns:
            List of frames or path to video, or None.
        """
        self._load_video_pipeline()
        if self.video_pipe is None:
            print("Video pipeline not available. Returning None.")
            return None

        # Enhance prompt
        enhanced_prompt = f"{prompt}, cinematic motion, high quality"

        # We assume the video pipeline takes 'prompt' and generates frames.
        # Controlling it with trajectory is complex (needs ControlNet-Video or similar).
        # We pass the prompt for now.
        video_frames = self.video_pipe(prompt=enhanced_prompt, **kwargs).frames
        return video_frames
