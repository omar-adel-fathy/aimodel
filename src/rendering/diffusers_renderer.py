import torch
from typing import Any, List, Optional, Union
from PIL import Image, ImageDraw
import numpy as np

from src.rendering.base import BaseRenderer

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for image and video generation.
    Supports Stable Diffusion and Text-to-Video models.
    """
    def __init__(self, device='cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if self.image_pipeline is None:
            try:
                from diffusers import StableDiffusionPipeline
                # Using standard SD 1.5
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    torch_dtype=torch.float32
                )
                self.image_pipeline.to(self.device)
            except Exception as e:
                print(f"Failed to load image pipeline: {e}")
                self.image_pipeline = "FAILED"

    def _load_video_pipeline(self):
        if self.video_pipeline is None:
            try:
                from diffusers import TextToVideoSDPipeline
                # Using standard text-to-video
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained(
                    "damo-vilab/text-to-video-ms-1.7b",
                    torch_dtype=torch.float32
                )
                self.video_pipeline.to(self.device)
            except Exception as e:
                print(f"Failed to load video pipeline: {e}")
                self.video_pipeline = "FAILED"

    def _create_layout_image(self, world_state, width=512, height=512):
        """
        Creates a schematic representation of the world state.
        Useful for conditioning or fallback.
        """
        img = Image.new('RGB', (width, height), color=(0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Check if world_state has 'x' (Data object)
        if hasattr(world_state, 'x'):
            # Detach and move to cpu for numpy/PIL operations
            x = world_state.x.detach().cpu()
            # Assuming x[:, 0:2] is pos x,y.
            # Normalize or assume range. Let's assume range -5 to 5 maps to 0-512.
            # Center (0,0) is at (256, 256)
            scale = width / 10.0
            offset_x = width / 2.0
            offset_y = height / 2.0

            for i in range(x.size(0)):
                pos = x[i, :2].tolist()
                # Radius at index 6
                radius = float(x[i, 6]) if x.size(1) > 6 else 0.5
                # Color at index 12:15
                color = x[i, 12:15].tolist() if x.size(1) > 14 else [1.0, 1.0, 1.0]

                # Convert to pixel coords
                px = int(pos[0] * scale + offset_x)
                py = int(pos[1] * scale + offset_y)
                pr = int(radius * scale)

                # Draw circle
                rgb = tuple([int(c*255) for c in color])
                draw.ellipse([px-pr, py-pr, px+pr, py+pr], fill=rgb)

        return img

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        """
        Render an image based on the world state and prompt.
        """
        self._load_image_pipeline()

        # Generate conditioning layout
        layout = self._create_layout_image(world_state)

        if self.image_pipeline == "FAILED" or self.image_pipeline is None:
            print("Image pipeline unavailable, returning schematic.")
            return layout

        try:
            # Basic text-to-image.
            # Ideally we would use ControlNet with `layout` here.
            # For now, we return the generated image.
            image = self.image_pipeline(prompt).images[0]
            return image
        except Exception as e:
            print(f"Render failed: {e}")
            return layout

    def render_video(self, trajectory: List[Any], prompt: str, export_layout_video=False, **kwargs) -> List[Image.Image]:
        """
        Render a video from a trajectory.
        """
        if export_layout_video:
            frames = [self._create_layout_image(state) for state in trajectory]
            return frames

        self._load_video_pipeline()

        if self.video_pipeline == "FAILED" or self.video_pipeline is None:
             print("Video pipeline unavailable, returning schematic.")
             return [self._create_layout_image(state) for state in trajectory]

        try:
            # Video pipeline takes prompt and num_frames
            # Note: diffusers TextToVideoSDPipeline might output frames or a tensor
            output = self.video_pipeline(prompt, num_frames=len(trajectory))
            frames = output.frames[0]

            # Ensure we return PIL images
            if not isinstance(frames[0], Image.Image):
                 # Convert if necessary (e.g. from numpy)
                 pass # wrapper usually returns PIL or we handle it

            return frames
        except Exception as e:
            print(f"Video render failed: {e}")
            return [self._create_layout_image(state) for state in trajectory]
