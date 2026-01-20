import torch
from typing import Any, List, Optional, Union
from PIL import Image, ImageDraw
import numpy as np
import os

from src.rendering.base import BaseRenderer

# Attempt to import diffusers
try:
    from diffusers import StableDiffusionPipeline, DiffusionPipeline, DPMSolverMultistepScheduler
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

class DiffusersRenderer(BaseRenderer):
    """
    Renderer that uses Diffusers models for high-quality generation
    and PIL for schematic layout visualization.
    """
    def __init__(self, device: Optional[str] = None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.sd_pipeline = None
        self.video_pipeline = None

        if DIFFUSERS_AVAILABLE:
            try:
                # Load Stable Diffusion
                model_id = "runwayml/stable-diffusion-v1-5"
                self.sd_pipeline = StableDiffusionPipeline.from_pretrained(model_id)
                self.sd_pipeline.scheduler = DPMSolverMultistepScheduler.from_config(self.sd_pipeline.scheduler.config)
                self.sd_pipeline = self.sd_pipeline.to(self.device)

                # Load Video Pipeline (Placeholder for Open-Sora / CogVideoX integration)
                # In a real setup, we would load the specific video model here.
                # For this implementation, we prepare the slot.
                # self.video_pipeline = DiffusionPipeline.from_pretrained("damo-vilab/text-to-video-ms-1.7b", torch_dtype=torch.float16, variant="fp16")
                # self.video_pipeline.to(self.device)

            except (OSError, EnvironmentError, Exception) as e:
                print(f"Warning: Could not load Diffusers models: {e}. Falling back to schematic rendering.")
                self.sd_pipeline = None
                self.video_pipeline = None
        else:
            print("Warning: Diffusers library not found. Falling back to schematic rendering.")

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Image.Image:
        """
        Render a single image. Use SD if available, else schematic.
        """
        # If model is loaded, use it (simplified: not using ControlNet/conditioning on layout yet)
        if self.sd_pipeline:
            # In a full implementation, we would generate the layout first and use it as a ControlNet input.
            # Here we just generate from prompt for demonstration.
            return self.sd_pipeline(prompt).images[0]
        else:
            return self._render_schematic(world_state)

    def render_video(self, trajectory: List[Any], prompt: str, export_layout_video: bool = False, **kwargs) -> List[Image.Image]:
        """
        Render a sequence of frames.
        Args:
            trajectory: List of world states.
            prompt: Text description.
            export_layout_video: If True, force schematic rendering.
        """
        if export_layout_video or not self.video_pipeline:
            # Generate schematic frames
            frames = [self._render_schematic(state) for state in trajectory]
            return frames

        # If video pipeline were active:
        # video_frames = self.video_pipeline(prompt, num_frames=len(trajectory)).frames
        # return video_frames
        return []

    def _render_schematic(self, state: Any) -> Image.Image:
        """
        Draws a simple 2D representation of the world state.
        """
        W, H = 512, 512
        img = Image.new('RGB', (W, H), (0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Expecting state to be a Data object with 'x' (node features)
        # Features: [pos(3), vel(3), rad(1), mass(1), rot(4), col(3)]
        if hasattr(state, 'x') and state.x is not None:
            # Detach and move to cpu/numpy
            x_data = state.x.detach().cpu().numpy()

            for obj in x_data:
                if len(obj) < 15:
                    continue

                pos = obj[0:3]
                rad = obj[6]
                col = obj[12:15]

                # Projection:
                # Map X [-5, 5] -> [0, W]
                # Map Y [-5, 5] -> [0, H]
                # Assuming Z is depth

                scale = 50.0 # pixels per unit
                center_x, center_y = W // 2, H // 2

                u = int(center_x + pos[0] * scale)
                v = int(center_y - pos[1] * scale) # Invert Y for image coords
                r = int(max(2, rad * scale))

                # Clamp color to 0-255
                c = tuple(np.clip(col * 255, 0, 255).astype(int))

                # Draw circle
                draw.ellipse([u-r, v-r, u+r, v+r], fill=c)

        return img
