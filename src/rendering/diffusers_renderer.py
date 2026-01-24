import torch
from src.rendering.base import BaseRenderer
from typing import Any, List, Optional
import io
import logging
from PIL import Image, ImageDraw
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try importing diffusers
try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False
    StableDiffusionPipeline = None
    TextToVideoSDPipeline = None

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for high-quality generation,
    with fallback to schematic visualization.
    """
    def __init__(self, device='cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

        if DIFFUSERS_AVAILABLE:
            try:
                # Load SD 1.5
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    torch_dtype=torch.float32
                )
                self.image_pipeline.to(self.device)
            except Exception as e:
                logger.warning(f"Could not load Image Pipeline: {e}")

            try:
                # Load Text-to-Video Pipeline
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained(
                    "damo-vilab/text-to-video-ms-1.7b",
                    torch_dtype=torch.float32
                )
                self.video_pipeline.to(self.device)
            except Exception as e:
                 logger.warning(f"Could not load Video Pipeline: {e}")
        else:
            logger.warning("Diffusers library not available.")

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        """
        Generate an image based on the world state and a text prompt.
        """
        # Enhance prompt with state description
        state_desc = self._describe_state(world_state)
        full_prompt = f"{prompt}. Scene details: {state_desc}"

        if self.image_pipeline:
            try:
                image = self.image_pipeline(full_prompt).images[0]
                return image
            except Exception as e:
                logger.warning(f"Image generation failed: {e}. Falling back.")

        return self._render_schematic(world_state)

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> Any:
        """
        Generate a video based on a trajectory.
        """
        if kwargs.get('export_layout_video', False) or self.video_pipeline is None:
            return self._render_schematic_video(trajectory)

        # Enhance prompt with trajectory description
        start_desc = self._describe_state(trajectory[0])
        end_desc = self._describe_state(trajectory[-1])
        full_prompt = f"{prompt}. Starting at: {start_desc}. Ending at: {end_desc}"

        try:
            # Generate frames using Text-to-Video
            output = self.video_pipeline(full_prompt, num_frames=len(trajectory))
            video_frames = output.frames

            # Handle potential batch dimension in output
            if isinstance(video_frames, list) and len(video_frames) > 0 and isinstance(video_frames[0], list):
                 return video_frames[0]
            return video_frames

        except Exception as e:
            logger.warning(f"Video generation failed: {e}. Falling back.")
            return self._render_schematic_video(trajectory)

    def _render_schematic(self, state: Any) -> Image.Image:
        """
        Draw a simple 2D projection of the graph state.
        """
        img = Image.new('RGB', (512, 512), color='white')
        draw = ImageDraw.Draw(img)

        if hasattr(state, 'x') and state.x is not None:
            pos = state.x[:, :3].detach().cpu().numpy()

            # Map world coords (-5, 5) to (0, 512)
            scale = 50
            center = 256

            for p in pos:
                x = int(p[0] * scale + center)
                y = int(p[1] * scale + center)
                r = 10
                draw.ellipse((x-r, y-r, x+r, y+r), fill='blue', outline='black')

        return img

    def _render_schematic_video(self, trajectory: List[Any]) -> List[Image.Image]:
        frames = []
        for state in trajectory:
            frames.append(self._render_schematic(state))
        return frames

    def _describe_state(self, state: Any) -> str:
        """
        Generate a text description of the state.
        """
        if not hasattr(state, 'x') or state.x is None:
            return "Unknown state"

        # Simple heuristic: describe number of objects and average position
        num_objects = state.x.shape[0]
        avg_pos = state.x[:, :3].mean(dim=0).detach().cpu().numpy()
        return f"{num_objects} objects clustered around ({avg_pos[0]:.1f}, {avg_pos[1]:.1f}, {avg_pos[2]:.1f})"
