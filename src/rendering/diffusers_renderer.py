import torch
from typing import Any, List, Optional, Union
from PIL import Image, ImageDraw
import numpy as np

from .base import BaseRenderer

try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline, DPMSolverMultistepScheduler
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for Image and Video generation.
    """
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.image_pipe = None
        self.video_pipe = None
        self.use_fallback = False

        if not DIFFUSERS_AVAILABLE:
            print("Diffusers library not found. Using fallback schematic rendering.")
            self.use_fallback = True

    def _ensure_image_pipe(self):
        """Lazy load the image pipeline."""
        if self.image_pipe is not None or self.use_fallback:
            return

        try:
            print("Loading Stable Diffusion Pipeline...")
            self.image_pipe = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            self.image_pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.image_pipe.scheduler.config)
            self.image_pipe.to(self.device)
        except (OSError, EnvironmentError) as e:
            print(f"Failed to load Image Pipeline: {e}. Using fallback.")
            self.use_fallback = True

    def _ensure_video_pipe(self):
        """Lazy load the video pipeline."""
        if self.video_pipe is not None or self.use_fallback:
            return

        try:
            print("Loading Video Pipeline...")
            self.video_pipe = TextToVideoSDPipeline.from_pretrained(
                "damo-vilab/text-to-video-ms-1.7b",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            self.video_pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.video_pipe.scheduler.config)
            self.video_pipe.to(self.device)
        except (OSError, EnvironmentError) as e:
            print(f"Failed to load Video Pipeline: {e}. Video generation will use fallback.")
            # For video, if it fails, we can just set pipe to None but not necessarily global fallback if image works.
            # But here we set use_fallback for simplicity or handle gracefully.
            # Let's verify if image pipe works.
            pass

    def _render_schematic(self, world_state: Any, width: int = 512, height: int = 512) -> Image.Image:
        """
        Render a simple schematic view of the world state (2D projection).
        """
        img = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(img)

        # world_state is expected to be a PyG Data object
        if hasattr(world_state, 'x'):
            x = world_state.x  # [num_nodes, 15]
            # Layout: Pos [0:3], Vel [3:6], Rad [6], Mass [7], Orn [8:12], Col [12:15]

            # Simple projection to 2D: X -> x, Z -> y (top-down) or X, Y (front)
            scale = width / 20.0
            center_x = width / 2
            center_y = height / 2

            for i in range(x.size(0)):
                pos = x[i, 0:3].tolist()
                rad = float(x[i, 6])
                col = x[i, 12:15].tolist() # RGB [0, 1]

                # Convert color to 0-255
                fill_col = tuple(int(c * 255) for c in col)

                # Project
                screen_x = center_x + pos[0] * scale
                screen_y = center_y - pos[1] * scale # Y up in 3D, down in image

                r = rad * scale
                draw.ellipse(
                    [screen_x - r, screen_y - r, screen_x + r, screen_y + r],
                    fill=fill_col, outline='black'
                )
        return img

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Image.Image:
        """
        Generate an image based on the world state and a text prompt.
        """
        self._ensure_image_pipe()

        if self.use_fallback or self.image_pipe is None:
            return self._render_schematic(world_state)

        # In the future: pass schematic as control image if using ControlNet
        return self.image_pipe(prompt, num_inference_steps=25).images[0]

    def render_video(self, trajectory: List[Any], prompt: str, export_layout_video: bool = False, **kwargs) -> List[Image.Image]:
        """
        Generate a video based on a trajectory of world states.
        trajectory: List of Data objects.
        export_layout_video: If True, force schematic rendering.
        """
        if export_layout_video:
            return [self._render_schematic(state) for state in trajectory]

        self._ensure_video_pipe()

        if self.use_fallback or self.video_pipe is None:
             return [self._render_schematic(state) for state in trajectory]

        # Use Text-to-Video
        # Returns TextToVideoSDPipelineOutput
        result = self.video_pipe(prompt, num_inference_steps=25, num_frames=len(trajectory))
        frames = result.frames

        # Normalization: frames is usually List[List[Image]] for batched output
        # or np.ndarray if output_type="np"

        if isinstance(frames, list) and len(frames) > 0 and isinstance(frames[0], list):
             # Take the first batch
             return frames[0]
        elif isinstance(frames, list):
             return frames

        return frames
