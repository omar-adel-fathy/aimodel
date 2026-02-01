import torch
import numpy as np
from PIL import Image, ImageDraw
from typing import Any, List, Optional, Union
from .base import BaseRenderer

# Try importing diffusers
try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for high-quality image and video generation.
    Supports Stable Diffusion and Video models.
    """
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.image_pipe = None
        self.video_pipe = None
        self.default_image_model = "runwayml/stable-diffusion-v1-5"
        self.default_video_model = "damo-vilab/text-to-video-ms-1.7b"

    def _load_image_pipeline(self):
        if not DIFFUSERS_AVAILABLE:
            print("Diffusers not available.")
            return
        if self.image_pipe is None:
            try:
                print(f"Loading image pipeline: {self.default_image_model}...")
                self.image_pipe = StableDiffusionPipeline.from_pretrained(
                    self.default_image_model,
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
                ).to(self.device)
            except (OSError, EnvironmentError) as e:
                print(f"Failed to load image pipeline: {e}")
                self.image_pipe = None

    def _load_video_pipeline(self):
        if not DIFFUSERS_AVAILABLE:
            return
        if self.video_pipe is None:
            try:
                print(f"Loading video pipeline: {self.default_video_model}...")
                self.video_pipe = TextToVideoSDPipeline.from_pretrained(
                    self.default_video_model,
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
                ).to(self.device)
            except (OSError, EnvironmentError) as e:
                print(f"Failed to load video pipeline: {e}")
                self.video_pipe = None

    def _describe_state(self, world_state: Any) -> str:
        """
        Convert world state (graph) to a descriptive text string.
        """
        description = "Scene containing:"
        if hasattr(world_state, 'x'):
            x = world_state.x
            # Limit description to first few objects
            num_objs = min(x.size(0), 5)
            for i in range(num_objs):
                pos = x[i, 0:3]
                color = x[i, 12:15]
                c_str = f"rgb({int(color[0]*255)},{int(color[1]*255)},{int(color[2]*255)})"
                description += f" object at {pos.tolist()} with color {c_str},"

        return description

    def _render_schematic(self, world_state: Any) -> Image.Image:
        """
        Fallback: Render a simple 2D schematic of the scene using PIL.
        """
        img = Image.new('RGB', (512, 512), color='white')
        draw = ImageDraw.Draw(img)

        if hasattr(world_state, 'x'):
            x = world_state.x
            # Project 3D pos to 2D (x, y).
            # Assume positions are in range [-2, 2] -> [0, 512]
            for i in range(x.size(0)):
                pos = x[i, 0:3]
                # x[i, 6] is radius
                radius = x[i, 6].item() * 50

                px = (pos[0].item() + 2) / 4 * 512
                py = (pos[1].item() + 2) / 4 * 512

                # Ensure tuple of ints for color
                color_tensor = (x[i, 12:15] * 255).detach().cpu()
                color = tuple(color_tensor.int().tolist())

                draw.ellipse([px-radius, py-radius, px+radius, py+radius], fill=color, outline='black')

        return img

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        self._load_image_pipeline()

        description = self._describe_state(world_state)
        full_prompt = f"{prompt}, {description}"

        if self.image_pipe:
            return self.image_pipe(full_prompt).images[0]
        else:
            print("Using schematic fallback for image.")
            return self._render_schematic(world_state)

    def render_video(self, trajectory: List[Any], prompt: str, export_layout_video: bool = False, **kwargs) -> List[Image.Image]:
        """
        Render a video.
        trajectory: List of world states.
        export_layout_video: If True, force schematic rendering.
        """
        if export_layout_video:
            return [self._render_schematic(state) for state in trajectory]

        self._load_video_pipeline()

        if self.video_pipe:
            initial_state = trajectory[0] if trajectory else None
            description = self._describe_state(initial_state) if initial_state else ""
            full_prompt = f"{prompt}, {description}, cinematic motion, high quality"

            # num_frames defaults to 16 in many models, but we can try to request more if trajectory is longer
            # or clamp.
            frames_to_gen = min(len(trajectory), 16) if trajectory else 16

            output = self.video_pipe(full_prompt, num_frames=frames_to_gen)
            video_frames = output.frames

            # If batch dim exists
            if isinstance(video_frames, list) and len(video_frames) > 0 and isinstance(video_frames[0], list):
                 video_frames = video_frames[0]

            return video_frames
        else:
            print("Using schematic fallback for video.")
            return [self._render_schematic(state) for state in trajectory]
