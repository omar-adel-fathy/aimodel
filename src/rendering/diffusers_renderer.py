import torch
from src.rendering.base import BaseRenderer
from typing import Any, List, Optional
import numpy as np
from PIL import Image, ImageDraw

# Conditional import to avoid crashing if diffusers is not installed
try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

class DiffusersRenderer(BaseRenderer):
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if self.image_pipeline is None and DIFFUSERS_AVAILABLE:
            try:
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
                )
                self.image_pipeline.to(self.device)
            except (OSError, EnvironmentError) as e:
                print(f"Failed to load image pipeline: {e}")
                self.image_pipeline = None

    def _load_video_pipeline(self):
        if self.video_pipeline is None and DIFFUSERS_AVAILABLE:
            try:
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained(
                    "damo-vilab/text-to-video-ms-1.7b",
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
                )
                self.video_pipeline.to(self.device)
            except (OSError, EnvironmentError) as e:
                print(f"Failed to load video pipeline: {e}")
                self.video_pipeline = None

    def _describe_state(self, world_state: Any) -> str:
        # world_state is likely a Data object
        if not hasattr(world_state, 'x') or world_state.x.shape[0] == 0:
            return "an empty void"

        descriptions = []
        # Limit to first few objects to avoid prompt overflow
        for i in range(min(5, world_state.x.shape[0])):
            # Features: Pos[0:3], Color[12:15]
            pos = world_state.x[i, 0:3]
            # Convert color to approx name or just mention object
            desc = f"an object at position {pos[0]:.1f}, {pos[1]:.1f}"
            descriptions.append(desc)

        return "A scene containing " + ", ".join(descriptions)

    def _describe_trajectory(self, trajectory: List[Any]) -> str:
        if not trajectory:
            return "nothing happening"

        # Simple motion description
        return "objects moving dynamically in a physics simulation"

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Image.Image:
        self._load_image_pipeline()

        augmented_prompt = f"{prompt}, {self._describe_state(world_state)}"

        if self.image_pipeline:
            return self.image_pipeline(augmented_prompt).images[0]
        else:
            return self._render_schematic(world_state)

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> List[Image.Image]:
        self._load_video_pipeline()

        augmented_prompt = f"{prompt}, {self._describe_trajectory(trajectory)}"

        if self.video_pipeline:
            # text-to-video-ms-1.7b usually returns a list of frames in output.frames
            # but sometimes it returns just a video tensor.
            # The standard pipeline output has a `frames` attribute which is List[List[PIL.Image]]
            output = self.video_pipeline(augmented_prompt, num_frames=len(trajectory))
            return output.frames[0]
        else:
            return [self._render_schematic(s) for s in trajectory]

    def _render_schematic(self, world_state: Any) -> Image.Image:
        # Fallback using PIL
        img = Image.new('RGB', (512, 512), color='black')
        draw = ImageDraw.Draw(img)

        if hasattr(world_state, 'x') and world_state.x.shape[0] > 0:
             # Assume positions are normalized or in some range.
             # Let's assume [-5, 5] maps to [0, 512]
             scale = 50.0
             center = 256

             for i in range(world_state.x.shape[0]):
                 pos = world_state.x[i, 0:2].detach().cpu().numpy()
                 color_vec = world_state.x[i, 12:15].detach().cpu().numpy()
                 # clip color to 0-1
                 color_vec = np.clip(color_vec, 0, 1)
                 color_int = tuple((color_vec * 255).astype(int))

                 x = int(pos[0] * scale + center)
                 y = int(pos[1] * scale + center)
                 r = 10
                 draw.ellipse([x-r, y-r, x+r, y+r], fill=color_int)

        return img
