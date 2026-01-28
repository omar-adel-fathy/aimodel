import torch
from .base import BaseRenderer
from typing import Any, List
from PIL import Image, ImageDraw

class DiffusersRenderer(BaseRenderer):
    def __init__(self, device='cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if self.image_pipeline is None:
            try:
                from diffusers import StableDiffusionPipeline
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float32
                ).to(self.device)
            except (OSError, EnvironmentError, ImportError) as e:
                print(f"Failed to load image pipeline: {e}")
                self.image_pipeline = "fallback"

    def _load_video_pipeline(self):
        if self.video_pipeline is None:
            try:
                from diffusers import TextToVideoSDPipeline
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained(
                    "damo-vilab/text-to-video-ms-1.7b", torch_dtype=torch.float32
                ).to(self.device)
            except (OSError, EnvironmentError, ImportError) as e:
                print(f"Failed to load video pipeline: {e}")
                self.video_pipeline = "fallback"

    def _render_schematic(self, state: Any) -> Image.Image:
        """Render a simple 2D schematic of the scene."""
        # Assume 2D projection of 3D coords for simplicity
        img = Image.new('RGB', (512, 512), color='white')
        draw = ImageDraw.Draw(img)

        # Scale world coords to image pixels. Assume world is approx -10 to 10
        scale = 20.0
        offset = 256

        if hasattr(state, 'graph'):
            for node, data in state.graph.nodes(data=True):
                pos = data.get('position', [0, 0, 0])
                radius = data.get('radius', 1.0)
                # Ensure radius is visible
                radius = max(radius, 0.5)
                color = data.get('color', [0.5, 0.5, 0.5])

                x = int(pos[0] * scale + offset)
                y = int(pos[1] * scale + offset)
                r = int(radius * scale)

                # Draw circle
                color_int = tuple(int(c * 255) for c in color)
                draw.ellipse([x-r, y-r, x+r, y+r], fill=color_int, outline='black')

        return img

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        self._load_image_pipeline()

        if self.image_pipeline == "fallback":
            return self._render_schematic(world_state)

        # Condition on world state: append description to prompt
        # In a real impl, we would use ControlNet with the schematic
        description = "Scene with objects: "
        if hasattr(world_state, 'graph'):
             description += str(list(world_state.graph.nodes()))

        full_prompt = f"{prompt}, {description}"

        # Helper to ensure we get an image
        output = self.image_pipeline(full_prompt)
        return output.images[0]

    def render_video(self, trajectory: List[Any], prompt: str, export_layout_video: bool = False, **kwargs) -> Any:
        if export_layout_video:
             return [self._render_schematic(state) for state in trajectory]

        self._load_video_pipeline()

        if self.video_pipeline == "fallback":
             return [self._render_schematic(state) for state in trajectory]

        # Generate video
        # The pipeline returns frames in output.frames which is a list of arrays or PIL images
        output = self.video_pipeline(prompt, num_frames=len(trajectory))

        # Ensure we return PIL images
        frames = output.frames
        # If frames is a list of list (batch), take first batch
        if isinstance(frames, list) and len(frames) > 0 and isinstance(frames[0], list):
             frames = frames[0]

        return frames
