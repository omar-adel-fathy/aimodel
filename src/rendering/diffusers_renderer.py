import torch
import numpy as np
from PIL import Image, ImageDraw
from typing import List, Any, Union
from .base import BaseRenderer

try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

class DiffusersRenderer(BaseRenderer):
    """
    Renderer that leverages Diffusers models (Stable Diffusion, Text-to-Video)
    to generate visuals from the world model state.
    """
    def __init__(self, device='cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

        if DIFFUSERS_AVAILABLE:
            # 1. Text -> Image
            try:
                # Default to a standard SD model
                model_id = "runwayml/stable-diffusion-v1-5"
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                    model_id,
                    torch_dtype=torch.float32
                ).to(device)
            except (OSError, EnvironmentError) as e:
                print(f"Warning: Could not load Stable Diffusion model ({e}). Using schematic fallback.")

            # 2. Video generation layer
            try:
                # Default to open-source text-to-video
                video_model_id = "damo-vilab/text-to-video-ms-1.7b"
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained(
                    video_model_id,
                    torch_dtype=torch.float32
                ).to(device)
            except (OSError, EnvironmentError) as e:
                print(f"Warning: Could not load Video Generation model ({e}). Using schematic fallback.")
        else:
             print("Warning: Diffusers library not found. Using schematic fallback.")

    def _generate_schematic(self, world_state) -> Image.Image:
        """
        Generates a 2D schematic representation of the world state (graph).
        Visualizes nodes as circles based on position, radius, and color.
        """
        img = Image.new('RGB', (512, 512), color='black')
        draw = ImageDraw.Draw(img)

        if hasattr(world_state, 'x'):
            features = world_state.x
            # Normalize positions to canvas.
            # Assuming world coordinates are roughly centered around 0 with range -10 to 10
            scale = 20.0 # pixels per unit
            center_offset = 256

            # features: [pos(3), vel(3), radius(1), mass(1), orientation(4), color(3)]
            # Indices: pos=0:3, radius=6, color=12:15

            for i in range(features.shape[0]):
                pos = features[i, :3]
                # Use .item() to get scalar
                x_pos = pos[0].item()
                y_pos = pos[1].item()

                # Default radius if feature is 0 or missing (though graph init sets defaults)
                radius_val = features[i, 6].item()
                if radius_val <= 0: radius_val = 1.0

                # RGB
                color_vals = features[i, 12:15].tolist()
                color = tuple(int(c * 255) for c in color_vals)

                x = int(x_pos * scale + center_offset)
                y = int(y_pos * scale + center_offset)
                r = int(radius_val * scale)

                # Draw object
                draw.ellipse([x-r, y-r, x+r, y+r], fill=color, outline='white')

        return img

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Image.Image:
        """
        Generate an image. Uses Stable Diffusion if available, otherwise a schematic.
        Conditioning on world_state is implicitly done by falling back to schematic
        or could be extended to ControlNet.
        """
        if self.image_pipeline:
            # For now, purely text-driven generation if pipeline exists
            # Ideally, we would use ControlNet here with _generate_schematic(world_state) as control
            return self.image_pipeline(prompt).images[0]
        else:
            return self._generate_schematic(world_state)

    def render_video(self, trajectory: List[Any], prompt: str, export_layout_video: bool = False, **kwargs) -> Union[List[Image.Image], Any]:
        """
        Generate a video.
        Args:
            trajectory: List of world states (Data objects)
            prompt: Text prompt for generation
            export_layout_video: If True, returns schematic frames regardless of model availability
        """
        if export_layout_video or self.video_pipeline is None:
            frames = [self._generate_schematic(state) for state in trajectory]
            return frames

        # Use Video Pipeline
        # Note: diffusers TextToVideo pipelines typically output a generic output object or frames
        video_frames = self.video_pipeline(prompt, num_frames=len(trajectory)).frames
        return video_frames
