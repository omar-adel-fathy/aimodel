from .base import BaseRenderer
from typing import Any, List, Optional
import torch
import numpy as np
from PIL import Image, ImageDraw

try:
    from diffusers import StableDiffusionPipeline
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

class DiffusersRenderer(BaseRenderer):
    def __init__(self, device='cpu'):
        self.device = device
        self.pipeline = None

        if DIFFUSERS_AVAILABLE:
            try:
                # Attempt to load SD.
                # This requires internet and huggingface access.
                # We wrap in try-except to allow running in restricted environments.
                self.pipeline = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    torch_dtype=torch.float32
                ).to(device)
            except (OSError, EnvironmentError) as e:
                print(f"Could not load Stable Diffusion model: {e}. Falling back to layout rendering.")
                self.pipeline = None
            except Exception as e:
                print(f"Unexpected error loading Stable Diffusion: {e}. Falling back to layout rendering.")
                self.pipeline = None

    def _render_layout(self, world_state: Any, width=512, height=512) -> Image.Image:
        """
        Render a schematic layout of the world state.
        world_state: torch_geometric Data object.
        """
        image = Image.new("RGB", (width, height), "black")
        draw = ImageDraw.Draw(image)

        if not hasattr(world_state, 'x'):
            return image

        # Schema from SceneGraph:
        # pos(0-2), vel(3-5), radius(6), mass(7), orient(8-11), color(12-14)

        # Move data to cpu/numpy
        try:
            positions = world_state.x[:, :2].detach().cpu().numpy()
            if world_state.x.shape[1] > 6:
                radii = world_state.x[:, 6].detach().cpu().numpy()
            else:
                radii = np.ones(len(positions))

            if world_state.x.shape[1] > 14:
                colors = world_state.x[:, 12:15].detach().cpu().numpy()
            else:
                colors = np.ones((len(positions), 3)) * 0.5
        except Exception:
            # Fallback if shapes don't match
            return image

        # Scale to image
        scale = 50.0 # pixels per unit
        center_x, center_y = width // 2, height // 2

        for pos, r, c in zip(positions, radii, colors):
            x = center_x + int(pos[0] * scale)
            y = center_y - int(pos[1] * scale) # Y up in world, down in image
            r_px = int(max(r * scale, 2))

            color = tuple((c * 255).astype(int))

            draw.ellipse([x - r_px, y - r_px, x + r_px, y + r_px], fill=color, outline="white")

        return image

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Image.Image:
        """
        Render an image. If model is available, use it. Else return layout.
        """
        layout = self._render_layout(world_state)

        if self.pipeline:
            try:
                # Simple T2I for now.
                # In a full implementation, we would use the layout as a ControlNet input.
                result = self.pipeline(prompt).images[0]
                return result
            except Exception as e:
                print(f"Rendering failed: {e}")
                return layout

        return layout

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> Any:
        """
        Render a sequence of images.
        """
        frames = [self.render_image(state, prompt) for state in trajectory]
        return frames
