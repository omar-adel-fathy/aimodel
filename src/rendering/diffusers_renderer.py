import torch
from src.rendering.base import BaseRenderer
from typing import Any, List, Optional
from PIL import Image, ImageDraw
import numpy as np

class DiffusersRenderer(BaseRenderer):
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if self.image_pipeline is None:
            try:
                from diffusers import StableDiffusionPipeline
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
                ).to(self.device)
            except (OSError, EnvironmentError, ImportError) as e:
                print(f"Warning: Failed to load image pipeline: {e}. using schematic fallback.")
                self.image_pipeline = "fallback"

    def _load_video_pipeline(self):
        if self.video_pipeline is None:
            try:
                from diffusers import TextToVideoSDPipeline
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained(
                    "damo-vilab/text-to-video-ms-1.7b",
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
                ).to(self.device)
            except (OSError, EnvironmentError, ImportError) as e:
                print(f"Warning: Failed to load video pipeline: {e}. using schematic fallback.")
                self.video_pipeline = "fallback"

    def _describe_state(self, world_state) -> str:
        # Convert world_state (Data object) to a text description
        desc_parts = []
        if not hasattr(world_state, 'x') or world_state.x.shape[0] == 0:
            return "empty scene"

        for i in range(min(5, world_state.x.shape[0])):
            pos = world_state.x[i, :3]
            desc_parts.append(f"object at ({pos[0]:.1f}, {pos[1]:.1f})")

        return ", ".join(desc_parts)

    def _render_schematic(self, world_state, width=512, height=512) -> Image.Image:
        img = Image.new('RGB', (width, height), color='black')
        draw = ImageDraw.Draw(img)

        if not hasattr(world_state, 'x') or world_state.x.shape[0] == 0:
            return img

        # Assume coordinates are in -10 to 10 range, map to screen
        scale = 20.0
        center_x, center_y = width // 2, height // 2

        for i in range(world_state.x.shape[0]):
            pos = world_state.x[i, :3].detach().cpu().numpy()
            radius = world_state.x[i, 6].item()
            color = world_state.x[i, 12:15].detach().cpu().numpy()

            x = int(center_x + pos[0] * (width / scale))
            y = int(center_y - pos[1] * (height / scale))
            r = int(max(2, radius * (width / scale)))

            c = tuple((color * 255).astype(int))

            draw.ellipse([x-r, y-r, x+r, y+r], fill=c)

        return img

    def _describe_trajectory(self, trajectory: List[Any]) -> str:
        # Heuristic description of motion
        if not trajectory or len(trajectory) < 2:
            return ""

        start_state = trajectory[0]
        end_state = trajectory[-1]

        if not hasattr(start_state, 'x') or not hasattr(end_state, 'x'):
            return ""

        desc = []
        # Check first few objects
        num_objs = min(start_state.x.shape[0], end_state.x.shape[0], 3)
        for i in range(num_objs):
            pos_start = start_state.x[i, :3]
            pos_end = end_state.x[i, :3]
            diff = pos_end - pos_start

            # Simple direction logic
            if diff.norm() > 0.1:
                direction = ""
                if abs(diff[0]) > abs(diff[1]):
                    direction = "right" if diff[0] > 0 else "left"
                else:
                    direction = "up" if diff[1] > 0 else "down"
                desc.append(f"object moving {direction}")

        return ", ".join(desc)

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Image.Image:
        self._load_image_pipeline()

        augmented_prompt = f"{prompt}, {self._describe_state(world_state)}"

        if self.image_pipeline == "fallback":
            return self._render_schematic(world_state)

        try:
            image = self.image_pipeline(augmented_prompt, **kwargs).images[0]
            return image
        except Exception as e:
            print(f"Error rendering image: {e}")
            return self._render_schematic(world_state)

    def render_video(self, trajectory: List[Any], prompt: str, export_layout_video: bool = False, **kwargs) -> List[Image.Image]:
        if export_layout_video:
            return [self._render_schematic(state) for state in trajectory]

        self._load_video_pipeline()

        if self.video_pipeline == "fallback":
             return [self._render_schematic(state) for state in trajectory]

        augmented_prompt = f"{prompt}, {self._describe_trajectory(trajectory)}"

        try:
            output = self.video_pipeline(augmented_prompt, **kwargs)
            if hasattr(output, 'frames'):
                 return output.frames[0]
            return [self._render_schematic(state) for state in trajectory]
        except Exception as e:
            print(f"Error rendering video: {e}")
            return [self._render_schematic(state) for state in trajectory]
