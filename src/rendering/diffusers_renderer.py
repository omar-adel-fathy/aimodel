import torch
from typing import Any, List, Optional
from PIL import Image, ImageDraw
from .base import BaseRenderer

try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for text-to-image and text-to-video.
    """
    def __init__(self, device='cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if not DIFFUSERS_AVAILABLE:
            return

        if self.image_pipeline is None:
            try:
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    torch_dtype=torch.float32
                )
                self.image_pipeline.to(self.device)
            except Exception as e:
                print(f"Failed to load image pipeline: {e}")

    def _load_video_pipeline(self):
        if not DIFFUSERS_AVAILABLE:
            return

        if self.video_pipeline is None:
            try:
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained(
                    "damo-vilab/text-to-video-ms-1.7b",
                    torch_dtype=torch.float32
                )
                self.video_pipeline.to(self.device)
            except Exception as e:
                 print(f"Failed to load video pipeline: {e}")

    def _describe_state(self, world_state: Any) -> str:
        """
        Convert world state to a text description to condition the generation.
        """
        description = "Scene objects: "
        if hasattr(world_state, 'x') and world_state.x.shape[0] > 0:
            for i in range(min(5, world_state.x.shape[0])):
                # Check for color (idx 12-14) and position (0-2)
                if world_state.x.shape[1] >= 15:
                    color = world_state.x[i, 12:15].tolist()
                    pos = world_state.x[i, 0:3].tolist()
                    description += f"obj at ({pos[0]:.1f}, {pos[1]:.1f}) color {color}, "
        return description

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        self._load_image_pipeline()

        state_desc = self._describe_state(world_state)
        full_prompt = f"{prompt}. {state_desc}"

        if self.image_pipeline:
            return self.image_pipeline(full_prompt).images[0]
        else:
            return self._render_schematic(world_state)

    def _describe_trajectory(self, trajectory: List[Any]) -> str:
        """
        Describe the motion in the trajectory to guide video generation.
        """
        if not trajectory or len(trajectory) < 2:
            return ""

        start_state = trajectory[0]
        end_state = trajectory[-1]

        motion_desc = "Motion: "
        if hasattr(start_state, 'x') and hasattr(end_state, 'x'):
             # compare positions of first few objects
             num_objs = min(start_state.x.shape[0], end_state.x.shape[0], 3)
             for i in range(num_objs):
                 start_pos = start_state.x[i, 0:2]
                 end_pos = end_state.x[i, 0:2]
                 diff = end_pos - start_pos

                 # Simple direction logic
                 dx = diff[0].item()
                 dy = diff[1].item()

                 direction = ""
                 if abs(dx) > abs(dy):
                     direction = "right" if dx > 0 else "left"
                 else:
                     direction = "up" if dy > 0 else "down"

                 motion_desc += f"object {i} moves {direction}, "

        return motion_desc

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> Any:
        self._load_video_pipeline()

        # Enhance prompt with trajectory info
        motion_desc = self._describe_trajectory(trajectory)
        full_prompt = f"{prompt}. {motion_desc}"

        if self.video_pipeline:
            # Generate video using the prompt enriched with motion description.
            output = self.video_pipeline(full_prompt, num_frames=len(trajectory))
            return output.frames
        else:
            return [self._render_schematic(state) for state in trajectory]

    def _render_schematic(self, world_state: Any) -> Image.Image:
        """
        Draw a simple 2D schematic of the scene using PIL as a fallback.
        """
        img = Image.new('RGB', (512, 512), color='white')
        draw = ImageDraw.Draw(img)

        if hasattr(world_state, 'x'):
             for i in range(world_state.x.shape[0]):
                 if world_state.x.shape[1] >= 2:
                     pos = world_state.x[i, 0:2] # X, Y
                     # Map -10..10 to 0..512
                     x = int((pos[0].item() + 10) / 20 * 512)
                     y = int((pos[1].item() + 10) / 20 * 512)
                     radius = 10
                     draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill='blue')
        return img
