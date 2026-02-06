from .base import BaseRenderer
from typing import Any, List, Optional
import torch
from PIL import Image, ImageDraw

try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline
except ImportError:
    StableDiffusionPipeline = None
    TextToVideoSDPipeline = None
except Exception:
    # Handle other potential errors during import (e.g. config issues)
    StableDiffusionPipeline = None
    TextToVideoSDPipeline = None

class DiffusersRenderer(BaseRenderer):
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu', image_model_id="runwayml/stable-diffusion-v1-5", video_model_id="damo-vilab/text-to-video-ms-1.7b"):
        self.device = device
        self.image_model_id = image_model_id
        self.video_model_id = video_model_id
        self.image_pipe = None
        self.video_pipe = None

    def _load_image_pipeline(self):
        if self.image_pipe is None and StableDiffusionPipeline:
            print(f"Loading image pipeline: {self.image_model_id}")
            try:
                self.image_pipe = StableDiffusionPipeline.from_pretrained(self.image_model_id, torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32)
                self.image_pipe.to(self.device)
            except (OSError, EnvironmentError) as e:
                 print(f"Failed to load image pipeline: {e}")

    def _load_video_pipeline(self):
        if self.video_pipe is None and TextToVideoSDPipeline:
            print(f"Loading video pipeline: {self.video_model_id}")
            try:
                self.video_pipe = TextToVideoSDPipeline.from_pretrained(self.video_model_id, torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32)
                self.video_pipe.to(self.device)
            except (OSError, EnvironmentError) as e:
                print(f"Failed to load video pipeline: {e}")

    def _describe_state(self, world_state: Any) -> str:
        """
        Heuristic to describe the world state in text.
        Assumes world_state is a torch_geometric Data object or similar.
        """
        # Feature layout: [pos(3), vel(3), radius(1), mass(1), orientation(4), color(3)]
        if not hasattr(world_state, 'x') or world_state.x.size(0) == 0:
             return "an empty void"

        description_parts = []
        # Describe first few objects
        num_objects = min(world_state.x.size(0), 3)
        for i in range(num_objects):
            # Simple format position
            pos = world_state.x[i, :3]
            # Use basic colors based on RGB values
            r, g, b = world_state.x[i, 12:15]
            color_name = "colored"
            if r > g and r > b: color_name = "red"
            elif g > r and g > b: color_name = "green"
            elif b > r and b > g: color_name = "blue"

            description_parts.append(f"{color_name} object at ({pos[0]:.1f}, {pos[1]:.1f})")

        return " and ".join(description_parts)

    def _describe_trajectory(self, trajectory: List[Any]) -> str:
        if not trajectory:
            return ""
        start = trajectory[0]
        end = trajectory[-1]

        # Simple heuristic: compare positions of first object
        if start.x.size(0) > 0 and end.x.size(0) > 0:
            start_pos = start.x[0, :2]
            end_pos = end.x[0, :2]
            diff = end_pos - start_pos
            direction = ""
            if abs(diff[0]) > abs(diff[1]):
                direction = "right" if diff[0] > 0 else "left"
            else:
                direction = "up" if diff[1] > 0 else "down"
            return f"objects moving {direction}"
        return "dynamic scene"

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        state_desc = self._describe_state(world_state)
        full_prompt = f"{prompt}, {state_desc}"

        self._load_image_pipeline()
        if self.image_pipe:
            return self.image_pipe(full_prompt).images[0]
        else:
            print("Image pipeline not available, returning placeholder.")
            return self._render_placeholder(world_state)

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> Any:
        # Trajectory is list of states
        if not trajectory:
             return None

        motion_desc = self._describe_trajectory(trajectory)
        full_prompt = f"{prompt}, {motion_desc}"

        self._load_video_pipeline()
        if self.video_pipe:
            # Video pipeline generation
            # Note: num_frames support depends on specific model/pipeline
            video_frames = self.video_pipe(full_prompt, num_frames=len(trajectory)).frames
            return video_frames
        else:
            print("Video pipeline not available, returning placeholder.")
            return [self._render_placeholder(state) for state in trajectory]

    def _render_placeholder(self, state):
        # Create a simple PIL image visualization
        img = Image.new('RGB', (512, 512), color='white')
        draw = ImageDraw.Draw(img)

        if hasattr(state, 'x'):
            for i in range(state.x.size(0)):
                # Map pos x,y (-10..10) to 0..512
                # Ensure we detach to avoid grad issues
                pos_x = state.x[i, 0].detach().cpu().item()
                pos_y = state.x[i, 1].detach().cpu().item()
                radius = state.x[i, 6].detach().cpu().item()

                x = (pos_x + 10) / 20 * 512
                y = (pos_y + 10) / 20 * 512
                r = radius * 10 # Scale radius
                draw.ellipse([x-r, y-r, x+r, y+r], fill='blue', outline='black')

        return img
