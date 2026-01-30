import torch
import numpy as np
from PIL import Image, ImageDraw
try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline
except ImportError:
    # Handle missing dependency gracefully for environments where diffusers isn't installed
    StableDiffusionPipeline = None
    TextToVideoSDPipeline = None

from src.rendering.base import BaseRenderer

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Diffusers library for Text-to-Image and Text-to-Video generation.
    """
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if self.image_pipeline is None and StableDiffusionPipeline is not None:
            try:
                # Using a standard lightweight model or the one requested
                self.image_pipeline = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32)
                self.image_pipeline.to(self.device)
            except (OSError, EnvironmentError) as e:
                print(f"Warning: Failed to load image pipeline: {e}")
                self.image_pipeline = None

    def _load_video_pipeline(self):
        if self.video_pipeline is None and TextToVideoSDPipeline is not None:
            try:
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained("damo-vilab/text-to-video-ms-1.7b", torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32)
                self.video_pipeline.to(self.device)
            except (OSError, EnvironmentError) as e:
                print(f"Warning: Failed to load video pipeline: {e}")
                self.video_pipeline = None

    def _generate_layout(self, world_state):
        """
        Generate a schematic 2D layout from the world state.
        """
        img_size = 512
        img = Image.new('RGB', (img_size, img_size), color='black')
        draw = ImageDraw.Draw(img)

        if hasattr(world_state, 'x') and world_state.x is not None and world_state.x.numel() > 0:
            # Safely detach and convert to numpy
            positions = world_state.x[:, 0:2].detach().cpu().numpy()

            # Check if radius exists (index 6)
            if world_state.x.shape[1] > 6:
                radii = world_state.x[:, 6].detach().cpu().numpy()
            else:
                radii = np.ones(len(positions))

            # Check if color exists (index 12-14)
            if world_state.x.shape[1] >= 15:
                colors = world_state.x[:, 12:15].detach().cpu().numpy()
            else:
                colors = np.ones((len(positions), 3))

            # Simple normalization mapping [-10, 10] to [0, 512]
            scale = img_size / 20.0
            offset = img_size / 2.0

            for i in range(len(positions)):
                x, y = positions[i]
                r = radii[i] if radii[i] > 0 else 0.5
                c = tuple((colors[i] * 255).astype(int))

                sx = x * scale + offset
                sy = y * scale + offset
                sr = r * scale

                draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=c)

        return img

    def _describe_state(self, world_state):
        """
        Generate a text description of the world state to augment the prompt.
        """
        if not hasattr(world_state, 'x') or world_state.x is None or world_state.x.numel() == 0:
            return ""

        desc = []
        # Describe first few objects to avoid prompt overflow
        positions = world_state.x[:, 0:2].detach().cpu().numpy()
        # Assume color is at 12:15
        if world_state.x.shape[1] >= 15:
            colors = world_state.x[:, 12:15].detach().cpu().numpy()
        else:
            colors = np.zeros((len(positions), 3))

        for i in range(min(len(positions), 5)):
            pos = positions[i]
            col = colors[i]

            # Simple color heuristic
            color_name = "object"
            if col[0] > 0.5 and col[1] < 0.5 and col[2] < 0.5: color_name = "red object"
            elif col[0] < 0.5 and col[1] > 0.5 and col[2] < 0.5: color_name = "green object"
            elif col[0] < 0.5 and col[1] < 0.5 and col[2] > 0.5: color_name = "blue object"

            desc.append(f"{color_name} at ({pos[0]:.1f}, {pos[1]:.1f})")

        return ", ".join(desc)

    def render_image(self, world_state, prompt, **kwargs):
        """
        Render a single image. Fallback to schematic layout if model fails.
        """
        layout = self._generate_layout(world_state)

        self._load_image_pipeline()
        if self.image_pipeline is None:
            return layout

        try:
            # Augment prompt with state description for better conditioning
            state_desc = self._describe_state(world_state)
            full_prompt = f"{prompt}. Scene contains: {state_desc}"

            # Generate from prompt
            image = self.image_pipeline(full_prompt).images[0]
            return image
        except Exception as e:
            print(f"Image generation error: {e}")
            return layout

    def render_video(self, trajectory, prompt, **kwargs):
        """
        Render a video from a trajectory.
        """
        self._load_video_pipeline()

        # Prepare fallback frames
        schematic_frames = [self._generate_layout(state) for state in trajectory]

        if self.video_pipeline is None:
            return schematic_frames

        try:
            # Video generation
            # Note: num_frames might be limited by the model (often 16 or 24)
            output = self.video_pipeline(prompt, num_frames=len(trajectory))
            return output.frames[0] if hasattr(output, 'frames') else schematic_frames
        except Exception as e:
            print(f"Video generation error: {e}")
            return schematic_frames
