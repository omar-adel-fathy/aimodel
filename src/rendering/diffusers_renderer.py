import torch
from typing import List, Any
from PIL import Image, ImageDraw
import numpy as np

try:
    from diffusers import StableDiffusionPipeline, DiffusionPipeline, DPMSolverMultistepScheduler
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

from src.rendering.base import BaseRenderer

class DiffusersRenderer(BaseRenderer):
    """
    Renderer implementation using Hugging Face Diffusers.
    Supports Text-to-Image (Stable Diffusion) and Text-to-Video.
    """

    def __init__(self, device='cpu'):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if not DIFFUSERS_AVAILABLE:
            print("Diffusers library not available.")
            return

        if self.image_pipeline is None:
            try:
                # Defaulting to a lightweight or standard model
                model_id = "runwayml/stable-diffusion-v1-5"
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
                self.image_pipeline = self.image_pipeline.to(self.device)
            except Exception as e:
                print(f"Failed to load image pipeline: {e}")

    def _load_video_pipeline(self):
        if not DIFFUSERS_AVAILABLE:
            return

        if self.video_pipeline is None:
            try:
                # Using a standard open-source video generation model supported by diffusers
                # e.g., damo-vilab/text-to-video-ms-1.7b
                model_id = "damo-vilab/text-to-video-ms-1.7b"
                self.video_pipeline = DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16, variant="fp16")
                self.video_pipeline.scheduler = DPMSolverMultistepScheduler.from_config(self.video_pipeline.scheduler.config)
                self.video_pipeline.enable_model_cpu_offload()
            except Exception as e:
                print(f"Failed to load video pipeline: {e}")

    def _generate_layout_image(self, world_state, width=512, height=512) -> Image.Image:
        """
        Generates a schematic layout image from the world state (SceneGraph).
        This serves as a condition or fallback.
        """
        img = Image.new('RGB', (width, height), color='black')
        draw = ImageDraw.Draw(img)

        # world_state is assumed to be the PyG Data object or SceneGraph
        # Here we assume it's the PyG Data object x tensor for simplicity in this method
        # x: [pos(3), vel(3), radius(1), ...]

        if hasattr(world_state, 'x'):
            x = world_state.x
            # Normalize positions to image coordinates (assuming -5 to 5 world space)
            scale = width / 10.0
            offset = width / 2.0

            for i in range(x.shape[0]):
                pos = x[i, :2].detach().cpu().numpy()
                radius = x[i, 6].item() if x.shape[1] > 6 else 0.5

                screen_x = pos[0] * scale + offset
                screen_y = -pos[1] * scale + offset # Flip Y
                r_px = radius * scale

                color = (255, 255, 255)
                if x.shape[1] >= 15:
                    c = x[i, 12:15].detach().cpu().numpy()
                    color = tuple((c * 255).astype(int))

                draw.ellipse(
                    (screen_x - r_px, screen_y - r_px, screen_x + r_px, screen_y + r_px),
                    fill=color, outline='white'
                )
        return img

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Any:
        """
        Render an image using Stable Diffusion, optionally conditioned on world state.
        """
        self._load_image_pipeline()

        # Fallback to layout generation if pipeline not available
        if self.image_pipeline is None:
            print("Image pipeline unavailable, returning layout.")
            return self._generate_layout_image(world_state)

        # In a full implementation, we would use ControlNet here with the layout image.
        # For now, we rely on the prompt.
        try:
            image = self.image_pipeline(prompt).images[0]
            return image
        except Exception as e:
            print(f"Error during generation: {e}")
            return self._generate_layout_image(world_state)

    def render_video(self, trajectory: List[Any], prompt: str, export_layout_video: bool = False, **kwargs) -> Any:
        """
        Render a video from a trajectory.
        If export_layout_video is True, returns a sequence of schematic images.
        Otherwise attempts to use the video generation model.
        """
        if export_layout_video:
            return [self._generate_layout_image(state) for state in trajectory]

        self._load_video_pipeline()

        if self.video_pipeline is None:
            print("Video pipeline unavailable, returning layout video.")
            return [self._generate_layout_image(state) for state in trajectory]

        try:
            video_frames = self.video_pipeline(prompt, num_frames=len(trajectory)).frames
            # Assuming output is a list of arrays or PIL images
            return video_frames
        except Exception as e:
            print(f"Error during video generation: {e}")
            return [self._generate_layout_image(state) for state in trajectory]
