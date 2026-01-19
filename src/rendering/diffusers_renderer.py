from typing import Any, List, Optional
import torch
from .base import BaseRenderer
import logging
from PIL import Image, ImageDraw
import numpy as np

# Set up logging
logger = logging.getLogger(__name__)

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for Text-to-Image and Text-to-Video generation.
    Supports conditioning on world state via layout generation (e.g. for ControlNet).
    """

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.image_pipeline = None
        self.video_pipeline = None

        # We delay loading to avoid massive downloads during initialization unless requested
        # or we handle it gracefully.

    def _load_image_pipeline(self, use_controlnet: bool = False):
        if self.image_pipeline is not None:
            # Note: Switching between controlnet and non-controlnet is not handled here for simplicity.
            # Assuming usage pattern doesn't switch dynamically in this prototype.
            return

        try:
            from diffusers import StableDiffusionPipeline, StableDiffusionControlNetPipeline, ControlNetModel

            if use_controlnet:
                logger.info("Loading Stable Diffusion Pipeline with ControlNet...")
                # Using a standard canny controlnet as an example placeholder
                controlnet = ControlNetModel.from_pretrained(
                    "lllyasviel/sd-controlnet-canny",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                )
                self.image_pipeline = StableDiffusionControlNetPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    controlnet=controlnet,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                )
            else:
                logger.info("Loading Stable Diffusion Pipeline...")
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                )

            self.image_pipeline.to(self.device)
        except Exception as e:
            logger.error(f"Failed to load image pipeline: {e}")
            raise e

    def _load_video_pipeline(self):
        if self.video_pipeline is not None:
            return

        try:
            # Using ModelScope text-to-video as it is a common open source choice in diffusers
            from diffusers import DiffusionPipeline
            logger.info("Loading Video Generation Pipeline...")
            self.video_pipeline = DiffusionPipeline.from_pretrained(
                "damo-vilab/text-to-video-ms-1.7b",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                variant="fp16" if self.device == "cuda" else None
            )
            self.video_pipeline.to(self.device)
        except Exception as e:
            logger.error(f"Failed to load video pipeline: {e}")
            raise e

    def _render_layout(self, world_state: Any) -> Image.Image:
        """
        Render a simple 2D layout of the world state to condition the generation.
        This acts as a map for ControlNet (e.g., Canny or Depth).
        """
        # Create a black background image
        img_size = (512, 512)
        image = Image.new("RGB", img_size, "black")
        draw = ImageDraw.Draw(image)

        if not hasattr(world_state, 'x'):
            logger.warning("World state does not have 'x' features. Returning blank layout.")
            return image

        # Assume world_state.x contains [pos_x, pos_y, pos_z, radius, ...]
        # We project x, y to image coordinates.
        # Let's assume the world coordinates are in range approx [-2, 2]

        scale = 100
        center_x, center_y = img_size[0] // 2, img_size[1] // 2

        # Iterate over nodes (objects)
        # world_state.x is a tensor. Convert to numpy for drawing.
        if torch.is_tensor(world_state.x):
            features = world_state.x.detach().cpu().numpy()
        else:
            features = world_state.x

        for i in range(features.shape[0]):
            pos = features[i, :3]
            radius = features[i, 6] if features.shape[1] > 6 else 0.5

            # Project to screen
            screen_x = center_x + int(pos[0] * scale)
            screen_y = center_y - int(pos[1] * scale) # Y up in 3D, down in 2D image
            screen_r = int(radius * scale)

            # Draw circle (white for high contrast edge detection)
            draw.ellipse(
                (screen_x - screen_r, screen_y - screen_r, screen_x + screen_r, screen_y + screen_r),
                fill="white", outline="white"
            )

        return image

    def render_image(self, world_state: Any, prompt: str, use_controlnet: bool = False, **kwargs) -> Any:
        """
        Generate an image based on the world state and a text prompt.
        If use_controlnet is True, it generates a layout from world_state and uses it to guide generation.
        """
        self._load_image_pipeline(use_controlnet=use_controlnet)

        if use_controlnet:
            layout_image = self._render_layout(world_state)
            # Pass image as 'image' kwarg for ControlNet pipeline.
            # We wrap it in a list as some pipelines expect batches.
            image = self.image_pipeline(prompt, image=layout_image, **kwargs).images[0]
        else:
            image = self.image_pipeline(prompt, **kwargs).images[0]

        return image

    def render_video(self, trajectory: List[Any], prompt: str, export_layout_video: bool = False, **kwargs) -> Any:
        """
        Generate a video based on a trajectory of world states and a text prompt.

        Args:
            trajectory: List of world states (Data objects).
            prompt: Text description.
            export_layout_video: If True, returns a list of layout PIL images (schematic video) instead of diffusion video.
        """
        if export_layout_video:
            frames = []
            for state in trajectory:
                frames.append(self._render_layout(state))
            return frames

        self._load_video_pipeline()

        # Currently, standard Text-to-Video models don't easily accept per-frame conditioning
        # without complex adapters (like ControlNet-Video).
        # We assume the prompt drives the style/content, and consistency is handled by the model.
        # Future: Use AnimateDiff or similar with the layout sequence.

        video_frames = self.video_pipeline(prompt, **kwargs).frames[0]
        return video_frames
