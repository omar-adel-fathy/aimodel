import torch
from typing import Any, List, Optional
from PIL import Image
from src.rendering.base import BaseRenderer

try:
    from diffusers import StableDiffusionPipeline, TextToVideoSDPipeline
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False

class DiffusersRenderer(BaseRenderer):
    """
    Renderer using Hugging Face Diffusers for Text-to-Image and Text-to-Video generation.
    Supports Stable Diffusion and generic Text-to-Video pipelines.
    """
    def __init__(self, device='cpu', dtype=torch.float32):
        self.device = device
        self.dtype = dtype
        self.image_pipeline = None
        self.video_pipeline = None

    def _load_image_pipeline(self):
        if not DIFFUSERS_AVAILABLE:
            raise ImportError("Diffusers library not installed.")
        if self.image_pipeline is None:
            # Using stable-diffusion-v1-5 as default backbone
            model_id = "runwayml/stable-diffusion-v1-5"
            try:
                self.image_pipeline = StableDiffusionPipeline.from_pretrained(
                    model_id, torch_dtype=self.dtype
                ).to(self.device)
            except (OSError, EnvironmentError) as e:
                print(f"Failed to load image pipeline (network issue?): {e}")
                # Fallback handled in render method

    def _load_video_pipeline(self):
        if not DIFFUSERS_AVAILABLE:
            raise ImportError("Diffusers library not installed.")
        if self.video_pipeline is None:
            # Using TextToVideoSD (ModelScope)
            model_id = "damo-vilab/text-to-video-ms-1.7b"
            try:
                self.video_pipeline = TextToVideoSDPipeline.from_pretrained(
                    model_id, torch_dtype=self.dtype
                ).to(self.device)
            except (OSError, EnvironmentError) as e:
                print(f"Failed to load video pipeline (network issue?): {e}")

    def _describe_state(self, world_state: Any) -> str:
        """
        Convert world state (SceneGraph or PyG Data) into a text description.
        """
        description = []

        # If SceneGraph object
        if hasattr(world_state, 'graph'):
            for node, data in world_state.graph.nodes(data=True):
                color = data.get('color', [1,1,1])
                pos = data.get('position', [0,0,0])

                c_name = "object"
                if color[0] > 0.8: c_name = "red object"
                elif color[2] > 0.8: c_name = "blue object"
                elif color[1] > 0.8: c_name = "green object"

                description.append(f"{c_name} at ({pos[0]:.1f}, {pos[1]:.1f})")

        # If PyG Data object
        elif hasattr(world_state, 'x') and isinstance(world_state.x, torch.Tensor):
            x = world_state.x
            for i in range(x.size(0)):
                pos = x[i, 0:3].tolist()
                color = x[i, 12:15].tolist()

                c_name = "object"
                if color[0] > 0.8: c_name = "red object"
                elif color[2] > 0.8: c_name = "blue object"
                elif color[1] > 0.8: c_name = "green object"

                description.append(f"{c_name} at ({pos[0]:.1f}, {pos[1]:.1f})")

        if not description:
            return "abstract scene"

        return ", ".join(description)

    def render_image(self, world_state: Any, prompt: str, **kwargs) -> Image.Image:
        """
        Render a single image conditioned on the world state.
        """
        if not DIFFUSERS_AVAILABLE:
             return Image.new('RGB', (512, 512), color='black')

        self._load_image_pipeline()

        # Condition on state
        state_desc = self._describe_state(world_state)
        full_prompt = f"{prompt}. Scene details: {state_desc}"

        if self.image_pipeline:
            # Return the first image
            return self.image_pipeline(full_prompt, **kwargs).images[0]
        else:
            # Return schematic if model load failed
            return self._render_schematic(world_state)

    def render_video(self, trajectory: List[Any], prompt: str, **kwargs) -> List[Image.Image]:
        """
        Render a video from a trajectory.
        """
        if not DIFFUSERS_AVAILABLE:
             return [Image.new('RGB', (512, 512), color='black')]

        self._load_video_pipeline()

        if trajectory:
            start_desc = self._describe_state(trajectory[0])
            full_prompt = f"{prompt}. Starting with: {start_desc}"
        else:
            full_prompt = prompt

        if self.video_pipeline:
            return self.video_pipeline(full_prompt, **kwargs).frames
        else:
             # Return schematic sequence
            return [self._render_schematic(state) for state in trajectory]

    def _render_schematic(self, world_state: Any) -> Image.Image:
        """
        Fallback simple visualization using PIL.
        """
        img = Image.new('RGB', (512, 512), color='white')
        # Todo: draw circles based on pos.
        # For now just return blank with text maybe?
        return img
