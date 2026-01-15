import pytest
from unittest.mock import MagicMock, patch
from src.rendering.diffusers_renderer import DiffusersRenderer

@patch("src.rendering.diffusers_renderer.StableDiffusionPipeline")
def test_diffusers_renderer_init(mock_pipeline):
    renderer = DiffusersRenderer()
    assert renderer.model_id == "runwayml/stable-diffusion-v1-5"
    assert renderer.pipeline is None

@patch("src.rendering.diffusers_renderer.StableDiffusionPipeline")
def test_diffusers_renderer_render_image(mock_pipeline_cls):
    # Setup mock
    mock_pipeline_instance = MagicMock()
    mock_pipeline_cls.from_pretrained.return_value = mock_pipeline_instance

    # Mock the return value of the pipeline call
    mock_image = MagicMock()
    mock_pipeline_instance.return_value.images = [mock_image]

    renderer = DiffusersRenderer(device="cpu")
    image = renderer.render_image(world_state=None, prompt="a cat")

    # Verify calls
    mock_pipeline_cls.from_pretrained.assert_called_once()
    mock_pipeline_instance.assert_called_once()
    assert image == mock_image

def test_diffusers_renderer_render_video():
    renderer = DiffusersRenderer()
    with pytest.raises(NotImplementedError):
        renderer.render_video(trajectory=[], prompt="test")
