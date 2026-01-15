import torch
import pytest
from src.utils.moe import MixtureOfExperts

def test_moe_forward():
    batch_size = 10
    input_dim = 32
    output_dim = 16
    num_experts = 4
    top_k = 2

    moe = MixtureOfExperts(num_experts, input_dim, output_dim, top_k)
    x = torch.randn(batch_size, input_dim)

    output = moe(x)

    assert output.shape == (batch_size, output_dim)
    assert not torch.isnan(output).any()

def test_moe_top_k_1():
    batch_size = 5
    input_dim = 10
    output_dim = 5
    num_experts = 3
    top_k = 1

    moe = MixtureOfExperts(num_experts, input_dim, output_dim, top_k)
    x = torch.randn(batch_size, input_dim)
    output = moe(x)

    assert output.shape == (batch_size, output_dim)
