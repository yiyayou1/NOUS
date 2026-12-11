import torch

from models import build_nous_x4


def test_output_shape():
    model = build_nous_x4().eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 8, 8))
    assert output.shape == (1, 3, 32, 32)
