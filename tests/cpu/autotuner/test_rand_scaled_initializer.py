import pytest
import torch

from flashinfer.autotuner.initializers import autotuner_initializer_rand_scaled

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rand_scaled_preserves_values_and_rng(dtype):
    device = torch.device("cpu")
    reference_rng = torch.Generator().manual_seed(42)
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(reference_rng.get_state())
        expected = (torch.rand((8, 16), generator=reference_rng) * 10 - 5).to(dtype)
        actual = autotuner_initializer_rand_scaled((8, 16), dtype, device)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), reference_rng.get_state())


def test_rand_scaled_reuses_random_storage(monkeypatch):
    draw = torch.full((16,), 0.25)
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: draw)

    result = autotuner_initializer_rand_scaled(draw.shape, draw.dtype, draw.device)

    assert result.data_ptr() == draw.data_ptr()
