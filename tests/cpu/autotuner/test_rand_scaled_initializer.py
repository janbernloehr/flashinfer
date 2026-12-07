import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flashinfer.autotuner.initializers import autotuner_initializer_rand_scaled

pytestmark = pytest.mark.cpu_only


@pytest.fixture(params=[torch.float16, torch.float32, torch.float64])
def default_dtype(request):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    try:
        yield request.param
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("shape", [(), (2, 0), (17, 31)])
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.int8],
)
def test_rand_scaled_values_and_rng_state(default_dtype, shape, dtype):
    device = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        initial_state = torch.get_rng_state()
        expected = (torch.rand(shape, device=device) * 10 - 5).to(dtype)
        expected_state = torch.get_rng_state()

        torch.set_rng_state(initial_state)
        actual = autotuner_initializer_rand_scaled(shape, dtype, device)
        assert torch.equal(torch.get_rng_state(), expected_state)

    assert actual.device == device
    assert actual.shape == shape
    assert actual.dtype == dtype
    assert torch.equal(
        actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)
    )


def test_rand_scaled_reuses_random_storage(default_dtype):
    shape = (8192, 248320)
    storages = {}

    class RecordStorage(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            if isinstance(output, torch.Tensor) and output.shape == shape:
                # Meta tensors have storage identities even though they allocate no data.
                storages[output.untyped_storage()] = output.dtype
            return output

    with RecordStorage():
        result = autotuner_initializer_rand_scaled(
            shape, torch.bfloat16, torch.device("meta")
        )

    assert result.shape == shape
    assert result.dtype == torch.bfloat16
    assert list(storages.values()) == [default_dtype, torch.bfloat16]
