"""Native projection tiles preserve exact contractions at partial token extents."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

torch = pytest.importorskip('torch')
native = pytest.importorskip('shifter._cuda')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.fixture(scope='module')
def projection_probe(tmp_path_factory, quant_cuda_include, native_platform_include):
    pytest.importorskip('pybind11')
    if not native.device_capabilities(0)['compatible']:
        pytest.skip('compatible native build required')
    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME is None:
        pytest.skip('CUDA headers required')
    root = Path(__file__).resolve().parents[1]
    libraries = Path(native.__file__).parent
    output = tmp_path_factory.mktemp('a16-projection') / ('_a16_projection_probe' + sysconfig.get_config_var('EXT_SUFFIX'))
    includes = subprocess.check_output([sys.executable, '-m', 'pybind11', '--includes'], text=True).split()
    subprocess.run(['c++', '-O2', '-shared', '-std=c++20', '-fPIC', *includes,
        '-I'+str(root/'src'), '-I'+str(Path(CUDA_HOME)/'include'), quant_cuda_include, native_platform_include,
        str(root/'tests/native/a16_projection_probe.cpp'), '-L'+str(libraries),
        '-lshifter_native_ops', '-lshifter_native_core',
        '-L'+str(Path(CUDA_HOME)/'lib64'), '-lcudart',
        '-Wl,-rpath,'+str(libraries), '-o', str(output)], check=True, capture_output=True, text=True)
    spec = importlib.util.spec_from_file_location('_a16_projection_probe', output)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.mark.parametrize('columns', [1024, 5120, 17408])
@pytest.mark.parametrize('tokens', [9, 16, 17, 32, 33])
def test_wide_and_partial_tiles_match_independent_exact_dot(projection_probe, columns, tokens):
    rng = np.random.default_rng(71)
    codes = rng.integers(-128, 128, (128, columns), dtype=np.int8)
    x = torch.from_numpy(rng.integers(-8, 8, (tokens, columns), dtype=np.int16)).bfloat16() / 8
    result = projection_probe.project(codes, x.view(torch.uint16).numpy(), 128, columns, tokens)
    # These dyadic inputs have exact FP32 products and sums. Float64 is an
    # independent oracle, followed by the same final BF16 output conversion.
    expected = (x.double() @ torch.from_numpy(codes).double().T).bfloat16()
    assert torch.equal(torch.from_numpy(result).view(torch.bfloat16), expected)


@pytest.mark.parametrize('rows,columns,boundaries', [(1024,2048,[0,512,1024]),
    (1024,5120,[0,512,1024]), (9216,512,[0,4096,4608,8704,9216])])
@pytest.mark.parametrize('tokens', [4,8,16,32,33])
@pytest.mark.parametrize('split', [False,True])
def test_fused_domains_preserve_independent_channel_inputs(projection_probe, rows, columns, boundaries, tokens, split):
    rng = np.random.default_rng(171)
    codes = rng.integers(-128,128,(rows,columns),dtype=np.int8)
    x = torch.from_numpy(rng.integers(-8,8,(tokens,columns),dtype=np.int16)).bfloat16()/8
    result = projection_probe.project(codes,x.view(torch.uint16).numpy(),rows,columns,tokens,True,split)
    scales = torch.empty(rows,dtype=torch.float64)
    for domain,(lo,hi) in enumerate(zip(boundaries,boundaries[1:])):
        scales[lo:hi]=.5*(2**domain)
    expected = ((x.double()@torch.from_numpy(codes).double().T)*scales).bfloat16()
    assert torch.equal(torch.from_numpy(result).view(torch.bfloat16),expected)


@pytest.mark.parametrize("equal_domains", [False, True])
@pytest.mark.parametrize("tokens", [32, 129])
def test_raw_int8_reuses_only_identical_input_scale_domains(projection_probe, equal_domains, tokens):
    rng = np.random.default_rng(192)
    rows, columns = 9216, 5120
    codes = rng.integers(-128, 128, (rows, columns), dtype=np.int8)
    x = torch.from_numpy(rng.normal(0.0, 0.125, (tokens, columns))).bfloat16()
    shared, baseline, prepared = projection_probe.project_input_scale_domains(
        codes, x.view(torch.uint16).numpy(), equal_domains, False)
    assert shared == equal_domains
    np.testing.assert_array_equal(prepared, baseline)


@pytest.mark.parametrize("equal_domains", [False, True])
@pytest.mark.parametrize("rows,columns", [(12288, 2048), (16384, 5120)])
def test_a16_gdn_uses_identical_prepared_input_planes(projection_probe, equal_domains, rows, columns):
    rng = np.random.default_rng(173)
    codes = rng.integers(-128, 128, (rows, columns), dtype=np.int8)
    x = torch.from_numpy(rng.normal(0.0, 0.125, (8, columns))).bfloat16()
    shared, baseline, prepared = projection_probe.project_input_scale_domains(
        codes, x.view(torch.uint16).numpy(), equal_domains, True)
    assert shared == equal_domains
    np.testing.assert_array_equal(prepared, baseline)


def test_packed_a8_residual_keeps_wide_mma_rounding(projection_probe):
    from shifter.weights.adapters.sq.prepare import interleave_sq2_panel

    rng = np.random.default_rng(418)
    rows, columns = 5120, 17408
    packed = rng.integers(0, 256, rows * columns * 10 // 32, dtype=np.uint8)
    x = torch.from_numpy(rng.normal(0.0, 0.4, (5, columns))).bfloat16()
    scales = torch.from_numpy(rng.uniform(0.001, 0.2, rows)).bfloat16().view(torch.uint16).numpy()
    x = x.view(torch.uint16).numpy()
    # Near cancellation exposes a difference between fused and separately rounded adds.
    zero = np.zeros((5, rows), dtype=np.uint16)
    projection = projection_probe.packed_a8_residual(packed, x, zero, scales)
    residual = (-torch.from_numpy(projection).view(torch.bfloat16)).view(torch.uint16).numpy()
    wide = projection_probe.packed_a8_residual(packed, x, residual, scales)
    panels = packed.reshape(rows // 128, -1)
    interleaved = np.frombuffer(b''.join(interleave_sq2_panel(panel, columns) for panel in panels), np.uint8)
    for codes, tiled in ((packed, False), (interleaved, True)):
        for tokens in (2, 3, 4):
            narrow = projection_probe.packed_a8_residual(codes, x[:tokens], residual[:tokens], scales, tiled)
            np.testing.assert_array_equal(narrow, wide[:tokens])


def test_packed_balanced_a16_projection(projection_probe):
    from shifter.weights.adapters.sq.prepare import interleave_sq2_panel

    rng = np.random.default_rng(761)
    rows, columns = 128, 5120
    blocks = rng.integers(0, 256, (rows, columns // 32, 10), dtype=np.uint8)
    packed = blocks.ravel()
    signs = torch.tensor([1, -1, 1, -1, 1])
    x = torch.zeros((len(signs), columns), dtype=torch.bfloat16)
    x[:, :512] = signs[:, None]
    scales = torch.from_numpy(rng.uniform(0.01, 0.25, rows)).bfloat16()
    base = ((blocks[:, 0, 0] & 3) ^ 2).astype(np.int32) - 2
    state = (blocks[:, 0, 8] & 3).astype(np.int32)
    weights = (2 * base + (state & 1)) << (state >> 1)
    center = torch.tensor(512 * 0.04419417382415922, dtype=torch.bfloat16).float()
    expected = (signs[:, None] *
                (torch.from_numpy(weights).float() * center * scales.float())).bfloat16()
    for codes, interleaved in (
        (packed, False),
        (np.frombuffer(interleave_sq2_panel(packed, columns), np.uint8), True),
    ):
        result = projection_probe.packed_a8_residual(
            codes, x.view(torch.uint16).numpy(), np.zeros((len(signs), rows), np.uint16),
            scales.view(torch.uint16).numpy(), interleaved, False)
        assert torch.equal(torch.from_numpy(result).view(torch.bfloat16), expected)



@pytest.mark.parametrize('tokens', [1, 3])
def test_h512_layout_specializations_honor_bf16_limit(projection_probe, tokens):
    rng = np.random.default_rng(88)
    codes = rng.integers(-20, 21, (128, 1536), dtype=np.int8)
    codes[:, -256:] = codes[:, -512:-256]
    values = torch.from_numpy(rng.normal(size=(tokens, 1280)).astype(np.float32)).bfloat16()
    values = values.view(torch.uint16).numpy()
    actual, expected = projection_probe.padded_h512_projection(codes, values, False)
    np.testing.assert_array_equal(actual, expected)
    integer, _ = projection_probe.padded_h512_projection(codes, values, True)
    assert not np.array_equal(integer, expected)
