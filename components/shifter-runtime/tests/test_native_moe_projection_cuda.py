"""Grouped expert tiles preserve protected integer products and channel domains."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig
import pytest

torch=pytest.importorskip('torch')
native=pytest.importorskip('shifter._cuda')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')

@pytest.fixture(scope='module')
def probe(tmp_path_factory, quant_cuda_include, native_platform_include):
    if not native.device_capabilities(0)['compatible']:
        pytest.skip('compatible native build required')
    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME is None:
        pytest.skip('CUDA compiler required')
    root=Path(__file__).resolve().parents[1]
    library=Path(native.__file__).parent
    output=tmp_path_factory.mktemp('moe-projection')/('_moe_projection_probe'+sysconfig.get_config_var('EXT_SUFFIX'))
    includes=subprocess.check_output([sys.executable,'-m','pybind11','--includes'],text=True).split()
    major, minor = torch.cuda.get_device_capability(0)
    targets = native.device_capabilities(0)['compiled_architecture'].split(';')
    architecture = f'{major}{minor}'
    if any(target.split('-')[0] == architecture + 'a' for target in targets):
        architecture += 'a'
    subprocess.run([str(Path(CUDA_HOME)/'bin/nvcc'),'-O3','-std=c++20',f'-arch=sm_{architecture}','-shared','-Xcompiler=-fPIC',
        native_platform_include,'-I'+str(root/'src'),quant_cuda_include,*includes,str(root/'tests/native/moe_projection_probe.cu'),
        '-L'+str(library),'-lshifter_native_core','-lshifter_native_ops','-Xlinker=-rpath,'+str(library),'-o',str(output)],check=True,capture_output=True,text=True)
    spec=importlib.util.spec_from_file_location('_moe_projection_probe',output)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result

@pytest.mark.parametrize('tokens',[1,3,4,8,32])
@pytest.mark.parametrize('protected',[0,32])
def test_expert_gate_tiles_keep_codes_scales_and_outliers(probe,tokens,protected):
    torch.manual_seed(29)
    k,n,experts=2048,1024,16
    data={name:torch.randint(0,256,shape,device='cuda',dtype=torch.uint8) for name,shape in
          [('q',(experts,n*k//2)),('r',(experts,n*k//32)),('sq',(n*k,))]}
    data.update(co=torch.full((experts,n//128,128+k),2**-10,device='cuda',dtype=torch.bfloat16),
        sco=torch.full((n//128,128+k),2**-10,device='cuda',dtype=torch.bfloat16),
        x=torch.randint(-127,128,(tokens*10,k),device='cuda',dtype=torch.int8),
        scales=torch.full((tokens*10,),2**-8,device='cuda'),
        counts=torch.full((tokens*10,),protected,device='cuda',dtype=torch.int32),
        columns=torch.arange(32,device='cuda',dtype=torch.int32).repeat(tokens*10,1)*(k//32),
        values=torch.randn(tokens*10,32,device='cuda')*2,
        ids=torch.randint(0,experts,(tokens,8),device='cuda',dtype=torch.int32),
        act=torch.full((tokens,9,512),float('nan'),device='cuda'))
    # Independent output-channel scales include boundaries between 128-row blocks.
    data['co'][:,:,:128]*=torch.linspace(.5,1.5,128,device='cuda').bfloat16()
    data['sco'][:,:128]*=torch.linspace(.5,1.5,128,device='cuda').bfloat16()
    if 3 <= tokens <= 8:
        data['ids'][:min(tokens, 4)] = torch.arange(8, device='cuda', dtype=torch.int32)
    pointers={name:value.data_ptr() for name,value in data.items()}
    probe.run(False,pointers,tokens,torch.cuda.current_stream().cuda_stream)
    expected=data['act'].clone()
    data['act'].fill_(float('nan'))
    probe.run(True,pointers,tokens,torch.cuda.current_stream().cuda_stream)
    assert torch.isfinite(data['act']).all()
    assert torch.equal(data['act'],expected)
    if 3 <= tokens <= 8:
        data['groups'] = torch.empty(tokens * 9 * 4, device='cuda', dtype=torch.int32)
        pointers['groups'] = data['groups'].data_ptr()
        data['act'].fill_(float('nan'))
        probe.run(2, pointers, tokens, torch.cuda.current_stream().cuda_stream)
        assert torch.equal(data['act'], expected)


@pytest.mark.parametrize('bits', [5, 6])
@pytest.mark.parametrize('tokens', [3, 4, 8])
def test_grouped_expert_down_preserves_ordered_reduction(probe, bits, tokens):
    torch.manual_seed(173)
    experts, n, k = 16, 2048, 512
    dtype = torch.bfloat16
    device = 'cuda'
    routes = torch.rand(tokens, experts, device=device).argsort(dim=1)[:, :8].int().contiguous()
    routes[1:min(tokens, 4)].copy_(routes[0].clone().expand(min(tokens, 4) - 1, -1))
    counts = torch.arange(tokens * 9, device=device, dtype=torch.int32) % 33
    residual = torch.randn(tokens, n, device=device, dtype=dtype)
    data = dict(
        q=torch.randint(0, 256, (experts, n*k*bits//8), device=device, dtype=torch.uint8),
        r=torch.randint(0, 256, (experts, n*k//32), device=device, dtype=torch.uint8),
        sq=torch.randint(0, 256, (n*k,), device=device, dtype=torch.uint8),
        co=torch.rand(experts, n//128, 128+k, device=device, dtype=dtype) / 32,
        sco=torch.rand(n//128, 128+k, device=device, dtype=dtype) / 32,
        x=torch.randint(-127, 128, (tokens*9, k), device=device, dtype=torch.int8),
        scales=torch.rand(tokens*9, device=device) / 256,
        counts=counts,
        columns=torch.arange(32, device=device, dtype=torch.int32).repeat(tokens*9, 1) * (k//32),
        values=torch.randn(tokens*9, 32, device=device),
        ids=routes,
        weights=torch.rand(tokens, 8, device=device).softmax(dim=1),
        beta=torch.rand(tokens, device=device),
        groups=torch.empty(tokens*9*4, device=device, dtype=torch.int32),
        partial=torch.empty(tokens*9, n, device=device),
        out=residual.clone(),
    )
    pointers = {name: value.data_ptr() for name, value in data.items()}
    stream = torch.cuda.current_stream().cuda_stream
    probe.down(False, bits, pointers, tokens, stream)
    expected = data['out'].clone()
    data['out'].copy_(residual)
    probe.down(True, bits, pointers, tokens, stream)
    assert torch.equal(data['out'].view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("tile_tokens", [32, 64])
def test_grouped_prefill_reads_tiled_expert_codes_and_states(probe, tile_tokens):
    torch.manual_seed(161)
    device, tokens, rows, columns = "cuda", 23, 128, 512
    data = dict(
        q=torch.randint(0, 256, (rows * columns * 5 // 8,), device=device, dtype=torch.uint8),
        r=torch.randint(0, 256, (rows * columns // 32,), device=device, dtype=torch.uint8),
        co=torch.rand(rows + columns, device=device).bfloat16() / 32,
        x=torch.randint(-127, 128, (tokens, columns), device=device, dtype=torch.int8),
        scales=torch.rand(tokens, device=device) / 256,
        counts=torch.zeros(tokens, device=device, dtype=torch.int32),
        offsets=torch.tensor([0, tokens], device=device, dtype=torch.int32),
        job=torch.zeros(1, device=device, dtype=torch.int32),
        info=torch.tensor([1, 0, 0], device=device, dtype=torch.int32),
        out=torch.full((tokens, 2048), float("nan"), device=device, dtype=torch.bfloat16),
    )
    pointers = {name: value.data_ptr() for name, value in data.items()}
    stream = torch.cuda.current_stream().cuda_stream
    probe.prefill_down(tile_tokens, False, pointers, tokens, stream)
    expected = data["out"][:, :rows].clone()
    assert torch.isfinite(expected).all()
    data["out"].fill_(float("nan"))
    probe.prefill_down(tile_tokens, True, pointers, tokens, stream)
    assert torch.equal(data["out"][:, :rows], expected)


@pytest.mark.parametrize("width", [512, 2048])
def test_expert_rotation_matches_warp_butterflies(probe, width):
    torch.manual_seed(131)
    inputs = torch.randn(7, width, device="cuda")
    signs = (torch.randint(2, (width,), device="cuda") * 2 - 1).bfloat16()
    reference, tiled = torch.empty_like(inputs), torch.empty_like(inputs)
    probe.rotation(inputs.data_ptr(), signs.data_ptr(), reference.data_ptr(), tiled.data_ptr(),
                   width, inputs.shape[0], torch.cuda.current_stream().cuda_stream)
    assert torch.equal(reference.view(torch.int32), tiled.view(torch.int32))


def test_flat_channel_a16_keeps_gate_and_down_results_bit_exact(probe):
    torch.manual_seed(47)
    device = 'cuda'
    data = {
        'ids': torch.arange(8, device=device, dtype=torch.int32) % 4,
        'coefficients': torch.rand(9, device=device),
        'gate_input': torch.randn((2, 2048), device=device),
        'down_input': torch.randn((9, 512), device=device),
    }
    for name, rows, columns in [('gate', 1024, 2048), ('down', 2048, 512)]:
        data[name + '_codes'] = torch.randint(
            -128, 128, (4, rows, columns), dtype=torch.int8, device=device)
        data[name + '_scales'] = torch.rand(
            (4, rows // 128, 128 + columns), dtype=torch.bfloat16, device=device) * 0.125
    stream = torch.cuda.current_stream().cuda_stream
    results = []
    for specialized in (False, True):
        gate = torch.empty((9, 512), device=device)
        down = torch.empty(2048, device=device)
        pointers = dict(data, gate_output=gate, down_output=down)
        probe.raw_a16(specialized, {key: value.data_ptr() for key, value in pointers.items()}, stream)
        results.append((gate, down))
    for generic, specialized in zip(*results):
        assert torch.equal(generic.view(torch.int32), specialized.view(torch.int32))
