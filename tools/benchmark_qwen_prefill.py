import argparse
import ctypes
import ctypes.util
from contextlib import contextmanager
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import shifter

p=argparse.ArgumentParser()
p.add_argument("--build", help="Native extension build directory when using a source checkout")
p.add_argument("--model",type=Path,default=Path("models/Qwen4-35B-A3B-SQ4_K_S-dev"))
p.add_argument("--qwen35",action="store_true")
p.add_argument("--short",type=int,default=7680)
p.add_argument("--long",type=int,default=0)
p.add_argument("--chunks",type=int,nargs="+",default=[1024,4096])
p.add_argument("--short-repeats",type=int,default=3)
p.add_argument("--long-chunk",type=int,default=1024)
p.add_argument("--trace",choices=["short","long"])
p.add_argument("--parity",type=Path)
p.add_argument("--kv", choices=["auto","bf16","int8-protected"], default="auto")
p.add_argument("--decode-tokens",type=int,default=0,help="Time teacher-forced ordinary decode after each measured prefill")
p.add_argument("--capacity",type=int,help="Explicit engine context for matched decode tests")
p.add_argument("--decode-scores",type=Path,help="Save a teacher-forced decode logit vector after each timed run")
p.add_argument("--decode-precision", choices=["a16","a8"], default="a16", help="Qwen4 projection activation precision during ordinary decode")
p.add_argument("--indexer", choices=["auto","bf16","int8-protected"], default="auto")
args=p.parse_args()
if args.build:
    shifter.__path__.append(args.build)
from shifter.recipes.contracts import ExecutionBatch, RecipeContext
from shifter.recipes.resolution import resolve_recipe
from shifter.weights.inspection import inspect_artifact

context=262144 if args.long > 65536 else max(8192, args.short+args.decode_tokens+9, args.long+args.decode_tokens+9)
context=args.capacity or context
decode_scores=[]
profile = dict(cuda_graphs=True, context_size=context, kv_cache={'dtype':args.kv},
               scheduling={'max_sequences':1,'prefill_chunk_size':max(args.chunks+[args.long_chunk])},
               speculative={'method':'none'})
if not args.qwen35:
    profile["precision"]={"prefill":"a8","decode":args.decode_precision,"indexer":args.indexer}
model = args.model.resolve()
plan=resolve_recipe(RecipeContext(inspect_artifact(model),profile,model))
owner=plan.recipe.prepare(plan)
execution=owner.bind('default')
tokenizer=owner.processor
cuda=ctypes.CDLL(ctypes.util.find_library("cudart") or "/usr/local/cuda/lib64/libcudart.so")
if args.trace:
    try:
        nvtx=ctypes.CDLL("libnvToolsExt.so.1")
    except OSError:
        from importlib.resources import files
        nvtx=ctypes.CDLL(str(files("nvidia.nvtx.lib") / "libnvToolsExt.so.1"))
    nvtx.nvtxRangePushA.argtypes=[ctypes.c_char_p]
assert cuda.cudaDeviceSynchronize()==0
text='A biologist visited the fjord and took measurements of salinity. The next morning her colleague met local fishermen and reviewed the sampling plan. '
wanted=max(args.short,args.long)
ids=np.asarray(tokenizer.encode(text*(wanted//24+100))[:wanted],dtype=np.int32)
assert len(ids)==wanted
np_results=[]
print("production recipe",plan.recipe.id,"context",context,flush=True)

@contextmanager
def measured_range(label,enabled):
    if enabled:
        nvtx.nvtxRangePushA(label.encode())
    try:
        yield
    finally:
        if enabled:
            nvtx.nvtxRangePop()

def run(n,chunk,trace=None,decode=False):
    [slot]=execution.resources.reserve(1)
    started=perf_counter()
    try:
        for off in range(0,n,chunk):
            last=min(off+chunk,n)
            window="early" if off<2048 else "late"
            flags=np.zeros(last-off,dtype=bool)
            flags[-1]=last==n
            if trace=="long" and off==max(0,(n//chunk-4)*chunk):
                assert cuda.cudaProfilerStart()==0
            take_trace=trace=="short" or trace=="long" and off>=max(0,(n//chunk-4)*chunk)
            with measured_range("matched.prefill."+window, take_trace):
                out=execution.execute_batch(ExecutionBatch(ids[off:last],np.arange(off,last),
                    np.full(last-off,slot,dtype=np.int32),flags,request_argmax=False,return_scores=True))
            if n>32768 and (last%32768==0 or last==n):
                print("long progress",chunk,last,n,perf_counter()-started,flush=True)
        assert cuda.cudaDeviceSynchronize()==0
        elapsed=perf_counter()-started
        scores=np.asarray(out.scores)
        if args.qwen35 and not scores.size:
            return elapsed,None,np.empty(0)
        logits=scores.reshape(-1,scores.shape[-1])[-1].copy()
        assert np.isfinite(logits).all()
        if decode and args.decode_tokens:
            for j in range(args.decode_tokens+8):
                if j==8:
                    assert cuda.cudaDeviceSynchronize()==0
                    if trace=="long": nvtx.nvtxRangePushA(b"matched.decode.measurement")
                    decode_start=perf_counter()
                execution.execute_batch(ExecutionBatch(ids[j%len(ids):j%len(ids)+1],np.asarray([n+j]),
                    np.asarray([slot],dtype=np.int32),np.ones(1,dtype=bool),
                    request_argmax=True,return_scores=False))
            assert cuda.cudaDeviceSynchronize()==0
            duration=perf_counter()-decode_start
            if trace=="long": nvtx.nvtxRangePop()
            print("ordinary decode",args.kv,"context",n,"tokens",args.decode_tokens,"tok/s",args.decode_tokens/duration,flush=True)
            if args.decode_scores:
                position=n+args.decode_tokens+8
                result=execution.execute_batch(ExecutionBatch(ids[:1],np.asarray([position]),np.asarray([slot]),
                    np.ones(1,dtype=bool),request_argmax=False,return_scores=True))
                decode_scores.append(np.asarray(result.scores).reshape(-1,logits.size)[-1].copy())
        return elapsed,int(logits.argmax()),logits
    finally:
        execution.resources.release([slot])

try:
    print("short token hash",hashlib.sha256(ids[:args.short].tobytes()).hexdigest(),flush=True)
    for chunk in args.chunks:
        run(args.short,chunk)
        times=[]
        for _ in range(args.short_repeats):
            sec,token,logit=run(args.short,chunk,decode=True)
            np_results.append(logit)
            times.append(sec)
        print("short",args.short,"chunk",chunk,"seconds",times,"tok/s",args.short/median(times),"argmax",token,flush=True)
    if args.trace=="short":
        assert cuda.cudaProfilerStart()==0
        sec,token,logit=run(args.short,args.chunks[0],"short")
        assert cuda.cudaProfilerStop()==0
        print("short trace",sec,"tok/s",args.short/sec,flush=True)
    if args.long:
        print("long token hash",hashlib.sha256(ids[:args.long].tobytes()).hexdigest(),flush=True)
        sec,token,logit=run(args.long,args.long_chunk,"long" if args.trace=="long" else None,decode=True)
        if args.trace=="long":
            assert cuda.cudaProfilerStop()==0
        np_results.append(logit)
        print("long",args.long,"chunk",args.long_chunk,"seconds",sec,"tok/s",args.long/sec,"argmax",token,flush=True)
    if args.decode_scores: np.save(args.decode_scores,np.stack(decode_scores))
    if args.parity:
        np.save(args.parity,np.stack(np_results))
finally:
    owner.close()
