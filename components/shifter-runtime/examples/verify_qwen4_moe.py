"""Check Qwen4 MoE text inference through the native CUDA recipe."""

import argparse
import sys
from pathlib import Path

import numpy as np

from shifter.recipes.contracts import ExecutionBatch, RecipeContext
from shifter.recipes.resolution import resolve_recipe
from shifter.weights.inspection import inspect_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact', type=Path)
    parser.add_argument('--prefill', type=int, nargs='*', default=[])
    parser.add_argument('--chunk', type=int, default=512)
    parser.add_argument('--decode', type=int, default=48)
    parser.add_argument('--cuda-graphs', action='store_true')
    parser.add_argument('--prefill-arithmetic', choices=('a16', 'a8'), default='a16')
    parser.add_argument('--decode-arithmetic', choices=('a16', 'a8'), default='a16')
    args = parser.parse_args()
    artifact = args.artifact.resolve()
    profile = {'cuda_graphs': args.cuda_graphs, 'scheduling': {'prefill_chunk_size': args.chunk},
               'precision': {'prefill': args.prefill_arithmetic, 'decode': args.decode_arithmetic}}
    plan = resolve_recipe(RecipeContext(inspect_artifact(artifact), profile, artifact))
    owner = plan.recipe.prepare(plan)
    try:
        execution = owner.bind('default')

        def run(ids, start, all_rows=False, scores=True, greedy=False):
            count = len(ids)
            outputs = np.full(count, all_rows)
            if scores:
                outputs[-1] = True
            batch = ExecutionBatch(np.asarray(ids), np.arange(start, start + count),
                                   np.zeros(count, dtype=np.int32), outputs,
                                   request_argmax=greedy, return_scores=not greedy)
            result = execution.execute_batch(batch)
            if scores and not greedy and not np.isfinite(result.scores).all():
                raise RuntimeError('Qwen4 returned non-finite scores')
            return result

        def check(prompt, expected, *, chat=False):
            if chat:
                ids = owner.processor.encode(
                    '', messages=[{'role': 'user', 'content': prompt}], options={'enable_thinking': False})
            else:
                ids = owner.processor.encode(prompt)
            def complete(logits):
                tokens = []
                for position in range(len(ids), len(ids) + (8 if chat else 1)):
                    token = int(logits.argmax())
                    if owner.processor.is_eos(token):
                        break
                    tokens.append(token)
                    if chat:
                        logits = run([token], position).scores[-1]
                return owner.processor.decode(tokens).strip()

            [slot] = execution.resources.reserve(1)
            try:
                scores = run(ids, 0, all_rows=True).scores
                batch = scores.argmax(axis=1)
                answer = complete(scores[-1])
            finally:
                execution.resources.release([slot])
            [slot] = execution.resources.reserve(1)
            try:
                incremental = []
                for i, token in enumerate(ids):
                    scores = run([token], i).scores[-1]
                    incremental.append(int(scores.argmax()))
                incremental_answer = complete(scores)
            finally:
                execution.resources.release([slot])
            agrees = np.count_nonzero(batch == incremental)
            print(f'{prompt!r} → {answer!r}, top-1 parity {agrees}/{len(ids)}', flush=True)
            if answer != expected or incremental_answer != expected or batch[-1] != incremental[-1]:
                raise RuntimeError('Qwen4 completion or final next-token parity check failed')

        check('The capital of France is', 'Paris')
        check('What is the capital of Japan? Answer with just the city name.', 'Tokyo', chat=True)

        if args.prefill:
            phrase = 'The sample records the altitude and rainfall for each day. '
            tokens = owner.processor.encode(phrase * max(args.prefill))[:max(args.prefill)]
            for length in args.prefill:
                [slot] = execution.resources.reserve(1)
                try:
                    seconds = 0.0
                    for offset in range(0, length, args.chunk):
                        end = min(offset + args.chunk, length)
                        out = run(tokens[offset:end], offset, scores=end == length)
                        seconds += out.native_seconds
                    print(f'prefill {length:5d} tokens {length / seconds:,.1f} tok/s', flush=True)
                    if args.decode and length == args.prefill[0]:
                        seconds = 0.0
                        token = int(out.scores.argmax())
                        for position in range(length, length + args.decode):
                            result = run([token], position, greedy=True)
                            seconds += result.native_seconds
                            [token] = result.greedy_tokens
                        print(f'decode {args.decode:5d} tokens {args.decode / seconds:,.1f} tok/s', flush=True)
                finally:
                    execution.resources.release([slot])

        if {'torch', 'transformers'} & sys.modules.keys():
            raise RuntimeError('unexpected dependency imported during Qwen4 inference')
    finally:
        owner.close()


if __name__ == '__main__':
    main()
