"""Qwen4 MoE on an AMD GPU through HIP: the CUDA recipe with the native program compiled for HIP.

A profile selects it with ``recipe: shifter/qwen4_moe/hip``.

Two options of ``kernel_bindings`` belong to this recipe:

- ``submission``: ``aql`` writes the launches to HSA queues of our own where the platform has them (otherwise HIP submits and the log
  says why), ``hip`` always uses HIP, ``auto`` takes our queues where the narrow pass runs. One choice for the whole process, made
  by the first model loaded; the environment variable SHIFTER_HIP_SUBMISSION goes first.
- ``narrow_pass``: ``auto`` runs steps and windows of up to 8 rows on the kernels of kernels/hip/pass, ``disabled`` on the general ones.
"""
from dataclasses import replace
import logging

from shifter.recipes.drafting import RoundCost
from shifter.recipes.types.native_runtime import native_module

from .cuda import Qwen4MoeRecipe

logger = logging.getLogger(__name__)
SUBMISSION = {'aql': 'direct AQL packets', 'hip': 'standard HIP'}
# Steps and windows of up to 8 rows run on the kernels of kernels/hip/pass, which need these settings. A profile whose dev_overrides name
# narrow_pass sets everything itself, and INT8 decoding has no pass. With row_exact the greedy text is the same without a drafter, with DFlash2 and
# with the model's own draft layer (MTP): tools/check_hip_rounds.py.
# Its INT8 products take one activation scale a row and sum in INT32, as the other kernels do (pass_row_scales: 1 linear attention, 2 attention,
# 4 experts; 0 is the experiment's scale per 128 columns, for comparisons).
# How many rows a window has is the shared policy's choice (recipes/proposals.py); the card makes it by the same rule for a pass that is queued ahead.
NARROW_PASS = {'narrow_pass': 2, 'row_exact': 1, 'pass_row_scales': 7, 'dflash2_chained': 1}
VERIFY_MS = {1: 6.0, 2: 6.8, 3: 7.3, 4: 8.0, 5: 8.9, 6: 9.4, 7: 10.0, 8: 10.3}      # a verified and committed round of so many rows
DRAFT_MS = 1.1


class Qwen4MoeHipRecipe(Qwen4MoeRecipe):
    id = 'shifter/qwen4_moe/hip'
    runtime_type = 'hip'
    priority = 70
    supplied_rows = 8       # a row's scores are the one-token step's, bit for bit, in windows of up to 8 rows
    # The narrow pass takes whole windows of one or several sequences, up to this many rows. Measured with SQ3_K_XL on the R9700, 2026-12-28:
    # a verified and committed round of so many rows, and what each sequence adds to it with its draft.
    pass_rows = 8
    verify_ms = VERIFY_MS
    draft_ms = {'dflash2': DRAFT_MS}
    # Passes of 1 to 16 sequences there, in groups of 16 rows, 2026-12-29. Only the ratios count.
    round_costs = {'dflash2': RoundCost(pass_ms=5.7, sequence_ms=0.48, row_ms=0.53, pass_rows=16, draft_ms=1.35, draft_sequence_ms=0.38),
                   'mtp': RoundCost(pass_ms=5.0, sequence_ms=0.15, row_ms=0.95, pass_rows=16, step_ms=0.5, step_sequence_ms=0.05)}
    kernel_options = {**Qwen4MoeRecipe.kernel_options, 'submission': ('auto', 'aql', 'hip'), 'narrow_pass': ('auto', 'disabled')}

    draft_head_bits = (6, 8)            # the output head in bit planes (split_head), which the 2-bit proxy and the refinement read

    def prompt_chunk(self, overrides):
        # With narrow_pass 2 the mixers and the experts take 8,192 tokens at once: an expert then expands its weights for twice the tokens.
        return 8192 if overrides.get('narrow_pass', 0) > 1 else super().prompt_chunk(overrides)

    def resolve(self, context):
        profile = context.profile
        kernels = profile.get('kernel_bindings', {})
        dev = profile.get('dev_overrides', {})
        precision = profile.get('precision', {})
        if (kernels.get('narrow_pass', 'auto') == 'auto' and 'narrow_pass' not in dev
                and precision.get('decode', precision.get('activations')) not in ('a8', 'int8')):
            context = replace(context, profile={**profile, 'dev_overrides': {**NARROW_PASS, **dev}})
        plan = super().resolve(context)
        # Only the profile's own overrides are pinned against automatic tuning, not these defaults.
        return self._one_window(replace(plan, configuration={
            **plan.configuration, 'submission': kernels.get('submission', 'auto'),
            **({'pass_rows': self.pass_rows} if plan.configuration['narrow_pass'] else {}),
            'tuning_pins': tuple(name for name in plan.configuration['tuning_pins'] if name in dev or name not in NARROW_PASS)}))

    @staticmethod
    def _one_window(plan):
        """An automatic chunk of 8,192 tokens only where attention takes it in windows (prefills_in_windows, config.h): INT8 activations,
        cache and index, and no layer split. With its KV in RAM a chunk is cut to one window anyway."""
        c = plan.configuration
        windows = (c['prefill_arithmetic'] == 'protected-a8' and 'bf16' not in (c['kv_dtype'], c['indexer_dtype'])
                   and not c['owned_layers'] and c['kv_placement'] != 'streamed')
        if windows or not c['auto_prefill'] or c['batch_size'] <= 4096:
            return plan
        return replace(plan, configuration={**c, 'batch_size': 4096})

    def _size_options(self, configuration):
        return {'narrow_pass': configuration['narrow_pass'], 'a8_prefill': configuration['prefill_arithmetic'] == 'protected-a8',
                'index_format': configuration['indexer_dtype']}

    @staticmethod
    def own_queues(configuration):
        # On 'auto' only with the narrow pass: without it, windows of 8 took longer on our queues.
        asked = configuration['submission']
        return asked == 'aql' or asked == 'auto' and bool(configuration['narrow_pass'])

    def prepare(self, plan, budget=None):
        wanted = self.own_queues(plan.configuration)
        used = native_module(self.runtime_type).select_submission(wanted)
        note = f"HIP submission: {SUBMISSION[used]}" + (" (direct AQL is not available)" if wanted and used == 'hip' else "")
        logger.log(logging.WARNING if wanted and used == 'hip' else logging.DEBUG, "%s", note)
        return super().prepare(replace(plan, configuration={**plan.configuration, 'submission_used': used}), budget)


RECIPE = Qwen4MoeHipRecipe()
