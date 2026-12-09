"""Thin adapter from a resolved engine plan to the compiled native recipe."""


import logging

from shifter.configuration.verifier import A4_VERIFIER_MIN_COLUMNS, a4_verification_enabled
from shifter.kernels.cuda import prepared_projection_bindings
from shifter.startup import startup_byte_progress, startup_progress

logger = logging.getLogger(__name__)


def prepare_program(plan, prepared_path, *, proposal_path=None, three_product_clipping=(),
                    source_gguf="", direct_sq=None, write_sq=None, load_label="Loading model weights"):
    from shifter import _cuda
    from shifter.weights.adapters.native_artifact.reader import Artifact

    # Generated proposal heads use the Quant library encoding.
    needs_library = proposal_path is not None
    if not needs_library:
        with Artifact(prepared_path) as artifact:
            needs_library = any(getattr(obj, 'format', '').startswith('shq_') for obj in artifact.objects)
    if needs_library:
        from shifter.weights.adapters.native_artifact.library import initialize_native
        initialize_native(_cuda)

    c = plan.configuration
    options = _cuda.RecipeOptions()
    for name, value in {
        'architecture': plan.architecture,
        # Served profiles prepare within the engine's budget, with the placement it tries.
        'serving_resources': c.get('memory_budget') is not None,
        'expert_placement': c.get('expert_placement', 'auto'),
        'device': c['device'], 'context': c['context_size'], 'chunk': c['batch_size'],
        'capacity': c['capacity'], 'output_capacity': c['output_capacity'],
        'graphs': c['cuda_graphs'], 'protected_a8': c['protected_a8'],
        'mtp_depth': c.get('mtp_depth', 0), 'optimized_proposal': c.get('mtp_optimized', False),
        'int8_hadamard_kv': c['kv_dtype'] in ('int8', 'int8-protected'),
        'protect_int8_query': c['kv_dtype'] == 'int8-protected',
        'regions': c['region_bindings'], 'kernels': c['kernel_bindings'],
        'shi_execution': c['shi_execution'],
    }.items():
        setattr(options, name, value)
    if options.serving_resources:
        options.budget = c['memory_budget']
        options.placements = c.get('placements', {})
    for name, value in c.get('activation_controls', {}).items():
        setattr(options, name, value)
    if c.get('signed_product_operands'):
        options.signed_product_operands = c['signed_product_operands']
    if c.get('projection_activation_limits'):
        options.projection_activation_limits = c['projection_activation_limits']
    if three_product_clipping:
        options.three_product_clipping = list(three_product_clipping)
    options.signed_product_a4_prefill = c.get("signed_products_mode") == "a4"
    if a4_verification_enabled(c) and (c.get("signed_product_operands") or three_product_clipping):
        options.verifier_a4_min_columns = A4_VERIFIER_MIN_COLUMNS
    report_bytes = startup_byte_progress(load_label)
    progress = None
    if report_bytes is not None:
        def progress(current, total):
            if not total:
                startup_progress("Initializing GPU runtime")
            elif write_sq is None:
                report_bytes(current, total)

    activity = "Loading weights and building cache" if write_sq is not None else load_label
    startup_progress(activity)
    program = _cuda.prepare_recipe(str(prepared_path), options, str(proposal_path or ""),
                                   str(source_gguf), direct_sq or {}, write_sq, progress)
    prepared = program.memory()
    regions = dict(program.component_bindings())
    for role, expected in c['region_bindings'].items():
        if (effective := regions.get(role)) != expected:
            logger.warning("CUDA region %s resolved to %s but preparation selected %s",
                           role, expected, effective or "no binding")
    logger.debug("Prepared CUDA regions %s", regions)
    logger.debug("Prepared CUDA kernel selections %s", dict(program.kernel_bindings()))
    selected = prepared_projection_bindings(program)
    for role, decision in selected.items():
        if decision['requested'] and decision['source'] != 'user specification':
            effective = decision.get("binding", decision.get("bindings"))
            logger.warning("CUDA kernel %s requested %s but preparation selected %s. %s",
                           role, decision["requested"], effective or "no binding", decision["reason"])
        else:
            logger.debug('Prepared CUDA binding %s: %s', role, decision)
    if prepared.get("packed_tiling_budget_limited") and (
        prepared.get("packed_tiling_automatic") or selected["packed_weights"]["requested"]
    ):
        logger.warning("GPU memory limited packed-weight tiling; affected weights use row-major layouts")
    if prepared.get("graph_oom_fallbacks"):
        logger.warning("CUDA graph allocation failed during preparation; affected shapes run without graphs")
    for role, decision in c.get('projection_activation_limit_deviations', {}).items():
        logger.warning("Activation limit for %s requested %s but GGUF allows %s. %s",
                       role, decision["requested"], ", ".join(decision["effective"]), decision["reason"])
    _report_activations(program, c, prepared)
    if minimum := prepared['verifier_a4_min_columns']:
        logger.debug(
            'SHI target verification uses A4 at %d or more columns for eligible bindings '
            '(%d signed-product slices, %d static 3P gate/up and %d static 3P down); A8 below',
            minimum, prepared['signed_product_slices'], prepared['shi4_verifier_a4_gate_up'],
            prepared['shi4_verifier_a4_down'])
    elif options.verifier_a4_min_columns:
        logger.warning('No compatible A4 verifier bindings were prepared; using A8')
    return program


def _report_activations(program, configuration, prepared=None):
    if prepared is None:
        prepared = program.memory()
    if configuration.get("signed_products_mode") == "a4" and not prepared.get("signed_product_slices", 0):
        logger.warning("Requested signed product operands have no prepared binding; using A8")
    if prepared.get("signed_product_slices", 0):
        logger.debug("Signed-product prefill uses %s", configuration["signed_products_mode"].upper())
    for name, value in configuration.get("activation_controls", {}).items():
        source = configuration["activation_control_sources"][name]
        count = prepared.get(f"{name}_bindings", 0)
        logger.debug("Activation policy %s=%s (%s, %s eligible bindings)", name, value, source, count)
        if not count and source == "user specification":
            logger.warning("Explicit %s has no eligible bindings", name)
