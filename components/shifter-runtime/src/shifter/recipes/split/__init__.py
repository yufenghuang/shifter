"""A model split by layers over GPUs of any vendor, each stage on its card's own engine.

`model` is what a model supplies. Everything else here is the same for all of them: `resolve` checks a profile and plans the stages,
`prepare` loads and connects them, `stages` and `kernels` run a stage of each engine between host rows, `rings` hands a drafter the
rows it reads, and `speculation` binds drafts to the split. The transport is `shifter.recipes.chain`, the planner
`shifter.recipes.placement`.
"""
