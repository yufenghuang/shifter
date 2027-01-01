---
name: Bug report
about: Report incorrect behavior or a build failure in Shifter
---

## Environment

- Shifter version or commit, OS, Python version, and installation command.
- For GPU issues, include GPU models, VRAM per card, driver versions, and
  the output of `shifter devices` if available.
- For source builds, include the relevant CUDA, ROCm, or oneAPI toolkit version.

## Reproducer

Share the smallest example that reproduces the issue. For serving issues,
include the model, quantization, and exact launch command. If you used a
profile, include the relevant settings.

## Expected and actual behavior

Describe what you expected and what happened. Include relevant startup logs
and error messages as text. Remove credentials and private data from commands,
profiles, and logs before posting.
