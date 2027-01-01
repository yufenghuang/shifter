# Shifter launcher

The launcher runs on Python 3.10 or newer. For the Linux x86-64 release,
it provisions its own Python 3.12 interpreter and installs the engine in a
dedicated virtual environment.

```sh
pip install shifter-launcher
shifter serve hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL
```

The first `shifter serve` sets up the runtime. To set it up in advance, run
`shifter init`. Use `shifter init --version vX.Y.Z` to select a published release.
`shifter update` checks the latest stable release. `shifter rollback` switches
to the previous runtime. The engine runs from disk when you invoke
`shifter serve`. Update the launcher itself with `pip install -U shifter-launcher`.

The runtime release must carry `runtime-manifest.json`, the combined engine
wheel, and the pinned Python archive. The release workflow stages these
assets separately from the pure Python launcher wheel. Publish the GitHub
assets together before publishing the launcher to PyPI.
