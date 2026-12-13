# Installation

Use 64-bit Python 3.11. Create a virtual environment with `python -m venv .venv`. Activate it in PowerShell with `.\.venv\Scripts\Activate.ps1` or in a Linux shell with `source .venv/bin/activate`. Install a compatible CPU or CUDA build of torch 2.11.0 first. Match the GPU driver to that build. Then use `python -m pip install .` or `python -m pip install ".[test]"` for pytest. Optional codecs support compressed TIFFs. Conda users can use environment.yml from the repository root.

Windows, Python 3.11.18, torch 2.11.0+cu128 and RTX 4090 were exercised. CPU prediction used the same build. Linux, CPU-only wheels and alternative CUDA builds remain untested. Offline verification reused installed dependencies. Training uses the inference stack and evaluation uses SciPy. Plotting libraries are unnecessary.
