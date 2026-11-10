# Dependencies

This project relies on PyTorch 2.9.1 (CUDA 12.6), transformers, and datasets, plus PyHessian for Hessian-trace estimation (see `gpt2_hessian_trace_all_layers.json`).

`requirements.txt` is the full dependency snapshot from development; `requirements.lock.txt` is the locked version including CUDA/driver components.

Minimal set for a clean reproduction:

```
torch>=2.0
transformers>=4.40
datasets
numpy
pandas
matplotlib
```

PyHessian must be installed from source:

```
pip install git+https://github.com/amirgholami/PyHessian.git
```
