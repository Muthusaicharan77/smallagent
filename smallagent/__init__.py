"""SmallAgent: fine-tuning a small open model on execution-checked tau2-bench agent traces.

Importing this package never imports the benchmark harness, torch or model code: those live in
modules that run only on Kaggle or Colab.
"""
__version__ = "0.1.0"
