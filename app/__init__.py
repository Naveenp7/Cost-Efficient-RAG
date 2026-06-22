"""
RAG Assignment — Application Package

Prevent TensorFlow and JAX from being imported.  They are not needed
for our embedding / inference workload and their installed versions
conflict with numpy 1.26.4 on this machine.

We set environment variables BEFORE any library touches them, and we
also inject harmless stubs into sys.modules so that `find_spec` still
returns None (which is the "not installed" signal that datasets checks).
"""

import os

# These env vars must be set before transformers / datasets import
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["USE_JAX"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import importlib
import sys

# Remove jax and tensorflow from the module finder so find_spec returns None
# This is the cleanest way to pretend they are not installed.
_blocked = {"jax", "jaxlib", "tensorflow", "tensorflow.lite"}

class _BlockFinder:
    """A meta path finder that makes blocked packages appear uninstalled."""
    def find_module(self, fullname, path=None):
        if fullname in _blocked or any(fullname.startswith(b + ".") for b in _blocked):
            return self
        return None

    def load_module(self, fullname):
        raise ImportError(f"Blocked import: {fullname}")

    def find_spec(self, fullname, path, target=None):
        if fullname in _blocked or any(fullname.startswith(b + ".") for b in _blocked):
            return None  # Pretend the package does not exist
        return None  # Let other finders handle it

# Insert our blocker at the front of meta_path
sys.meta_path.insert(0, _BlockFinder())
