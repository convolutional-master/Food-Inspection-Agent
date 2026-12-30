"""Food Inspection Agent: read the expiry date, mark visible spoilage, give a verdict."""
import os

# transformers 5.x in vlm-env tries to swap in "hub kernels" (liger-kernels) on load. Those need
# triton, which does not exist on Windows, so loading any model fails. Turn the feature off for
# this project. Every model is on disk, so also stop transformers from calling the Hub.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
