# Checks that Python, PyTorch, the GPU and SAM 2.1 are installed.
# (Code for "Temporal Affinity: Adding a Temporal Dimension to the Segment Anything Model for Tree Crown Delineation"; commands in README.md, Set A)
import sys
try:
    import torch, ultralytics, pandas, scipy, cv2
    ok = torch.cuda.is_available()
    print("torch", torch.__version__, "| ultralytics", ultralytics.__version__, "| GPU:", torch.cuda.get_device_name(0) if ok else "NOT FOUND")
    print("\nREADY - the environment is set up." if ok else "\nPROBLEM: GPU not found - see Setup in README.md.")
except Exception as e:
    print("PROBLEM:", e, "- see Setup in README.md.")
