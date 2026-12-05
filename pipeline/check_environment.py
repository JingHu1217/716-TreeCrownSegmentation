# Checks that Python, PyTorch, the GPU and SAM 2.1 are installed.
# (Code for "What Helps Segment Anything Separate Touching Tree Crowns?"; commands in README.md, Set A)
import sys
try:
    import torch, ultralytics, pandas, scipy, cv2
    ok = torch.cuda.is_available()
    print("torch", torch.__version__, "| ultralytics", ultralytics.__version__, "| GPU:", torch.cuda.get_device_name(0) if ok else "NOT FOUND")
    print("\nREADY - you can start your PART file." if ok else "\nPROBLEM: GPU not found - tell Claude.")
except Exception as e:
    print("PROBLEM:", e, "- tell Claude.")
