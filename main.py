#!/usr/bin/env python3
"""JRMicroVision offline-video prototype with real-time throughput benchmark."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from microvision.cli import main
if __name__ == "__main__":
    main()
