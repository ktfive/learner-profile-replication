"""Paths used by all scripts. Override with environment variables OULAD_DIR and OUT_DIR."""
import os
DATA_DIR = os.environ.get("OULAD_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
def out(name): return os.path.join(OUT_DIR, name)
