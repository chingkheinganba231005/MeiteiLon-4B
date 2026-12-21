"""Paths shared by the pilot scripts. Each can be set in the environment (pilots/env.sh sets the same defaults)."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("WORK", Path.home() / "work"))
OUT = Path(os.environ.get("PILOT_OUT", WORK / "pilot"))              # pilot data and results
MM_DATA = Path(os.environ.get("MM_DATA", WORK / "mm_data"))           # mayek-llm-data (BPCC, SFT bases)
V4_HF = os.environ.get("V4_HF", str(WORK / "v4_hf"))                  # MeiteiLon-2B v4, HF format
SFT_V4 = Path(os.environ.get("SFT_V4", WORK / "sft" / "sft_v4.jsonl"))  # v4's SFT rows
NAMES = Path(__file__).resolve().parent / "data" / "names_split.json"
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
