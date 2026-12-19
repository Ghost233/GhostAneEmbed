#!/usr/bin/env python3
"""External acceptance collector for T29a Core ML W8A16 (runtime zero Python).
Drives the native ghost-ane-embed process through CLI/HTTP, independently audits
per-channel int8 weights with numpy, compares official PyTorch FP32 reference
vectors, samples process memory/latency, and captures IOKit ANE attribution."""
from __future__ import annotations
import argparse, ctypes, datetime, json, math, os, platform, re, shutil, subprocess, sys, threading, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 't28_reference'))
import collect_evidence as h  # sibling external harness helpers only

PREFIX = 't29a-coreml-w8a16'
THRESHOLD = 0.995

class _RusageV0(ctypes.Structure):
    _fields_ = [('ri_uuid', ctypes.c_ubyte * 16), ('ri_user_time', ctypes.c_uint64), ('ri_system_time', ctypes.c_uint64), ('ri_pkg_idle_wkups', ctypes.c_uint64), ('ri_interrupt_wkups', ctypes.c_uint64), ('ri_pageins', ctypes.c_uint64), ('ri_wired_size', ctypes.c_uint64), ('ri_resident_size', ctypes.c_uint64), ('ri_phys_footprint', ctypes.c_uint64), ('ri_proc_start_abstime', ctypes.c_uint64), ('ri_proc_exit_abstime', ctypes.c_uint64)]

def process_memory(pid: int) -> dict:
    rss = foot = None; source = ''
