"""Holds the PC awake during long unattended runs (benchmarks, data generation)"""
import os


def keep_awake():
    """The PC sleeps after 45 idle minutes otherwise. Lasts while this process runs, changes no
    setting"""
    if os.name == "nt":
        import ctypes
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
