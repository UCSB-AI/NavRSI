"""Linux filesystem sandbox for the proposer CLI (Landlock ABI >= 1)."""
import ctypes
import os
from pathlib import Path

class Ruleset(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]
class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

def restrict(read_roots, write_roots):
    lib = ctypes.CDLL(None, use_errno=True)
    lib.syscall.restype = ctypes.c_long
    abi = lib.syscall(444, 0, 0, 1)
    if abi < 1:
        raise RuntimeError("Landlock unavailable; refusing unsandboxed proposer")
    handled = (1 << 13)-1
    if abi >= 2:
        handled |= 1 << 13
    if abi >= 3:
        handled |= 1 << 14
    attr = Ruleset(handled)
    ruleset = lib.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "Landlock ruleset failed")
    try:
        for root, writable in [(p, False) for p in read_roots] + [(p, True) for p in write_roots]:
            path = Path(root)
            if not path.exists():
                continue
            access = handled if writable else 1 | 4 | 8
            if not path.is_dir():
                access &= 1 | 2 | 4 | (1 << 14)
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(access, fd)
                if lib.syscall(445, ruleset, 1, ctypes.byref(rule), 0) != 0:
                    raise OSError(ctypes.get_errno(), "Landlock path rule failed")
            finally:
                os.close(fd)
        if lib.prctl(38, 1, 0, 0, 0) != 0 or lib.syscall(446, ruleset, 0) != 0:
            raise OSError(ctypes.get_errno(), "Landlock activation failed")
    finally:
        os.close(ruleset)
