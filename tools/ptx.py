"""Build the CUDA kernels once, without an installed GPU. Never run on end-user PCs."""

import ctypes as c
import os
import sys
from importlib.metadata import distribution
from pathlib import Path


def compile_ptx(source):
    wheel = distribution("nvidia-cuda-nvrtc-cu12")
    library = next(
        p
        for p in wheel.files
        if p.name.startswith("nvrtc64_") and p.suffix == ".dll" or p.name == "libnvrtc.so.12"
    )
    path = Path(wheel.locate_file(library)).resolve()
    if os.name == "nt":
        dll_dir = os.add_dll_directory(str(path.parent))
        # NVRTC itself uses LoadLibrary without the search flags used by ctypes.
        builtins = c.CDLL(str(next(path.parent.glob("nvrtc-builtins64_*.dll"))))
    nv = c.CDLL(str(path))
    program = c.c_void_p()
    if nv.nvrtcCreateProgram(c.byref(program), source, b"frontend.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    try:
        options = (c.c_char_p * 2)(b"--gpu-architecture=compute_61", b"--std=c++14")
        size = c.c_size_t()
        if nv.nvrtcCompileProgram(program, len(options), options):
            nv.nvrtcGetProgramLogSize(program, c.byref(size))
            log = c.create_string_buffer(size.value)
            nv.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        if nv.nvrtcGetPTXSize(program, c.byref(size)) or not size.value:
            raise RuntimeError("No PTX")
        buf = c.create_string_buffer(size.value)
        if nv.nvrtcGetPTX(program, buf):
            raise RuntimeError("Cannot extract PTX")
        return buf.value
    finally:
        nv.nvrtcDestroyProgram(c.byref(program))
        if os.name == "nt":
            del builtins
            dll_dir.close()


if __name__ == "__main__":
    ptx = compile_ptx(Path("cuda/frontend.cu").read_bytes())
    for kernel in b"conv0 unfold depth linear project resize_rows down combine position scores soft normalize gate weighted temporal recurrence prediction joint".split():
        assert b".entry " + kernel + b"(" in ptx
    Path(sys.argv[1]).write_bytes(ptx)
