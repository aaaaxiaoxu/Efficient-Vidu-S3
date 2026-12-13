"""Build the native CUDA extension against this GB10's installed PyTorch."""

import os
import argparse
from pathlib import Path
import subprocess

import torch
from torch.utils.cpp_extension import include_paths, library_paths


root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=root / "gb10_w8a8_ops.so")
parser.add_argument("--arch", help="Target CUDA architecture, for example 120 for RTX 5090")
args = parser.parse_args()
cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
libs = library_paths(device_type="cuda")
arch = args.arch or "".join(map(str, torch.cuda.get_device_capability()))
cmd = [str(cuda_home / "bin/nvcc"), "-shared", "-O3", "-std=c++20", "--fmad=false",
       "-Xcompiler=-fPIC", f"-gencode=arch=compute_{arch},code=sm_{arch}",
       f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
       *["-I" + p for p in include_paths(device_type="cuda")],
       str(root / "gb10_w8a8_ops.cu"), *["-L" + p for p in libs],
       "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
       "-o", str(args.output)]
subprocess.run(cmd, check=True)
