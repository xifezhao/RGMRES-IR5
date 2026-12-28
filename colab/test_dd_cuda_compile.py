import sys, subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ninja"])
sys.path.insert(0, "/content/experiments")
from src.dd_residual import _CPP_DECL, _CUDA_SOURCE
from torch.utils.cpp_extension import load_inline
ext = load_inline(
    name="rgmres_dd_residual_cuda_test",
    cpp_sources=[_CPP_DECL],
    cuda_sources=[_CUDA_SOURCE],
    functions=["dd_residual_dense_cuda", "dd_residual_csr_cuda"],
    extra_cuda_cflags=["-O3", "--fmad=false"],
    verbose=True,
)
print("CUDA DD EXTENSION COMPILED SUCCESSFULLY:", ext)
