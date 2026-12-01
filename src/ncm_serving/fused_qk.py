"""Stage S2 / FP32 QK RMSNorm and RoPE for the pinned 64-wide WMT14 heads."""
import ctypes as ct
import ctypes.util
import os
from pathlib import Path

import torch


# Each warp handles both 32-element halves of one Q or K head. Reading
# the original QKV projection by stride avoids a layout conversion.
SOURCE = r'''
extern "C" __global__ void qk_rope(
    const float *q, const float *k, const float *qw, const float *kw,
    const float *c, const float *s, float *oq, float *ok,
    int h, int t, int sb, int sh, int st, float qe, float ke) {
    const bool key = blockIdx.y != 0;
    const int row = blockIdx.x;
    const int pos = row % t, head = (row / t) % h, batch = row / (t*h);
    const int i = threadIdx.x;
    const float *in = (key ? k : q) + batch*sb + head*sh + pos*st;
    const float *w = key ? kw : qw;
    float a = in[i], b = in[i+32];
    float sum = a*a + b*b;
    for (int offset=16; offset>0; offset/=2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    const float inv = rsqrtf(__shfl_sync(0xffffffff, sum, 0)/64.f + (key ? ke : qe));
    a = (a*inv)*w[i]; b = (b*inv)*w[i+32];
    float *out = (key ? ok : oq) + row*64;
    out[i] = a*c[pos*64+i] - b*s[pos*64+i];
    out[i+32] = b*c[pos*64+i+32] + a*s[pos*64+i+32];
}
'''


def checked(status):
    if status:
        raise RuntimeError(f"S2 CUDA driver/NVRTC call failed with status {status}")


class FusedQKUnavailable(RuntimeError):
    """A runtime without a compatible driver/compiler can run other variants."""


class FusedQK:
    """Compile once with the PyTorch CUDA runtime's NVRTC, then use its stream."""

    def __init__(self, device):
        # Stage S2 / setup: compile outside timing. No host C++ compiler required.
        win = os.name == "nt"
        libdir = Path(torch.__file__).parent / "lib"
        local = sorted(libdir.glob("nvrtc64_*.dll" if win else "libnvrtc.so*"))
        pip_cuda = libdir.parents[1] / "nvidia" / "cuda_nvrtc" / "lib"
        local.extend(sorted(pip_cuda.glob("libnvrtc.so*")))
        name = str(local[0]) if local else ct.util.find_library("nvrtc")
        if not name:
            raise FusedQKUnavailable("S2 fused QK requires the CUDA NVRTC library")
        try:
            self.compiler = nvrtc = ct.CDLL(name)
            self.driver = drv = ct.WinDLL("nvcuda.dll") if win else ct.CDLL("libcuda.so.1")
        except OSError as exc:
            raise FusedQKUnavailable(f"CUDA compiler or driver library unavailable: {exc}") from exc
        program = ct.c_void_p()
        checked(nvrtc.nvrtcCreateProgram(ct.byref(program), SOURCE.encode(), b"qk.cu", 0, None, None))
        try:
            major, minor = torch.cuda.get_device_capability(device)
            arch = major*10 + minor
            if hasattr(nvrtc, "nvrtcGetSupportedArchs"):
                count = ct.c_int()
                checked(nvrtc.nvrtcGetNumSupportedArchs(ct.byref(count)))
                supported = (ct.c_int * count.value)()
                checked(nvrtc.nvrtcGetSupportedArchs(supported))
                # PTX for an older virtual architecture can be JITed forward
                # on a newer GPU by its driver, including remote GPU workers.
                targets = [v for v in supported if v <= arch]
                if not targets:
                    raise FusedQKUnavailable(f"NVRTC has no supported architecture for SM {arch}")
                arch = max(targets)
            opts = (ct.c_char_p * 2)(f"--gpu-architecture=compute_{arch}".encode(), b"--fmad=false")
            status = nvrtc.nvrtcCompileProgram(program, len(opts), opts)
            size = ct.c_size_t()
            if status:
                checked(nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size)))
                log = ct.create_string_buffer(size.value)
                checked(nvrtc.nvrtcGetProgramLog(program, log))
                if status == 5 or "failed to open nvrtc-builtins" in log.value.decode(errors="replace").lower():
                    raise FusedQKUnavailable(log.value.decode(errors="replace"))
                raise RuntimeError(log.value.decode())
            checked(nvrtc.nvrtcGetPTXSize(program, ct.byref(size)))
            ptx = ct.create_string_buffer(size.value)
            checked(nvrtc.nvrtcGetPTX(program, ptx))
        finally:
            checked(nvrtc.nvrtcDestroyProgram(ct.byref(program)))
        self.module, self.function = ct.c_void_p(), ct.c_void_p()
        self.device = device
        with torch.cuda.device(device):
            status = drv.cuModuleLoadData(ct.byref(self.module), ptx)
            if status in (209, 222):
                raise FusedQKUnavailable(f"GPU driver cannot load generated PTX (CUDA status {status})")
            checked(status)
            checked(drv.cuModuleGetFunction(ct.byref(self.function), self.module, b"qk_rope"))

    def __call__(self, q, k, q_norm, k_norm, cos, sin):
        batch, heads, length, dim = q.shape
        if (dim != 64 or q.dtype != torch.float32 or q.stride(-1) != 1
                or q.stride() != k.stride() or not cos.is_contiguous() or not sin.is_contiguous()
                or not q_norm.weight.is_contiguous() or not k_norm.weight.is_contiguous()):
            raise ValueError("S2 fused QK requires packed FP32 heads of width 64")
        oq, ok = q.new_empty(q.shape), k.new_empty(k.shape)
        tensors = (q, k, q_norm.weight, k_norm.weight, cos, sin, oq, ok)
        args = [ct.c_void_p(v.data_ptr()) for v in tensors]
        args.extend(ct.c_int(v) for v in (heads, length, *q.stride()[:3]))
        args.extend((ct.c_float(q_norm.eps), ct.c_float(k_norm.eps)))
        params = (ct.c_void_p * len(args))(*(ct.addressof(v) for v in args))
        stream = ct.c_void_p(torch.cuda.current_stream(q.device).cuda_stream)
        with torch.cuda.device(q.device):
            checked(self.driver.cuLaunchKernel(self.function, batch*heads*length, 2, 1,
                                               32, 1, 1, 0, stream, params, None))
        return oq, ok

    def close(self):
        if self.module:
            with torch.cuda.device(self.device):
                torch.cuda.synchronize(self.device)
                checked(self.driver.cuModuleUnload(self.module))
            self.module = None

    def __del__(self):
        # Stage S2 / teardown: the CUDA driver owns this module outside
        # PyTorch's allocator. A discarded executor must release it as well.
        if getattr(self, "module", None):
            self.close()
