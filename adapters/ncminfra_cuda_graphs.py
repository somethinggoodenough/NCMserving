"""ncminfra adapter; all generation/graph implementation lives in NCMserving."""
from ncm_serving.cuda_graphs import NCMCudaGraphRunner


def build(runtime):
    # ncminfra owns the loaded model and quality gate. Its isolated, single-
    # worker benchmark also requires candidate cuBLAS workspaces to be released
    # between systems. Do not opt into this cleanup in a concurrent service.
    return NCMCudaGraphRunner(runtime.net, runtime.tk.vqvae,
                              release_cublas_workspaces=True)
