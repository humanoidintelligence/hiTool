"""Import-only stand-in for KNN_CUDA (unlimblue/KNN_CUDA), whose wheel is no longer downloadable.

AnyPlace imports ``knn_cuda.KNN`` at module level in ``anyplace/utils/torch_scatter_utils.py``
but uses it only inside the ``Group`` module, which the placement models never build. This
stub lets that import succeed and fails loudly if anything does try to build a KNN.
"""


class KNN:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "knn_cuda is a stub in this environment (the real KNN_CUDA wheel is gone); "
            "AnyPlace inference should not construct KNN")
