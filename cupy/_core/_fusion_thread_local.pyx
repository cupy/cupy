import threading


thread_local = threading.local()


cpdef inline bint is_fusing() except? -1:
    return getattr(thread_local, 'is_fusing', False)


def check_not_runtime():
    assert is_fusing()


def call_ufunc(fusion_op, *args, **kwargs):
    return thread_local.history.call_ufunc(fusion_op, *args, **kwargs)


def call_reduction(fusion_op, *args, **kwargs):
    return thread_local.history.call_reduction(fusion_op, *args, **kwargs)


def call_indexing(fusion_op, *args, **kwargs):
    return thread_local.history.call_indexing(fusion_op, *args, **kwargs)
