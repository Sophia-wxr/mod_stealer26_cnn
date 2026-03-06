# buffer_manager.pyx
import numpy as np
cimport numpy as np

cdef class BufferManager:
    cdef object _buffer
    cdef int _size

    def __cinit__(self, int size):
        self._buffer = np.empty(size, dtype=np.float64)
        self._size = size

    cpdef np.ndarray[np.float64_t, ndim=1] get_buffer(self, int size):
        if size > self._size:
            self._buffer = np.empty(size, dtype=np.float64)
            self._size = size
        return self._buffer

cdef BufferManager _singleton = None

def get_buffer_manager(int size=1024):
    """Accès au singleton BufferManager."""
    global _singleton
    if _singleton is None:
        _singleton = BufferManager(size)
    return _singleton
