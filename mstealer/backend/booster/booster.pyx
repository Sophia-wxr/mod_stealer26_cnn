import numpy as np
import scipy as sp
cimport numpy as np
cimport cython
import copy

from libc.stdint cimport uintptr_t
from buffer_manager import get_buffer_manager # singleton design pattern to avoid allocation.

cdef extern from "source/dnn.h":
    void *DNN_create_instance1()
    void *DNN_create_instance22()
    void *DNN_create_instance23()
    void *DNN_create_instance24()
    void *DNN_create_instance25()
    void *DNN_create_instance26()
    void *DNN_create_instance27()
    void *DNN_create_instance30()
    void *DNN_create_instance31()
    void *DNN_create_instance50()
    void *DNN_create_instance51()
    void *DNN_create_instance52()
    void *DNN_create_instance60()
    void *DNN_create_instance61()
    void *DNN_create_instance62()
    void *DNN_create_instance(int)
    void DNN_F_wrapper(void *dnn, double *x_array, int x_size, double *y_array, int y_size)
    void DNN_set_activation_function(void *dnn, int layer, char *activation)
    int DNN_siever_run_wrapper(void *, int, int, double, double, int, int, int, double *, int *, int)
    int DNN_fast_lza_wrapper(void *, double, int, double, int, double *, int, double *, double *, double *, int, int, int)
    int DNN_get_input_dimension(void *)

def dnn_get_input_dimension(uintptr_t dnn):
    return DNN_get_input_dimension(<void*>dnn)

def create_instance1():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance1()
    q = <uintptr_t>p
    return q

def create_instance22():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance22()
    q = <uintptr_t>p
    return q

def create_instance23():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance23()
    q = <uintptr_t>p
    return q

def create_instance24():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance24()
    q = <uintptr_t>p
    return q

def create_instance25():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance25()
    q = <uintptr_t>p
    return q

def create_instance26():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance26()
    q = <uintptr_t>p
    return q

def create_instance27():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance27()
    q = <uintptr_t>p
    return q

def create_instance30():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance30()
    q = <uintptr_t>p
    return q

def create_instance31():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance31()
    q = <uintptr_t>p
    return q

def create_instance50():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance50()
    q = <uintptr_t>p
    return q

def create_instance51():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance51()
    q = <uintptr_t>p
    return q

def create_instance52():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance52()
    q = <uintptr_t>p
    return q

def create_instance60():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance60()
    q = <uintptr_t>p
    return q

def create_instance61():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance61()
    q = <uintptr_t>p
    return q

def create_instance62():
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance62()
    q = <uintptr_t>p
    return q

def create_instance(instance):
    cdef cython.p_void p
    cdef uintptr_t q
    p = <cython.p_void> DNN_create_instance(instance)
    q = <uintptr_t>p
    return q

def F(uintptr_t dnn, np.ndarray[np.double_t,ndim=1] X, np.ndarray[np.double_t,ndim=1] Y):
    DNN_F_wrapper(<void *>dnn, &X[0], len(X), &Y[0], len(Y))

def FastLZA(uintptr_t dnn, old_signature, points, max_instance=256, epsilon=0.1, radius=1, coef=0.1, max_distance=256, seed=0, truncation=0, verbose=False):

    cdef double new_bj = 0.0
    cdef int nr_points = len(points)

    siglen = len(old_signature)
    required_size  = siglen*2         # size for both signatures
    required_size += siglen*nr_points # size for the points
    bm = get_buffer_manager(required_size)
    arr = bm.get_buffer(required_size)
    # First set the old signature
    for i in range(siglen):
        arr[i] = old_signature[i]
    # Then prepare the points
    for j, point in enumerate(points):
        for i in range(siglen):
            arr[2*siglen+j*siglen+i] = point[i]
    cdef double* p_old_signature = <double*> np.PyArray_DATA(arr)
    cdef double* p_new_signature = <double*> np.PyArray_DATA(arr[1*siglen:])
    cdef double* p_points = <double*> np.PyArray_DATA(arr[2*siglen:])
    if truncation:
        reload_cmd=1
    else:
        reload_cmd=0
    ret = DNN_fast_lza_wrapper(<void *>dnn, epsilon, radius, coef, max_instance, p_points, nr_points, p_old_signature, p_new_signature, &new_bj, seed, reload_cmd, int(verbose))
    if ret == 0:
        return 0, (list(arr[len(old_signature):][:len(old_signature)].copy()), new_bj)
    else:
        return -1, None

def FastSiever(uintptr_t dnn, nr_attempts, boundary, epsilon, alpha0, seed=0, ref_index=0, truncation=0, verbose=False):
    cdef int nr_records
    input_dim = DNN_get_input_dimension(<void *>dnn)
    required_size = nr_attempts*2*input_dim
    bm = get_buffer_manager(required_size)
    arr2 = bm.get_buffer(required_size)
    cdef double* ptr = <double*> np.PyArray_DATA(arr2)
    DNN_siever_run_wrapper(<void *>dnn, nr_attempts, boundary, epsilon, alpha0, seed, ref_index, truncation, ptr, &nr_records, int(verbose))
    return (arr2.copy(),nr_records)

def set_activation_function(uintptr_t dnn, i, activation):
    b = activation.encode('utf-8') + b'\x00'
    cdef const char * activation_str = b
    DNN_set_activation_function(<void *>dnn, i, <char *>activation_str)
