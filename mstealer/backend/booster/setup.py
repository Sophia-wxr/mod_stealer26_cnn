from distutils.core import setup
from distutils.extension import Extension
from Cython.Build import cythonize
import numpy

examples_extension = Extension(
    name="booster",
    sources=["booster.pyx"],
    libraries=["booster", "gsl", "m"],
    library_dirs=["lib"],
    include_dirs=["lib", numpy.get_include()]
)

buffer = Extension(
    name = "buffer_manager",
    sources=["buffer_manager.pyx"],
    libraries=[],
    include_dirs=["lib", numpy.get_include()]
)

setup(
    name="booster",
    ext_modules=cythonize([examples_extension,buffer])
)
