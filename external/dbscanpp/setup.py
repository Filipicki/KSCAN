from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy
setup(name='DBSCANPP', ext_modules=cythonize([Extension("DBSCANPP", sources=["dbscanpp.pyx"], language="c++", include_dirs=[numpy.get_include()])], language_level=3))
