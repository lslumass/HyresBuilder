"""
HyResBuilder is for preparing HyRes coarse-grained protein simulations.

Main Functions:
- build the HyRes protein force field
- convert all-atom protein structures to HyRes ones
- construct HyRes peptides from sequence
"""

__version__ = "3.5.0"
__author__ = "Shanlong Li"
__email__ = "shanlongli@umass.edu"
__license__ = 'MIT'
__url__ = 'https://github.com/lslumass/HyresBuilder'

__all__ = [
    '__version__',
    '__author__',
    '__email__',
    '__license__',
    '__url__',
]


try:
    import psfgen
except ImportError:
    raise ImportError(
        "psfgen is required but not installed. "
        "Install it via conda:\n\n"
        "    conda install -c conda-forge psfgen\n"
    )

