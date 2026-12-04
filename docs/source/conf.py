import os
import sys
import builtins
from unittest.mock import MagicMock

# 1. Setup the mocks
MOCK_MODULES = [
    'openmm',
    'openmm.app',
    'openmm.unit',
    'mdtraj',
    'numpy',
    'numpy.linalg',
    'scipy',
    'scipy.spatial',
    'pkg_resources',
]

for mod in MOCK_MODULES:
    sys.modules[mod] = MagicMock()

# `from openmm import *` (and openmm.app, openmm.unit) must provide every name
# the package uses at import time, e.g. in annotations and default arguments.
# A name missing here makes the import of that module fail with a NameError,
# and its API page comes out empty. Add new OpenMM names to these lists.
sys.modules['openmm'].__all__ = [
    'AmoebaGeneralizedKirkwoodForce', 'AmoebaMultipoleForce', 'AmoebaVdwForce', 'AmoebaWcaDispersionForce',
    'AndersenThermostat', 'CMAPTorsionForce', 'CMMotionRemover', 'Context', 'CustomAngleForce',
    'CustomBondForce', 'CustomCVForce', 'CustomCentroidBondForce', 'CustomExternalForce', 'CustomGBForce',
    'CustomHbondForce', 'CustomManyParticleForce', 'CustomNonbondedForce', 'CustomTorsionForce', 'Force',
    'GBSAOBCForce', 'HarmonicAngleForce', 'HarmonicBondForce', 'LangevinIntegrator',
    'LangevinMiddleIntegrator', 'LocalEnergyMinimizer', 'MonteCarloAnisotropicBarostat',
    'MonteCarloBarostat', 'MonteCarloFlexibleBarostat', 'MonteCarloMembraneBarostat', 'NonbondedForce',
    'OutOfPlaneSite', 'PeriodicTorsionForce', 'Platform', 'RBTorsionForce', 'System', 'Vec3',
    'VerletIntegrator', 'XmlSerializer',
]
sys.modules['openmm.app'].__all__ = [
    'AllBonds', 'Atom', 'Chain', 'CharmmParameterSet', 'CharmmPsfFile', 'CutoffNonPeriodic',
    'CutoffPeriodic', 'HBonds', 'PDBFile', 'Residue', 'Simulation', 'Topology',
]
sys.modules['openmm.unit'].__all__ = [
    'Quantity', 'Unit', 'amu', 'atmosphere', 'dalton', 'daltons', 'degrees', 'elementary_charge',
    'kelvin', 'kilocalorie_per_mole', 'kilojoule', 'kilojoule_per_mole', 'minute', 'mole', 'nanometer',
    'nanometers', 'picosecond', 'picoseconds', 'psi', 'radians', 'second',
]

# 2. Specifically handle the 'unit' name error
# Create a mock for unit and inject it into builtins
mock_unit = MagicMock()
builtins.unit = mock_unit

# 3. Ensure the project path is correct
# Since your build log shows HyresBuilder is in the root:
sys.path.insert(0, os.path.abspath('../..'))

# -- Project information -----------------------------------------------------
project = 'HyresBuilder'
copyright = '2026, Shanlong Li, Jian Huang, Yumeng Zhang, Xiping Gong, Jianhan Chen'
author = 'Shanlong Li, Jian Huang, Yumeng Zhang, Xiping Gong, Jianhan Chen'
release = 'latest'

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
]

templates_path = ['_templates']
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------
html_theme = 'sphinx_rtd_theme'
# Make sure this directory actually exists in docs/source/
html_static_path = ['_static']
# color
html_theme_options = {
    'style_nav_header_background': '#881c1c'
}
