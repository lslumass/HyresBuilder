API Reference
=============

Submodules are not imported automatically; import them explicitly, for example
``from HyresBuilder import utils``.

Building structures and topologies
----------------------------------

.. toctree::
   :maxdepth: 1

   api/PeptideBuilder
   api/iConBuilder
   api/Convert2CG
   api/GenPsf
   api/psfbuilder
   api/Mutator

Force fields and simulation setup
---------------------------------

.. toctree::
   :maxdepth: 1

   api/utils
   api/FFs
   api/Metabolome
   api/Relax

Restraints, rigid bodies and special protocols
----------------------------------------------

.. toctree::
   :maxdepth: 1

   api/Restraints
   api/addRestraints
   api/Rigid
   api/Aging
   api/USampling

Tools
-----

.. toctree::
   :maxdepth: 1

   api/testPlugin

Legacy modules
--------------

Kept for reference; the maintained builders are in :mod:`HyresBuilder.FFs`.

.. toctree::
   :maxdepth: 1

   api/RNAFF
   api/rG4sFF
