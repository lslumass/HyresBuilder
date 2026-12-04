.. HyresBuilder documentation master file, created by
   sphinx-quickstart on Tue Mar 10 10:38:50 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

HyresBuilder documentation
==========================

**HyresBuilder** prepares coarse-grained OpenMM simulations with the HyRes
protein model and the iConRNA/iConDNA nucleic-acid models, including
metabolites, aminoglycosides and coarse-grained polymers. It builds structures
from sequence or from all-atom models, writes PSF topologies, and sets up the
force fields and the simulation.

For details, please follow the related papers:

1. `Xiaorong Liu and Jianhan Chen, PCCP, 2017, 19, 32421. <https://pubs.rsc.org/en/content/articlelanding/2017/cp/c7cp06736d>`_
2. `Yumeng Zhang, Xiaorong Liu, and Jianhan Chen, JCIM, 2022, 62, 4523. <https://pubs.acs.org/doi/10.1021/acs.jcim.2c00974>`_
3. `Yumeng Zhang, Shanlong Li, Xiping Gong, and Jianhan Chen, JACS, 2024, 146, 342. <https://pubs.acs.org/doi/10.1021/jacs.3c09195>`_
4. `Shanlong Li and Jianhan Chen, PNAS, 2025, 122, e2504583122. <https://www.pnas.org/doi/10.1073/pnas.2504583122>`_


----

.. list-table::
   :widths: 70 100
   :align: center
   
   * - .. figure:: _static/hyres.png
          :width: 100%
          :align: center
          :target: https://pubs.acs.org/doi/10.1021/jacs.3c09195
          
          **HyRes model**

     - .. figure:: _static/iconrna.jpg
          :width: 100%
          :align: center
          :target: https://www.pnas.org/doi/10.1073/pnas.2504583122
          
          **iConRNA model**
     
----

.. toctree::
   :caption: Contents:
   :maxdepth: 2

   quickstart
   simulation
   extensions
   performance
   citation
   api
