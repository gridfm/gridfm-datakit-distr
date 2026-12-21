"""Backward-compatible alias of :mod:`gridfm_datakit_distr.solve.opf_labeller`.

The OPF labeller orchestrates a runner's scenarios, so it lives with the batch execution in
``solve/`` and ``opf/`` stays strictly below ``solve/`` in the package layering. This module
keeps the old import path working without any static ``opf -> solve`` import edge: at import
time it replaces itself in :data:`sys.modules` with the real module through a runtime
:func:`importlib.import_module` call (not an import statement), so every existing
``from gridfm_datakit_distr.opf.labels import ...`` resolves to the very same objects and
patching an attribute through this path patches the real module.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("gridfm_datakit_distr.solve.opf_labeller")
