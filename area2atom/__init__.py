"""Area2Atom: Atomic structures from a formula and a collision area.

Implements the E(3)-equivariant flow-matching network, rotation-and-permutation
target alignment (SO(3) x S_N(Z)), time-weighted reconstruction plus short-range
repulsion objective, and 40-step stochastic/Heun sampler described in:

    Han, Y., Mu, J., He, L., Du, Q. & Feng, J.
    Atomic structures from a formula and an area.
"""

from area2atom.align import (
    align_batch,
    align_x0_to_eps_equivariant,
    kabsch_proper,
    principal_axes,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "align_x0_to_eps_equivariant",
    "align_batch",
    "kabsch_proper",
    "principal_axes",
]

try:
    from area2atom.losses import (
        REPULSION_R0_A,
        REPULSION_T_GATED,
        REPULSION_WEIGHT,
        T_HIGH,
        T_LOW,
        compute_boltzmann_weights,
        repulsion_penalty,
        sample_t,
    )
    from area2atom.model import (
        COND_DIM,
        COORD_SCALE,
        CUTOFF,
        HIDDEN,
        NUM_BLOCKS,
        SH_LMAX,
        Area2Atom,
        EquivBlock,
        EquivariantPreNorm,
        PerGraphAdaLN,
        center_coords,
    )
    from area2atom.sampler import (
        DEFAULT_STEPS,
        ETA_T_MIN,
        T_GRID_POWER,
        Area2AtomSampler,
        time_grid,
    )
    from area2atom.surrogate import AreaSurrogate, AreaSurrogateEnsemble

    __all__ += [
        "COORD_SCALE",
        "CUTOFF",
        "HIDDEN",
        "SH_LMAX",
        "NUM_BLOCKS",
        "COND_DIM",
        "T_LOW",
        "T_HIGH",
        "REPULSION_R0_A",
        "REPULSION_WEIGHT",
        "REPULSION_T_GATED",
        "DEFAULT_STEPS",
        "T_GRID_POWER",
        "ETA_T_MIN",
        "Area2Atom",
        "EquivBlock",
        "EquivariantPreNorm",
        "PerGraphAdaLN",
        "center_coords",
        "repulsion_penalty",
        "sample_t",
        "compute_boltzmann_weights",
        "Area2AtomSampler",
        "time_grid",
        "AreaSurrogate",
        "AreaSurrogateEnsemble",
    ]
except ImportError:
    # Allow pure NumPy/SciPy/RDKit utilities (`align`, `metrics`, `data`) to work
    # in lightweight analysis environments where torch/e3nn are not installed.
    pass
