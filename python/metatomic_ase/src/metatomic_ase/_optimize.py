import time
from typing import List, Optional

import numpy as np
import torch

from metatomic.torch.o3._quadrature import choose_quadrature, get_rotation_quadrature

from ._calculator import MetatomicCalculator


import ase  # isort: skip
import ase.calculators.calculator  # isort: skip
import ase.filters  # isort: skip
import ase.optimize.optimize  # isort: skip
from ase.stress import (  # isort: skip
    full_3x3_to_voigt_6_stress,
)


class CycledGridOptimizer(ase.optimize.optimize.Optimizer):
    r"""
    Geometry optimization on the O(3) average of the energy, with one model evaluation
    per step.

    At step :math:`k`, the model is evaluated on the system transformed by the
    operation :math:`R_k = g_{k \bmod N} R_0` and the forces and stress are transformed
    back, where :math:`\{g_j\}_{j=1}^N` is a quadrature grid of O(3) (see
    :py:class:`metatomic.torch.o3.SymmetrizedModel`) and :math:`R_0` a random rotation.
    Each block of :math:`N` consecutive steps (a cycle) uses every operation once, so
    that the mean force over a cycle is the grid average of the force at the mean
    positions of the cycle, up to corrections of the order of the step. The steps are
    heavy-ball steps on the transformed forces; convergence is tested on the mean force
    over the last :math:`N` steps, and the final structure is the mean of the same
    steps. A cycle whose mean energy increases is discarded and the step is halved.

    The other settings follow from the system:

    - with a cell filter (:py:class:`ase.filters.UnitCellFilter` or one of its
      subclasses), the momentum of the 9 cell coordinates critically damps the softest
      cell mode, of curvature :math:`\lambda`, at
      :math:`\mu = (1 - \sqrt{\alpha\lambda})^2`, between ``momentum`` and 0.95. The
      curvature is first estimated as :math:`V/f^2` (in eV/Å\ :sup:`2`, for an elastic
      modulus of 1 eV/Å\ :sup:`3`), with :math:`V` the volume and :math:`f` the
      ``cell_factor`` of the filter, and then measured from the change of the mean
      stress between cycles;
    - each operation :math:`R` is evaluated together with :math:`-R`, in one batch,
      when a batch of two structures takes less than 1.3 times as long as one, so that
      the part of the error odd under inversion cancels at every step;
    - for a system periodic in no direction, the net force and torque are removed from
      every step, so that the error does not rotate the molecule.

    The mean structure is off the minimum of the average by an amount proportional to
    ``alpha``. A molecule in a periodic box keeps rotating within each cycle, and its
    mean structure is distorted by this rotation; use ``pbc=False`` for molecules.

    The calculator of the atoms must be a :py:class:`MetatomicCalculator`. If its model
    is a :py:class:`metatomic.torch.o3.SymmetrizedModel`, the ``unsymmetrized`` variant
    of the energy is used during the optimization, without the averages or random
    transformations of the wrapper. The original calculator is restored after
    :py:meth:`run`.

    .. code-block:: python

        from ase.filters import FrechetCellFilter

        atoms.calc = MetatomicCalculator("model.pt")
        opt = CycledGridOptimizer(FrechetCellFilter(atoms))
        opt.run(fmax=1e-3)

    :param atoms: the :py:class:`ase.Atoms` to optimize, or a filter of them
    :param max_angular_momentum: degree up to which the grid integrates exactly. The
        default of 2 gives a grid of 36 operations.
    :param alpha: initial step, in Å²/eV
    :param momentum: heavy-ball momentum of the atoms
    :param maxstep: largest displacement of an atom in one step, in Å
    :param etol: energy rise per atom, in eV, tolerated before a cycle is discarded
    :param paired: whether to evaluate each operation together with its product with
        the inversion. By default, this is decided by timing the model.
    :param seed: seed for the orientation and the order of the grid
    :param kwargs: other arguments of :py:class:`ase.optimize.optimize.Optimizer`
    """

    def __init__(
        self,
        atoms,
        *,
        max_angular_momentum: int = 2,
        alpha: float = 0.04,
        momentum: float = 0.7,
        maxstep: float = 0.2,
        etol: float = 2e-6,
        paired: Optional[bool] = None,
        seed: Optional[int] = None,
        **kwargs,
    ):
        self._atoms = getattr(atoms, "atoms", atoms)
        self._calculator = self._atoms.calc
        if not isinstance(self._calculator, MetatomicCalculator):
            raise TypeError(
                "CycledGridOptimizer requires a MetatomicCalculator, "
                f"got {type(self._calculator).__name__}"
            )

        from scipy.spatial.transform import Rotation

        rng = np.random.default_rng(seed)
        grid, _ = get_rotation_quadrature(
            *choose_quadrature(max_angular_momentum), include_inversion=True
        )
        calculator = _unsymmetrized(self._calculator)
        if paired is None:
            paired = _pair_cost(calculator, self._atoms) < 1.3
        if paired:
            grid = grid[np.linalg.det(grid) > 0]
        orientation = Rotation.random(random_state=rng).as_matrix()
        rotations = grid[rng.permutation(len(grid))] @ orientation
        self._grid_calculator = _GridCalculator(calculator, rotations, paired)

        self.cycle = len(rotations)
        self.paired = paired
        self.alpha = alpha
        self.momentum = momentum
        self.maxstep = maxstep
        self.etol = etol * len(self._atoms)
        self.has_cell = isinstance(atoms, ase.filters.UnitCellFilter)
        self.rigid = not self.has_cell and not self._atoms.pbc.any()
        if self.has_cell:
            volume = self._atoms.get_volume()
            self._set_cell_momentum(volume / atoms.cell_factor**2)
        super().__init__(atoms, **kwargs)

    def _set_cell_momentum(self, curvature):
        mu = (1 - np.sqrt(min(self.alpha * curvature, 1.0))) ** 2
        self.cell_momentum = float(np.clip(mu, self.momentum, 0.95))

    def initialize(self):
        self.xs: List[np.ndarray] = []
        self.gradients: List[np.ndarray] = []
        self.energies: List[float] = []
        self.previous = None
        self.velocity = None
        self.cycle_means = []

    def run(self, fmax=0.05, steps=ase.optimize.optimize.DEFAULT_MAX_STEPS):
        *_, converged = self.irun(fmax=fmax, steps=steps)
        return converged

    def irun(self, fmax=0.05, steps=ase.optimize.optimize.DEFAULT_MAX_STEPS):
        self._atoms.calc = self._grid_calculator
        try:
            yield from super().irun(fmax=fmax, steps=steps)
        finally:
            self._atoms.calc = self._calculator

    def step(self, gradient=None):
        optimizable = self.optimizable
        gradient = self._get_gradient(gradient)
        x = optimizable.get_x()
        if self.rigid:
            gradient = _remove_rigid(gradient, x.reshape(-1, 3))
        self.xs.append(x)
        self.gradients.append(gradient)
        self.energies.append(optimizable.get_value())

        if len(self.xs) % self.cycle == 0:
            energy = np.mean(self.energies[-self.cycle :])
            if self.previous is not None and energy > self.previous[0] + self.etol:
                del self.xs[-self.cycle :]
                del self.gradients[-self.cycle :]
                del self.energies[-self.cycle :]
                self.alpha /= 2.0
                self.velocity = None
                optimizable.set_x(self.previous[1])
                return
            self.previous = (energy, np.mean(self.xs[-self.cycle :], axis=0))
            if self.has_cell:
                self._measure_cell_curvature()

        momentum = np.full(gradient.size, self.momentum)
        if self.has_cell:
            momentum[-9:] = self.cell_momentum
        if self.velocity is None:
            self.velocity = -self.alpha * gradient
        else:
            self.velocity = momentum * self.velocity - self.alpha * gradient
        largest = np.linalg.norm(self.velocity.reshape(-1, 3), axis=1).max()
        optimizable.set_x(x + self.velocity * min(1.0, self.maxstep / largest))

    def gradient_converged(self, gradient):
        if len(self.xs) < self.cycle:
            return False
        mean = np.mean(self.gradients[-self.cycle :], axis=0)
        if self.optimizable.gradient_norm(mean) >= self.fmax:
            return False
        self.optimizable.set_x(np.mean(self.xs[-self.cycle :], axis=0))
        return True

    def _measure_cell_curvature(self):
        x = self.previous[1][-9:]
        gradient = np.mean(self.gradients[-self.cycle :], axis=0)[-9:]
        self.cycle_means.append((x, gradient))
        if len(self.cycle_means) < 2:
            return
        (x0, g0), (x1, g1) = self.cycle_means[-2:]
        dx = x1 - x0
        if dx @ dx > 0:
            self._set_cell_momentum(abs((g1 - g0) @ dx) / (dx @ dx))


class _GridCalculator(ase.calculators.calculator.Calculator):
    """
    Evaluate ``calculator`` on the system transformed by the next operation, and by
    its product with the inversion if ``paired``.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self, calculator: MetatomicCalculator, rotations: np.ndarray, paired: bool
    ):
        super().__init__()
        self.calculator = calculator
        self.rotations = rotations
        self.paired = paired
        self.index = 0

    def calculate(
        self,
        atoms=None,
        properties=None,
        system_changes=ase.calculators.calculator.all_changes,
    ):
        super().calculate(atoms, properties, system_changes)
        rotation = self.rotations[self.index]
        self.index = (self.index + 1) % len(self.rotations)
        operations = [rotation, -rotation] if self.paired else [rotation]

        transformed = []
        for operation in operations:
            system = self.atoms.copy()
            system.constraints = []
            system.positions = system.positions @ operation.T
            if system.cell.rank > 0:
                system.set_cell(system.cell.array @ operation.T, scale_atoms=False)
            transformed.append(system)
        outputs = self.calculator.compute_energy(
            transformed, compute_forces_and_stresses=True
        )

        energy = float(np.mean(outputs["energy"]))
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": np.mean(
                [f @ R for f, R in zip(outputs["forces"], operations, strict=True)],
                axis=0,
            ),
        }
        if self.atoms.pbc.all():
            stress = np.mean(
                [
                    R.T @ s @ R
                    for s, R in zip(outputs["stress"], operations, strict=True)
                ],
                axis=0,
            )
            self.results["stress"] = full_3x3_to_voigt_6_stress(stress)


def _pair_cost(calculator: MetatomicCalculator, atoms: ase.Atoms) -> float:
    """Time of a batch of two copies of ``atoms`` over the time of one."""

    def call_time(batch, repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            calculator.compute_energy(batch, compute_forces_and_stresses=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - start) / repeats

    one, two = [atoms.copy()], [atoms.copy(), atoms.copy()]
    for batch in (one, two):
        call_time(batch, 2)
    times = [min(call_time(batch, 3) for _ in range(3)) for batch in (one, two)]
    return times[1] / times[0]


def _remove_rigid(gradient: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Remove the net force and torque from a per-atom gradient."""
    g = gradient.reshape(-1, 3)
    r = positions - positions.mean(axis=0)
    g = g - g.mean(axis=0)
    inertia = (r**2).sum() * np.eye(3) - r.T @ r
    omega = np.linalg.pinv(inertia) @ np.cross(r, g).sum(axis=0)
    return (g - np.cross(omega, r)).ravel()


def _unsymmetrized(calculator: MetatomicCalculator) -> MetatomicCalculator:
    """
    A calculator for the ``unsymmetrized`` variant of the energy of ``calculator``, or
    ``calculator`` itself if its model has no such variant.
    """
    parameters = dict(calculator.parameters)
    variants = dict(parameters["variants"] or {})
    variant = variants.get("energy")
    name = "energy" if variant is None else f"energy/{variant}"
    if f"{name}/unsymmetrized" not in calculator.model().capabilities().outputs:
        return calculator

    variants["energy"] = (
        "unsymmetrized" if variant is None else f"{variant}/unsymmetrized"
    )
    parameters["variants"] = variants
    parameters.pop("model", None)
    return MetatomicCalculator(calculator.model(), **parameters)
