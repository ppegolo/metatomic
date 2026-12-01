from typing import Dict, List, Optional

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.optimize import BFGS
from metatensor.torch import Labels, TensorBlock, TensorMap

from metatomic.torch import (
    AtomisticModel,
    ModelCapabilities,
    ModelMetadata,
    ModelOutput,
    NeighborListOptions,
    System,
)
from metatomic.torch.o3 import SymmetrizedModel
from metatomic_ase import CycledGridOptimizer, MetatomicCalculator


STIFFNESS = 10.0
LENGTH = 1.0


class FieldDimer(torch.nn.Module):
    """
    Harmonic bond between the first two atoms, plus a field fixed in the laboratory
    frame coupled to the bond vector. The field term vanishes on average over O(3).
    """

    def __init__(self, field: List[float]):
        super().__init__()
        self.register_buffer("field", torch.tensor(field, dtype=torch.float64))

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        energies = []
        for system in systems:
            bond = system.positions[1] - system.positions[0]
            stretch = torch.linalg.norm(bond) - LENGTH
            energies.append(0.5 * STIFFNESS * stretch**2 + bond @ self.field)

        block = TensorBlock(
            values=torch.stack(energies).reshape(-1, 1),
            samples=Labels("system", torch.arange(len(systems)).reshape(-1, 1)),
            components=[],
            properties=Labels("energy", torch.tensor([[0]])),
        )
        return {"energy": TensorMap(Labels("_", torch.tensor([[0]])), [block])}

    def requested_neighbor_lists(self) -> List[NeighborListOptions]:
        return []


def field_dimer_model(field=(0.03, -0.02, 0.04)) -> AtomisticModel:
    return AtomisticModel(
        FieldDimer(list(field)).eval(),
        ModelMetadata("field dimer", "dimer in a field fixed in the laboratory"),
        ModelCapabilities(
            {"energy": ModelOutput(sample_kind="system", unit="eV")},
            [1],
            100,
            "angstrom",
            ["cpu"],
            "float64",
        ),
    )


@pytest.fixture
def dimer() -> Atoms:
    return Atoms(
        "H2", positions=[[0.0, 0.0, 0.0], [0.3, 0.2, 1.0]], cell=[10, 10, 10], pbc=False
    )


def bond_length(atoms: Atoms) -> float:
    return float(np.linalg.norm(atoms.positions[1] - atoms.positions[0]))


def test_minimum_of_average(dimer):
    model = field_dimer_model()

    plain = dimer.copy()
    plain.calc = MetatomicCalculator(model)
    BFGS(plain, logfile=None).run(fmax=1e-6)
    field = np.linalg.norm(model.module.field.numpy())
    assert abs(bond_length(plain) - LENGTH) == pytest.approx(
        field / STIFFNESS, rel=1e-3
    )

    dimer.calc = MetatomicCalculator(model)
    opt = CycledGridOptimizer(dimer, seed=0, logfile=None)
    assert opt.cycle == 36
    assert opt.run(fmax=1e-4, steps=1000)
    assert bond_length(dimer) == pytest.approx(LENGTH, abs=1e-4)


def test_paired(dimer):
    dimer.calc = MetatomicCalculator(field_dimer_model())
    opt = CycledGridOptimizer(dimer, paired=True, seed=0, logfile=None)
    assert opt.cycle == 18
    assert opt.run(fmax=1e-4, steps=1000)
    assert bond_length(dimer) == pytest.approx(LENGTH, abs=1e-5)


def test_molecule_does_not_rotate(dimer):
    bond = dimer.positions[1] - dimer.positions[0]
    dimer.calc = MetatomicCalculator(field_dimer_model())
    opt = CycledGridOptimizer(dimer, paired=False, seed=0, logfile=None)
    assert opt.run(fmax=1e-4, steps=1000)
    assert bond_length(dimer) == pytest.approx(LENGTH, abs=1e-4)
    final = dimer.positions[1] - dimer.positions[0]
    np.testing.assert_allclose(final / LENGTH, bond / np.linalg.norm(bond), atol=1e-4)


def test_unsymmetrized_variant(dimer):
    model = field_dimer_model()
    symmetrized = SymmetrizedModel.wrap(
        model, max_angular_momentum_grid=0, random_transformation=True
    )

    reference = dimer.copy()
    reference.calc = MetatomicCalculator(model)
    CycledGridOptimizer(reference, seed=0, logfile=None).run(fmax=1e-4, steps=1000)

    calculator = MetatomicCalculator(symmetrized)
    dimer.calc = calculator
    CycledGridOptimizer(dimer, seed=0, logfile=None).run(fmax=1e-4, steps=1000)

    np.testing.assert_allclose(dimer.positions, reference.positions, atol=1e-12)
    assert dimer.calc is calculator


def test_requires_metatomic_calculator(dimer):
    message = "CycledGridOptimizer requires a MetatomicCalculator, got NoneType"
    with pytest.raises(TypeError, match=message):
        CycledGridOptimizer(dimer)
