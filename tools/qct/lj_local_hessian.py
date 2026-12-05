"""Derivatives and atomic virials of GPUMD's truncated, unshifted one-species LJ."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LennardJones:
    species: str
    epsilon: float
    sigma: float
    cutoff: float

    @classmethod
    def read(cls, path):
        fields = path.read_text().split()
        if len(fields) != 6 or fields[:2] != ['lj', '1']:
            raise ValueError(f'{path}: expected a single-species LJ potential')
        parameters = np.array(fields[3:], dtype=float)
        if not np.isfinite(parameters).all() or np.any(parameters <= 0):
            raise ValueError(f'{path}: LJ parameters must be finite and positive')
        return cls(fields[2], *parameters)

    def evaluate(self, positions, lengths, *, hessian=False):
        """Return per-atom energies, forces, virials and optionally the Cartesian Hessian."""
        lengths = np.asarray(lengths, dtype=float)
        positions = np.asarray(positions, dtype=float)
        if (positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all()
                or lengths.shape != (3,) or not np.isfinite(lengths).all()
                or 2*self.cutoff >= min(lengths)):
            raise ValueError('LJ derivatives require finite coordinates and orthorhombic lengths > 2*cutoff')
        atoms = len(positions)
        left, right = np.triu_indices(atoms, 1)
        displacement = positions[right] - positions[left]
        displacement -= lengths * np.rint(displacement / lengths)
        distance2 = np.einsum('ni,ni->n', displacement, displacement)
        active = distance2 < self.cutoff**2
        left, right, displacement, distance2 = (
            array[active] for array in (left, right, displacement, distance2))
        if np.any(distance2 == 0):
            raise ValueError('overlapping LJ atoms')
        ratio6 = (self.sigma**2 / distance2)**3
        energy = 4*self.epsilon*ratio6*(ratio6 - 1)
        tangential = 24*self.epsilon*ratio6*(1 - 2*ratio6)/distance2
        force = tangential[:, None]*displacement
        outer = displacement[:, :, None]*displacement[:, None, :]
        virial = -.5*tangential[:, None, None]*outer
        atomic_energy, atomic_force, atomic_virial = np.zeros(atoms), np.zeros((atoms, 3)), np.zeros((atoms, 3, 3))
        for indices, sign in ((left, 1), (right, -1)):
            np.add.at(atomic_energy, indices, .5*energy)
            np.add.at(atomic_force, indices, sign*force)
            np.add.at(atomic_virial, indices, virial)
        matrix = None
        if hessian:
            radial = 24*self.epsilon*ratio6*(28*ratio6 - 8)/distance2**2
            blocks = tangential[:, None, None]*np.eye(3) + radial[:, None, None]*outer
            matrix = np.zeros((atoms, atoms, 3, 3))
            matrix[left, right] = matrix[right, left] = -blocks
            np.add.at(matrix, (left, left), blocks)
            np.add.at(matrix, (right, right), blocks)
            matrix = matrix.transpose(0, 2, 1, 3).reshape(3*atoms, 3*atoms)
        return atomic_energy, atomic_force, atomic_virial, matrix
