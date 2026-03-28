# Bloch Analysis of Wave Frequencies in a Periodic Elastic Medium

**Author:** Jerry Hui<br>
**Supervisor:** Luke Bennetts<br>
**Institution:** University of Melbourne, Applied Mathematics Department<br>
**Contact:** jerryh@student.unimelb.au

## About

This project uses Bloch's theorem to analyse the frequencies of plane wave propagation through a periodic elastic medium with stiff circular inclusions, solved using finite element methods.

A unit cell is modelled with periodic boundary conditions, and the generalised eigenvalue problem is solved across a range of Bloch wavenumbers to compute the dispersion relation (band structure). The analysis reveals frequency band gaps introduced by circular inclusions with contrasting material stiffness.

## Method

1. Discretise a rectangular unit cell with quadrilateral finite elements
2. Apply Bloch-periodic boundary conditions via multi-point constraints
3. Assemble stiffness and mass matrices with the Bloch-modified strain operator
4. Solve the generalised eigenvalue problem using SLEPc (Krylov-Schur)
5. Sweep over Bloch wavenumber values to build the band diagram

## Project Structure

```
bloch.py              # Main script: band structure with circular inclusion
drafts/               # Earlier development scripts
animations/           # Bloch mode animation videos (.mp4)
research_poster.pdf   # Research poster summarising the project
```

## Dependencies

- [FEniCSx / DOLFINx](https://fenicsproject.org/) — finite element framework
- [dolfinx_mpc](https://github.com/jorgensd/dolfinx_mpc) — multi-point constraints (periodic BCs)
- [PETSc](https://petsc.org/) — parallel linear algebra
- [SLEPc](https://slepc.upv.es/) — eigenvalue solver
- [NumPy](https://numpy.org/) / [Matplotlib](https://matplotlib.org/) — computation and plotting

## References

1. Fabbiane et al. (2005). Phononic compliant surfaces for the suppression of travelling-wave flutter instabilities in boundary-layer flows. *Journal of Fluid Mechanics*.
2. Hussein, M. I. (2009). Reduced Bloch mode expansion for periodic media band structure calculations.
