import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem, plot, default_scalar_type, io
from petsc4py import PETSc
from slepc4py import SLEPc
import matplotlib.pyplot as plt
from dolfinx.fem.petsc import LinearProblem,  assemble_vector
from pathlib import Path
from dolfinx_mpc import (
    MultiPointConstraint,
    assemble_matrix
)
import math
L =2.35E-3
H = 2.35E-3
Nx = 20
Ny = 20
cx, cy = L/2, H/2
R=0.47E-3
domain = mesh.create_rectangle(MPI.COMM_WORLD,
[[0.0, 0.0], [L, H]],
[Nx, Ny],
mesh.CellType.quadrilateral,
)



#mark inclusion
#--------------------------------------------------

tdim = domain.topology.dim
cell_tags = mesh.meshtags(domain, tdim, [], [])

cells = np.arange(domain.topology.index_map(tdim).size_local)
midpoints = mesh.compute_midpoints(domain, tdim, cells)


marker = np.zeros(len(cells), dtype=np.int32)
x_coords = np.zeros(len(cells), dtype=np.int32)
for i, x in enumerate(midpoints):
    if (x[0]-cx)**2 + (x[1]-cy)**2 <= R**2:
        marker[i] = 1

for i, x in enumerate(midpoints):
        x_coords[i] = x[0]

cell_tags = mesh.meshtags(domain, tdim, cells, marker)

E_s, E_I = 5,15
rho = fem.Constant(domain, PETSc.ScalarType(1000))

V0 = fem.functionspace(domain, ("DG", 0))
E = fem.Function(V0)
E.x.array[:] = np.where(marker == 1, E_I, E_s)

#--------------------------------------------------

nu = 0.2

rho = fem.Constant(domain, PETSc.ScalarType(1))

mu = E/2/(1+nu)
lmbda = E*nu/(1+nu)/(1-2*nu)
def eps(v):
    return ufl.sym(ufl.grad(v))



beta = fem.Constant(domain, PETSc.ScalarType(np.pi/(3*L)))
k = ufl.as_vector((beta, 0))
I = PETSc.ScalarType(1j)


#define derivative operators in frequency space
def grad_bloch(v):
    return ufl.grad(v) + I*ufl.outer(k, v)

def eps_bloch(v):
    return ufl.sym(grad_bloch(v))

def div_bloch(v):
    return ufl.div(v) + I*ufl.dot(k, v)


def sigma(v):
    return lmbda*div_bloch(v)*ufl.Identity(domain.geometry.dim) + 2.0*mu*eps_bloch(v)



V = fem.functionspace(domain, ("Lagrange", 2, (2,)))
du = ufl.TrialFunction(V)
u_ = ufl.TestFunction(V)
a = ufl.inner( sigma(du), eps_bloch(u_)) * ufl.dx
m = rho * ufl.inner(du, u_) * ufl.dx






#---------------------------------------- enforce periodic boundary conditions

def periodic_boundary(x):
    return np.isclose(x[0], L)

def periodic_relation(x):
    out_x = np.zeros_like(x)
    out_x[0] = 0  # map x=1 to x=0
    out_x[1] = x[1]  # keep y-coord as is
    return out_x

mpc_p = MultiPointConstraint(V)
mpc_p.create_periodic_constraint_geometrical(V, periodic_boundary, periodic_relation, bcs=[])
mpc_p.finalize()




#--------------------------------------- solve eigenvalue problem

M = assemble_matrix(fem.form(m), mpc_p, bcs=[])
M.assemble()
A = assemble_matrix(fem.form(a), mpc_p, bcs=[])
A.assemble()


beta.value=PETSc.ScalarType(np.pi/(3*L))
print('beta=', beta.value)
solver = SLEPc.EPS().create(MPI.COMM_WORLD)
solver.setOperators(A, M)
solver.setProblemType(SLEPc.EPS.ProblemType.GNHEP)
tol=(1E-8)
solver.setTolerances(tol=tol)
solver.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
solver.setWhichEigenpairs(SLEPc.EPS.Which.SMALLEST_REAL)
solver.setDimensions(nev=6)
solver.setFromOptions()

solver.solve()


nconv = solver.getConverged()
omega = []


for i in range(min(nconv, 6)):
    eig = solver.getEigenvalue(i)
    omega.append(np.sqrt(np.real(eig)))


print("Eigenfrequencies:", omega)

'''
#----------------------------- create animation
V1=fem.functionspace(domain, ("Lagrange", 2))
coords = V.tabulate_dof_coordinates()
coords.reshape((-1, 3))
x_coords=coords[:, 0]
phase=np.exp(1j*beta.value*x_coords)

for i in range(6):
    uh = fem.Function(V)
    eigval = solver.getEigenvalue(i)
    omega = np.sqrt(np.real(eigval))
    print('omega=', omega)

    vr, vi = A.createVecs()
    solver.getEigenvector(i, vr, vi)  
    mpc_p.backsubstitution(vr)
    uh.x.array[:] = vr.array
    uh.x.scatter_forward()

    T = 2*np.pi/omega          # one period
    nt = 120                 # frames
    times = np.linspace(0, T, nt)


    u_phys = []
    for t in times:
        factor = np.exp(-1j*omega*t)
        ut = fem.Function(V)
        ut.x.array[:] = uh.x.array*factor
        ut.x.array[::2] *=phase
        ut.x.scatter_forward()
        u_phys.append(ut)

    uV = fem.Function(V)

    with io.VTXWriter(domain.comm, "bloch_mode_"+str(i)+'.bp', uV) as vtx:
        for t, ut in zip(times, u_phys):
            uV.interpolate(ut)
            vtx.write(t)
'''
#-------------------------------------------- solve eigenvalue problem for all beta values & plot

beta_vals = np.linspace(0, np.pi/L, 25)
bands = []

for b in beta_vals:
    beta.value=PETSc.ScalarType(b+0j)
    #A.zeroEntries(); M.zeroEntries()
    #solver.reset()
    
    A=assemble_matrix(fem.form(a), mpc_p)
    M = assemble_matrix(fem.form(m), mpc_p)
    A.assemble(); M.assemble()
   
    solver.setProblemType(SLEPc.EPS.ProblemType.GNHEP)
    solver.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
    solver.setWhichEigenpairs(SLEPc.EPS.Which.SMALLEST_REAL)
    solver.setTolerances(tol=1)
    solver.setOperators(A, M)
    solver.setDimensions(nev=8)
    solver.setFromOptions()
    solver.solve()

    nconv = solver.getConverged()

    freqs = []
    for i in range(min(nconv, 6)):
        r = solver.getEigenvalue(i)
        freqs.append(np.sqrt(np.real(r)))

    bands.append(freqs)

    print("beta= ", b)
    print('eigenfrequencies=', freqs)

bands = np.array(bands, dtype=object)



#----------------------------------------- plot

for i in range(len(beta_vals)-1):
    n=beta_vals[i]
    for j in bands[i]:
        if i == 8:
            plt.scatter(n,j, c='red')
        else:
            plt.scatter(n,j, c='red')

plt.xlabel(r"Bloch wavenumber $\beta$")
plt.ylabel(r"Frequency $\omega$")
plt.title("beta vs frequency with circular inclusion")
plt.show()
plt.savefig("plot_inclusion.png")
