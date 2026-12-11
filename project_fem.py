from dolfinx import mesh, fem, plot, io, default_scalar_type
from dolfinx.fem import dirichletbc, locate_dofs_topological
from dolfinx.fem.petsc import LinearProblem
from dolfinx.mesh import CellType, create_rectangle, locate_entities_boundary
from mpi4py import MPI
import ufl
import numpy as np

Lx = 200. #mm
Ly = 50. #mm
T = 20. #MPa * mm
thickness = 1. #mm

E = 200 * 1e3 #MPa
nu = 0.3 #1

lamier_lambda = E*nu/((1+nu)*(1-2*nu))
lamier_mu = E/(2*(1-nu))

msh = create_rectangle(
    MPI.COMM_WORLD, [np.array([0, 0]), np.array([Lx, Ly])], (16, 16), CellType.triangle
)

tdim = msh.topology.dim
fdim = tdim - 1

degree = 1
V = fem.functionspace(msh, ("Lagrange", degree, (tdim,)))

msh.topology.create_connectivity(tdim - 1, tdim)
facets = mesh.exterior_facet_indices(msh.topology)

dofs = fem.locate_dofs_topological(V=V, entity_dim=fdim, entities=facets)

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

