from time import time

from basix.ufl import element, mixed_element
from dolfinx import default_real_type, la
import dolfinx.fem as fem
from dolfinx.fem import locate_dofs_topological
from dolfinx.fem.petsc import (
    LinearProblem,
    apply_lifting,
    assemble_matrix,
    assemble_vector,
    create_vector,
    set_bc,
)
from dolfinx.io import gmsh as gmshio
from dolfinx.io import XDMFFile
from dolfinx.la.petsc import create_vector_wrap
from dolfinx import mesh
import gmsh
from mpi4py import MPI
import numpy as np
import os
from petsc4py import PETSc
import pygmsh
import ufl

from dolfinx import mesh, fem, plot, io, default_scalar_type
from dolfinx.fem import dirichletbc, locate_dofs_topological
from dolfinx.fem.petsc import LinearProblem
from dolfinx.mesh import CellType, create_rectangle, locate_entities_boundary
from mpi4py import MPI
import ufl
import numpy as np

#Defines geometry
L = 487 #in
H = 526 #in

#Defines parameters
E = 21755. #psi
nu = 0.3 #1

lamier_lambda = E*nu/((1+nu)*(1-2*nu))
lamier_mu = E/(2*(1-nu))


unit_force = 130 * 12**-2


#Defines simulation
element_degree = 2

gdim = 2
fdim = 1

#Meshing parameters
size_min = L/ 200
size_max = L / 10
dist_min = L /10
dist_max = L / 10
element_degree = 1

#List of rectangular openings, includes door
#(x, y, length, height)
window_list = [
    #First floor
    [61, 55, 75, 117],
    [L - 61 - 75, 55, 75, 117],

    #Door
    [61 + 75 + 70, 27, 75, 145],

    #Second floor
    [36, 177 + 55, 36, 96],
    [36 + 36 + 40, 177 + 55, 36, 96],
    [(L-75)/2, 177 + 55, 75, 96],
    [L - 36 - 40, 177 + 55, 36, 96],
    [L - 2*(36 + 40), 177 + 55, 36, 96],

    #Third floor
    [112.5, 55 + 177 + 153, 112.5, 96],
    [L - 65 - 75, 55 + 177 + 153, 75, 96],

]



with pygmsh.occ.Geometry() as geom:
    rectangle = geom.add_rectangle([0,0,0], L, H)

    obstacle_list = list()
    for (x, y, L_w, H_w) in window_list:
        obstacle_list.append(
            geom.add_rectangle([x, y, 0], L_w, H_w)
        )
    geom_body = geom.boolean_difference(rectangle, obstacle_list)
    geom.synchronize()

    markers = {
        'body': 1,
        'floor': 2,
        'roof': 3,
        'wall': 4,
        'obstacle': 5
    }

    boundary_list = {
        'floor': list(),
        'roof': list(),
        'wall': list(),
        'obstacle': list()
    }

    volumes = gmsh.model.getEntities(dim=gdim) #Returns all elements of dimension "dim" as list of tuples: (dim, element_id)
    gmsh.model.addPhysicalGroup(volumes[0][0], [volumes[0][1]], markers['body']) #Dimension, [element_id, ...], marker_int

    #These two commands get the exact same thing
    boundaries = gmsh.model.getEntities(dim=fdim)
    for boundary in boundaries:
        c_m = gmsh.model.occ.getCenterOfMass(*boundary)
        if np.isclose(c_m[1], 0):
            boundary_list['floor'].append(boundary[1])
        elif np.isclose(c_m[1],H):
            boundary_list['roof'].append(boundary[1])
        elif np.isclose(c_m[0],0) or np.isclose(c_m[0],L):
            boundary_list['wall'].append(boundary[1])
        else:
            boundary_list['obstacle'].append(boundary[1])

    for (name, b_list) in boundary_list.items():
        gmsh.model.addPhysicalGroup(fdim, b_list, markers[name])
        gmsh.model.setPhysicalName(fdim, markers[name], name)

    #Figures out the mesh sizes
    distance_field = gmsh.model.mesh.field.add('Distance')
    gmsh.model.mesh.field.setNumbers(distance_field, 'EdgesList', boundary_list['obstacle'])
    threshold_field = gmsh.model.mesh.field.add('Threshold')
    gmsh.model.mesh.field.setNumber(threshold_field, 'IField', distance_field)
    gmsh.model.mesh.field.setNumber(threshold_field, 'SizeMin', size_min)
    gmsh.model.mesh.field.setNumber(threshold_field, 'SizeMax', size_max)
    gmsh.model.mesh.field.setNumber(threshold_field, 'DistMin', dist_min)
    gmsh.model.mesh.field.setNumber(threshold_field, 'DistMax', dist_max)
    gmsh.model.mesh.field.setAsBackgroundMesh(threshold_field)
    
   
    meshio_mesh = geom.generate_mesh()
    gmsh.model.mesh.setOrder(element_degree)

    mesh_comm = MPI.COMM_WORLD
    model_rank = 0
    mesh_data = gmshio.model_to_mesh(gmsh.model, mesh_comm, model_rank, gdim=gdim)
    msh = mesh_data.mesh


from plot_util import plot_iteration, plot_space

degree = 1
V = fem.functionspace(msh, ("Lagrange", degree, (gdim,)))

plot_space('msh.svg', V)


#Sets the boundary conditions

def bottom_boundary(x):
    return np.isclose(x[1], 0)

def traction_boundary(x):
    return np.apply_along_axis(lambda p: float(np.isclose(p[1], H)) * np.array([T, 0], dtype=float), 1, x.T).T

noslip_func = fem.Function(V)
facets = locate_entities_boundary(msh, 1, bottom_boundary)
bc = dirichletbc(noslip_func, locate_dofs_topological(V, 1, facets))


def epsilon(u):
    return ufl.sym(
        ufl.grad(u)
    )  # Equivalent to 0.5*(ufl.nabla_grad(u) + ufl.nabla_grad(u).T)


def sigma(u):
    return lamier_lambda * ufl.nabla_div(u) * ufl.Identity(len(u)) + 2 * lamier_mu * epsilon(u)

f = fem.Constant(msh, default_scalar_type((0, -unit_force)))

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
a_prob = ufl.inner(sigma(u), epsilon(v)) * ufl.dx
L_prob = ufl.dot(f, v) * ufl.dx

problem = LinearProblem(
    a_prob,
    L_prob,
    bcs=[bc],
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="linear_elasticity",
)

uh = problem.solve()

tensor_space = fem.functionspace(msh, ("Lagrange", element_degree, (4,))) # For plotting
img = plot_iteration(
        [
            (uh, V, (2, np.linalg.norm), '||u||'),
            (uh, V, (2, lambda x: x[0]), 'ux'),
            (uh, V, (2, lambda x: -x[1]), 'uy'),
        ],
        color_scheme = 'magma',
        do_contour = False,
        do_labelling = True
)
img.save('disp.png')

img = plot_iteration(
    [
        (sigma(uh), tensor_space, (4, np.linalg.norm), '||σ||'),
        (sigma(uh), tensor_space, (4, lambda x: x[0]), 'σx'),
        (sigma(uh), tensor_space, (4, lambda x: x[3]), 'σy'),
        (sigma(uh), tensor_space, (4, lambda x: x[1]), 'σxy'),
    ]
)
img.save('stress.png')

vm_lambda = lambda sx, sy, sxy: np.sqrt(sx**2 - sx*sy + sy**2 + 3*sxy**2 )
img = plot_iteration(
    [
        (sigma(uh), tensor_space, (4, lambda tensor: vm_lambda(tensor[0], tensor[3], tensor[1])), '||σ vm||'),
    ]
)
img.save('von_mises.png')