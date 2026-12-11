import io

from dolfinx.fem import Expression, Function
from dolfinx.plot import vtk_mesh
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def plot_space_matplotlib(space):
    topology, cell_types, geometry = vtk_mesh(space)

    i = 0
    vertex_list = list()
    while i < len(topology):
        num_points = topology[i]
        points_ind = topology[i+1:i+num_points+1]
        vertex_list.append(points_ind)
        i += num_points + 1

    point_list = list(map(
        lambda indices: np.array([geometry[i] for i in indices][0:3]),
        vertex_list
    ))

    plt.clf()
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    for p in point_list:
        full_polygon = np.append(p, [p[0]], axis=0)
        ax.plot(full_polygon[:, 0], full_polygon[:, 1], color='black', linewidth=0.1)
    plt.show()

def plot_space(filename, space):
    topology, cell_types, geometry = vtk_mesh(space)

    i = 0
    vertex_list = list()
    while i < len(topology):
        num_points = topology[i]
        points_ind = topology[i+1:i+num_points+1]
        vertex_list.append(points_ind)
        i += num_points + 1

    point_list = list(map(
        lambda indices: np.array([geometry[i] for i in indices][0:3]),
        vertex_list
    ))

    plt.clf()
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    for p in point_list:
        full_polygon = np.append(p, [p[0]], axis=0)
        ax.plot(full_polygon[:, 0], full_polygon[:, 1], color='black', linewidth=0.1)
    img_buf = io.BytesIO()
    plt.savefig(filename, format='svg', bbox_inches='tight', dpi=1000)
    
    
#Note this only works for triangular meshes
def ax_disp(func, space, fig, ax, do_contour=False, color_scheme='magma'):
    topology, cell_types, geometry = vtk_mesh(space)

    i = 0
    vertex_list = list()
    while i < len(topology):
        num_points = topology[i]
        points_ind = topology[i+1:i+num_points+1]
        vertex_list.append(points_ind)
        i += num_points + 1

    #For triangles specifically
    vertex_list = [x[0:3] for x in vertex_list]
    x_geometry = geometry[:, 0]
    y_geometry = geometry[:, 1]

    if do_contour:
        vals = ax.tricontourf(x_geometry, y_geometry, vertex_list, func, cmap=color_scheme)
    else:
        vals = ax.tripcolor(x_geometry, y_geometry, func, triangles=vertex_list, cmap=color_scheme)
    
    min_val = min(func)
    max_val = max(func)
    num_ticks = 3
    ticks = np.linspace(min_val, max_val, num_ticks, endpoint=True)
    
    cbar = fig.colorbar(vals, ax=ax, shrink=0.85, format="{x:.2e}")
    cbar.set_ticks(ticks)

def plot_iteration(variable_list: list[tuple], title=None, show_ax_border=False, do_contour=False, color_scheme='magma', do_labelling=True):
    """
    variable_list: list of tuples- (variable (func/expr), space, name)
    """
    
    plt.clf()
    N = len(variable_list)

    if N == 0:
        raise "Cannot plot an empty list"
    
    if N == 1:
        fig, ax = plt.subplots(len(variable_list), 1)
        axes = [ax]
    else:
        fig, axes = plt.subplots(len(variable_list), 1) 
        
    for i in range(len(variable_list)):
        ax = axes[i]
        expr, space, vec_formatter, name = variable_list[i]
        
        if type(expr) == Function:
            func = expr
        else:
            func = Function(space)
            func.interpolate(Expression(expr, space.element.interpolation_points))
        vec = func.x.array
        if vec_formatter:
            dim, func = vec_formatter
            if len(vec) % dim != 0:
                raise f"Cannot cast vector to dimension {dim}: odd parity"
            dim_vec = vec.reshape((len(vec)//dim,dim))
            vec = np.apply_along_axis(func, 1, dim_vec)

        ax_disp(vec, space, fig, ax, do_contour=do_contour, color_scheme=color_scheme)

        #Addtl ax formatting
        if do_labelling:
            ax.set_ylabel(name)
        ax.set_aspect('equal')
        if not show_ax_border:
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color('none')
    if do_labelling:
        axes[0].set_title(title)

    img_buf = io.BytesIO()
    fig.savefig(img_buf, format='png', bbox_inches='tight')
    img_buf.seek(0)
    pil_image = Image.open(img_buf)
    plt.close()
    return pil_image

def stitch_images(img_list: list[Image]):
    widths = list(map(lambda im: im.size[0], img_list))
    heights = list(map(lambda im: im.size[1], img_list))
    
    new_w = sum(widths)
    h = max(heights)
    
    final_im = Image.new('RGBA', (new_w, h))
    for i in range(len(img_list)):
        x_0 = sum(widths[:i])
        im_h = img_list[i].size[1]
        final_im.paste(img_list[i], (x_0, h-im_h))
    return final_im

#TODO Make this share more code with plot_iteration
def plot_iteration_svg(filename: str, variable_list: list[tuple], title=None, show_ax_border=False, do_contour=False, color_scheme='magma', do_labelling=True):
    plt.clf()
    N = len(variable_list)

    if N == 0:
        raise "Cannot plot an empty list"
    
    if N == 1:
        fig, ax = plt.subplots(len(variable_list), 1)
        axes = [ax]
    else:
        fig, axes = plt.subplots(len(variable_list), 1) 
        
    for i in range(len(variable_list)):
        ax = axes[i]
        expr, space, vec_formatter, name = variable_list[i]
        
        if type(expr) == Function:
            func = expr
        else:
            func = Function(space)
            func.interpolate(Expression(expr, space.element.interpolation_points))
        vec = func.x.array
        if vec_formatter:
            dim, func = vec_formatter
            if len(vec) % dim != 0:
                raise f"Cannot cast vector to dimension {dim}: odd parity"
            dim_vec = vec.reshape((len(vec)//dim,dim))
            vec = np.apply_along_axis(func, 1, dim_vec)

        ax_disp(vec, space, fig, ax, do_contour=do_contour, color_scheme=color_scheme)

        #Addtl ax formatting
        if do_labelling:
            ax.set_ylabel(name)
        ax.set_aspect('equal')
        if not show_ax_border:
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color('none')
    if do_labelling:
        axes[0].set_title(title)


    plt.savefig(filename, format='svg', bbox_inches='tight')
    plt.close()
    