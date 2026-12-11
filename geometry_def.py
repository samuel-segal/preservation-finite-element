import numpy as np




L = 487
H = 526

masonry_body = np.array([0, 0, L, H])

#BLX BLY, W, H
window_values = np.array([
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

])

gable_lift_rect = np.array([0, H, 338, 27])

roof_gable = np.array([0, H+gable_lift_rect[3], gable_lift_rect[2], 97])

total_length = L
total_height = roof_gable[1] + roof_gable[3]


x_vals = np.concatenate((window_values[:, 0], window_values[:, 0] + window_values[:, 2]))
x_vals = np.unique(x_vals)
x_vals.sort()


def is_in_wall(x, y):
    if x >= 0 and x <= L and y >= 0 and y <= H:
        #In wall
        for window in window_values:
            if x >= window[0] and x <= window[0] + window[2]\
            and y >= window[1] and y <= window[1] + window[3]:
                return False
        return True
    elif x >= gable_lift_rect[0] and x <= gable_lift_rect[0] + gable_lift_rect[2]\
        and y >= gable_lift_rect[1] and y <= gable_lift_rect[1] + gable_lift_rect[3]:
        #In gable lift
        return True
    elif x >= roof_gable[0] and x < roof_gable[0] + roof_gable[2]\
        and y > roof_gable[1] and y - roof_gable[1]< np.tan(np.deg2rad(30)) * (-np.abs(x-roof_gable[2]/2)+roof_gable[2]/2):
        #In gable
        return True
    else:
        return False


def is_in_wall_absolute(x, y):
    if x >= 0 and x <= L and y >= 0 and y <= H:
        #In wall
        
        return True
    elif x >= gable_lift_rect[0] and x <= gable_lift_rect[0] + gable_lift_rect[2]\
        and y >= gable_lift_rect[1] and y <= gable_lift_rect[1] + gable_lift_rect[3]:
        #In gable lift
        return True
    elif x >= roof_gable[0] and x < roof_gable[0] + roof_gable[2]\
        and y > roof_gable[1] and y - roof_gable[1]< np.tan(np.deg2rad(30)) * (-np.abs(x-roof_gable[2]/2)+roof_gable[2]/2):
        #In gable
        return True
    else:
        return False

is_in_wall = np.vectorize(is_in_wall)
is_in_wall_absolute = np.vectorize(is_in_wall_absolute)

def get_effective_width(y, N, absolute=False):
    x_points = np.linspace(0, total_length, N)
    wall_ind = (is_in_wall_absolute if absolute else is_in_wall)(x_points,  y)
    dL = total_length / N
    num_points = np.sum(wall_ind)
    return num_points * dL

get_effective_width = np.vectorize(get_effective_width)

def get_effective_height(x, N, absolute=False):
    y_points = np.linspace(0, total_height, N)
    wall_ind = (is_in_wall_absolute if absolute else is_in_wall)(x, y_points)
    dH = total_height / N
    num_points = np.sum(wall_ind)
    return num_points * dH

#This is monstrously inefficient
#But I don't want to take the time to code it properly
get_effective_height = np.vectorize(get_effective_height)   
 

if __name__ == '__main__':
    #Area calcs for verification
    window_area_sum = np.sum(
        np.apply_along_axis(lambda x: x[2] * x[3], 1, window_values)
    )
    area = L * H + gable_lift_rect[2] * gable_lift_rect[3] + 0.5 * roof_gable[2] * roof_gable[3]
    window_percentage = window_area_sum / area
    net_area = area - window_area_sum

    print(f'{window_percentage=}')

    #Do plotting
    from matplotlib.patches import Rectangle
    import matplotlib.pyplot as plt

    ax = plt.axes()
    ax.add_patch(
        Rectangle(masonry_body[0:2].tolist(), masonry_body[2], masonry_body[3], fill=False)
    )
    for row in window_values:
        # print(row)
        ax.add_patch(
            Rectangle(row[0:2].tolist(), row[2], row[3], fill=False)
        )
    plt.show()
    plt.close()

    x = np.linspace(0, total_length, 1000)
    y = np.linspace(0, total_height, 1000)
    X, Y = np.meshgrid(x, y)
    ind = is_in_wall(X, Y)


    ax = plt.axes()
    ax.set_aspect('equal')
    ax.set_xlabel('X (in)')
    ax.set_ylabel('Y (in)')
    ax.scatter(X[ind], Y[ind], color='red')
    plt.show()

    fig, (ax1, ax2) = plt.subplots(2)
    eff_height = get_effective_height(x, 1000)
    eff_width = get_effective_width(y, 1000)

    ax1.set_ylim(bottom=0, top=np.max(eff_height)*1.1)
    ax1.set_xlabel('X (in)')
    ax1.set_ylabel('Eff Height')
    ax1.plot(x, eff_height)

    ax2.set_ylim(bottom=0, top=np.max(eff_width)*1.1)
    ax2.set_xlabel('Y (in)')
    ax2.set_ylabel('Eff Width (in)')
    ax2.plot(y, eff_width)

    plt.show()

    fig, (ax1, ax2) = plt.subplots(2)
    eff_height = get_effective_height(x, 1000, absolute=True)
    eff_width = get_effective_width(y, 1000, absolute=True)

    ax1.set_ylim(bottom=0, top=np.max(eff_height)*1.1)
    ax1.set_xlabel('X (in)')
    ax1.set_ylabel('Absolute Height (in)')
    ax1.plot(x, eff_height)

    ax2.set_ylim(bottom=0, top=np.max(eff_width)*1.1)
    ax2.set_xlabel('Y (in)')
    ax2.set_ylabel('Absolute Width (in)')
    ax2.plot(y, eff_width)

    plt.show()