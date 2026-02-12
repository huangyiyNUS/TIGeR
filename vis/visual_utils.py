from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import LightSource
import numpy as np

def _draw2dseg(ax, annot, idx1, idx2, c="r", alpha=1, linewidth=1):
    ax.plot(
        [annot[idx1, 0], annot[idx2, 0]],
        [annot[idx1, 1], annot[idx2, 1]],
        c=c,
        alpha=alpha,
        linewidth=linewidth,
    )

def _draw2djoints(ax, annots, links, alpha=1, linewidth=1):
    colors = ["r", "m", "b", "c", "g"]

    for finger_idx, finger_links in enumerate(links):
        for idx in range(len(finger_links) - 1):
            _draw2dseg(
                ax,
                annots,
                finger_links[idx],
                finger_links[idx + 1],
                c=colors[finger_idx],
                alpha=alpha,
                linewidth=linewidth,
            )

def visualize_joints_2d(
    ax, joints, joint_idxs=True, links=None, alpha=1, scatter=True, linewidth=2
):
    if links is None:
        links = [
            (0, 1, 2, 3, 4),
            (0, 5, 6, 7, 8),
            (0, 9, 10, 11, 12),
            (0, 13, 14, 15, 16),
            (0, 17, 18, 19, 20),
        ]
    # Scatter hand joints on image
    x = joints[:, 0]
    y = joints[:, 1]
    if scatter:
        ax.scatter(x, y, 1, "r")

    # Add idx labels to joints
    for row_idx, row in enumerate(joints):
        if joint_idxs:
            plt.annotate(str(row_idx), (row[0], row[1]))
    _draw2djoints(ax, joints, links, alpha=alpha, linewidth=linewidth)
    ax.axis("equal")

def get_proj_axis(proj="z"):
    if proj == "z":
        proj_1 = 0
        proj_2 = 1
    elif proj == "y":
        proj_1 = 0
        proj_2 = 2
    elif proj == "x":
        proj_1 = 1
        proj_2 = 2
    return proj_1, proj_2

def add_joints_proj(ax, gt_keypoints, pred_keypoints, proj="z", joint_idxs=False):
    proj_1, proj_2 = get_proj_axis(proj=proj)
    if gt_keypoints is not None:
        visualize_joints_2d(
            ax,
            np.stack([gt_keypoints[:, proj_1], gt_keypoints[:, proj_2]], axis=1),
            alpha=0.2,
            joint_idxs=joint_idxs,
        )
    if pred_keypoints is not None:
        visualize_joints_2d(
            ax,
            np.stack([pred_keypoints[:, proj_1], pred_keypoints[:, proj_2]], axis=1),
            joint_idxs=joint_idxs,
        )
    ax.set_aspect("equal")

def pred_color(confidence):
    color = str(hex(int(confidence * 255))).split('x')[1].upper()
    if len(color) == 1:
        color = '0' + color
    color = '#' + color + '0000'
    return color

def plot_points(uvds, ax, c='g', confidence=None):
    point_num = uvds.shape[0]
    for i in range(point_num):
        if confidence is not None:
            color = pred_color(confidence[i])
        else:
            color = c
        ax.plot([uvds[i][0]], [uvds[i][1]], 'o', color=color, alpha=0.5)

def cam_equal_aspect_3d(ax, verts, flip_x=False):
    """
    Centers view on cuboid containing hand and flips y and z axis
    and fixes azimuth
    """
    extents = np.stack([verts.min(0), verts.max(0)], axis=1)
    sz = extents[:, 1] - extents[:, 0]
    centers = np.mean(extents, axis=1)
    maxsize = max(abs(sz))
    r = maxsize / 2
    if flip_x:
        ax.set_xlim(centers[0] + r, centers[0] - r)
    else:
        ax.set_xlim(centers[0] - r, centers[0] + r)
    # Invert y and z axis
    ax.set_ylim(centers[1] + r, centers[1] - r)
    ax.set_zlim(centers[2] - r, centers[2] + r)

LS = LightSource(azdeg=225, altdeg=90)
def add_mesh(ax, verts, faces, flip_x=False, c="b", alpha=0.5, lightsource=LS):
    ax.view_init(elev=90, azim=-90)
    mesh = Poly3DCollection(verts[faces], alpha=alpha)
    if c == "b":
        face_color = (255 / 255, 193 / 255, 193 / 255)
        edge_color = (178 / 255, 34 / 255, 34 / 255)
    elif c == "r":
        face_color = (181 / 255, 224 / 255, 255 / 255)
        edge_color = (0 / 255, 0 / 255, 182 / 255)
        # edge_color = (181 / 255, 224 / 255, 255 / 255)
    elif c == "viridis":
        face_color = plt.cm.viridis(np.linspace(0, 1, faces.shape[0]))
        edge_color = None
        edge_color = (0 / 255, 0 / 255, 112 / 255)
    elif c == "plasma":
        face_color = plt.cm.plasma(np.linspace(0, 1, faces.shape[0]))
        edge_color = None
        # edge_color = (0 / 255, 0 / 255, 112 / 255)
    else:
        face_color = c
        edge_color = c

    if lightsource is not None:
        shade = True 
        mesh = Poly3DCollection(verts[faces], alpha=alpha, shade=shade, lightsource=lightsource, facecolors=face_color, edgecolors=face_color)
    else:
        mesh = Poly3DCollection(verts[faces], alpha=alpha)
        mesh.set_edgecolor(edge_color)
        mesh.set_facecolor(face_color)

    mesh.set_edgecolor(edge_color)
    mesh.set_facecolor(face_color)
    ax.add_collection3d(mesh)
    cam_equal_aspect_3d(ax, verts, flip_x=flip_x)
    plt.tight_layout()

def add_hand_obj_meshes(
    ax,
    verts3d=None,
    faces_right=None,
    gt_objpoints3d=None,
    pred_objpoints3d=None,
    pred_objfaces=None,
):

    # visualize_joints_3d(ax, gt_batchjoints3d, joint_idxs=joint_idxs)
    # Add mano predictions
    if faces_right is not None:
        add_mesh(ax, verts3d, faces_right) 

    # Add object gt/predictions
    if pred_objpoints3d is not None:
        if pred_objfaces is not None:
            add_mesh(ax, pred_objpoints3d, pred_objfaces, c="r")
        else:
            ax.scatter(
                pred_objpoints3d[:, 0],
                pred_objpoints3d[:, 1],
                pred_objpoints3d[:, 2],
                c="r",
                alpha=0.2,
                s=3,
            )
    if gt_objpoints3d is not None:
        ax.scatter(
            gt_objpoints3d[:, 0],
            gt_objpoints3d[:, 1],
            gt_objpoints3d[:, 2],
            c="g",
            alpha=0.2,
            s=1,
        )
    else:
        gt_objpoints3d = None
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

def add_scatter_proj(ax, gt_objpoints3d, pred_objpoints3d, proj="z", s=1):
    proj_1, proj_2 = get_proj_axis(proj=proj)
    if pred_objpoints3d is not None:
        ax.scatter(
            pred_objpoints3d[:, proj_1],
            -pred_objpoints3d[:, proj_2],
            c="r",
            alpha=0.2,
            s=1,
        )
    if gt_objpoints3d is not None:
        ax.scatter(
            gt_objpoints3d[:, proj_1], -gt_objpoints3d[:, proj_2], c="g", alpha=0.1, s=2
        )
    ax.set_aspect("equal")

def add_joints_proj(ax, gt_keypoints, pred_keypoints, proj="z", joint_idxs=False):
    proj_1, proj_2 = get_proj_axis(proj=proj)
    if gt_keypoints is not None:
        visualize_joints_2d(
            ax,
            np.stack([gt_keypoints[:, proj_1], -gt_keypoints[:, proj_2]], axis=1),
            alpha=0.2,
            joint_idxs=joint_idxs,
        )
    if pred_keypoints is not None:
        visualize_joints_2d(
            ax,
            np.stack([pred_keypoints[:, proj_1], -pred_keypoints[:, proj_2]], axis=1),
            joint_idxs=joint_idxs,
        )
    ax.set_aspect("equal")