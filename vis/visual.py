import torch
import numpy as np
from matplotlib import pyplot as plt

from vis.visual_utils import visualize_joints_2d, plot_points, add_hand_obj_meshes, add_scatter_proj, add_joints_proj

def visualize(
    save_img_path,
    fig,
    inputs,
    targets,
    preds,
    gSDF=None
):
    batch_nb = min(4, inputs['img'].shape[0])
    row_factor = 1
    col_nb = 5

    batch_image = inputs['img'].permute(0, 2, 3, 1).cpu().detach().numpy()
    batch_mask = preds['mask'].cpu().detach().numpy()
    batch_prior_objverts = inputs['prior'].cpu().detach().numpy()

    batch_gt_objverts = preds['vis_gt'].cpu().detach().numpy()
    batch_gt_uvd = (preds['uvd2']).cpu().detach().numpy()

    batch_pred_objverts = preds['rec_pc'].cpu().detach().numpy()
    batch_atlas_objverts = preds['atlas_pc'].cpu().detach().numpy()
    batch_pred_uvd = (preds['coord_out2'] * 4).cpu().detach().numpy()

    for row_idx in range(batch_nb):
        input_img = batch_image[row_idx] + 0.5
        pred_mask = batch_mask[row_idx]

        prior_objverts = batch_prior_objverts[row_idx]

        gt_objects = batch_gt_objverts[row_idx]
        gt_uvd = batch_gt_uvd[row_idx]
        
        pred_objverts = batch_pred_objverts[row_idx]
        atlas_objverts = batch_atlas_objverts[row_idx]
        pred_uvd = batch_pred_uvd[row_idx]

        # first col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 1
        )
        plot_points(gt_uvd, ax, c='g')
        ax.imshow(input_img)
        ax.axis("off")

        # second col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 2
        )
        plot_points(pred_uvd, ax, c='r')
        ax.imshow(input_img)
        ax.axis("off")

        # third col
        ax = fig.add_subplot(
            batch_nb * row_factor,
            col_nb,
            row_idx * row_factor * col_nb + 3,
            projection="3d",
        )
        add_hand_obj_meshes(
            ax,
            pred_objpoints3d=pred_objverts,
            gt_objpoints3d=atlas_objverts
        )

        # forth col
        ax = fig.add_subplot(
            batch_nb * row_factor, 
            col_nb, 
            row_idx * row_factor * col_nb + 4,
            projection="3d",
        )
        add_hand_obj_meshes(
            ax,
            pred_objpoints3d=gt_objects,
        )

        # fifth col
        if gSDF is not None:
            gSDF_verts = gSDF[row_idx]
            ax = fig.add_subplot(
                batch_nb * row_factor, 
                col_nb, 
                row_idx * row_factor * col_nb + 5,
                projection="3d",
            )
            add_hand_obj_meshes(
                ax,
                pred_objpoints3d=gSDF_verts,
            )
        else:
            ax = fig.add_subplot(
                batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 5
            )
            ax.imshow(pred_mask)
            ax.axis("off")
        # add_scatter_proj(ax, gt_objects, gt_objects, proj="z")

    plt.savefig(save_img_path, dpi=100)
    plt.clf()
    # plt.close(fig)

def hand_visualize(
    save_img_path,
    fig,
    inputs,
    targets,
    preds
):
    batch_nb = min(4, inputs['img'].shape[0])
    row_factor = 1
    col_nb = 5

    batch_image = inputs['img'].permute(0, 2, 3, 1).cpu().detach().numpy()
    batch_gt_joints = targets['hand_jtr'].cpu().detach().numpy()
    batch_pred_joints = preds['hand_joints_3d'].cpu().detach().numpy()
    batch_gt_objverts = preds['vis_gt'].cpu().detach().numpy()
    batch_objverts = preds['vis_pred'].cpu().detach().numpy()
    
    batch_hand_verts = preds['hand_verts'].cpu().detach().numpy()
    batch_hand_joints = preds['hand_joints'].cpu().detach().numpy()
    batch_gt_hand_verts = targets['hand_verts'].cpu().detach().numpy()

    for row_idx in range(batch_nb):
        input_img = batch_image[row_idx] + 0.5
        gt_joints3d = batch_gt_joints[row_idx]
        pred_joints3d = batch_pred_joints[row_idx]
        gt_objpoints3d = batch_gt_objverts[row_idx]
        pred_objpoints3d = batch_objverts[row_idx]

        hand_verts = batch_hand_verts[row_idx]
        hand_joints = batch_hand_joints[row_idx]
        gt_hand_verts = batch_gt_hand_verts[row_idx]

        # first col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 1
        )
        ax.imshow(input_img)
        ax.axis("off")

        # second col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 2
        )
        add_joints_proj(ax, gt_joints3d, hand_joints, proj="z")
        add_scatter_proj(ax, gt_objpoints3d, pred_objpoints3d, proj="z")
        add_scatter_proj(ax, gt_hand_verts, hand_verts, proj="z")

        # third col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 3
        )
        add_joints_proj(ax, gt_joints3d, hand_joints, proj="x")
        add_scatter_proj(ax, gt_objpoints3d, pred_objpoints3d, proj="x")
        add_scatter_proj(ax, gt_hand_verts, hand_verts, proj="x")

        # forth col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 4
        )
        add_joints_proj(ax, hand_joints, gt_joints3d, proj="z")

        # fifth col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 5
        )
        add_joints_proj(ax, hand_joints, gt_joints3d, proj="x")

    plt.savefig(save_img_path, dpi=100)
    plt.clf()

def visualize_trans(
    save_img_path,
    fig,
    inputs,
    targets,
    preds
):
    batch_nb = min(4, inputs['img'].shape[0])
    row_factor = 1
    col_nb = 5

    batch_image = inputs['img'].permute(0, 2, 3, 1).cpu().detach().numpy()
    batch_mask = preds['mask'].cpu().detach().numpy()
    batch_prior_objverts = inputs['prior'].cpu().detach().numpy()

    batch_gt_objverts = preds['vis_gt'].cpu().detach().numpy() * 100
    batch_pred_objverts = preds['rec_pc'].cpu().detach().numpy() * 100

    for row_idx in range(batch_nb):
        input_img = batch_image[row_idx] + 0.5
        pred_mask = batch_mask[row_idx]

        gt_objects = batch_gt_objverts[row_idx]
        pred_objverts = batch_pred_objverts[row_idx]

        # first col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 1
        )
        ax.imshow(input_img)
        ax.axis("off")

        # second col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 2
        )
        ax.imshow(input_img)
        ax.axis("off")

        # third col
        ax = fig.add_subplot(
            batch_nb * row_factor,
            col_nb,
            row_idx * row_factor * col_nb + 3,
            projection="3d",
        )
        add_hand_obj_meshes(
            ax,
            pred_objpoints3d=pred_objverts,
        )

        # forth col
        ax = fig.add_subplot(
            batch_nb * row_factor, 
            col_nb, 
            row_idx * row_factor * col_nb + 4,
            projection="3d",
        )
        add_hand_obj_meshes(
            ax,
            pred_objpoints3d=gt_objects,
        )

        # fifth col
        ax = fig.add_subplot(
            batch_nb * row_factor, col_nb, row_idx * row_factor * col_nb + 5
        )
        ax.imshow(pred_mask)
        ax.axis("off")
        # add_scatter_proj(ax, gt_objects, gt_objects, proj="z")

    plt.savefig(save_img_path, dpi=100)
    plt.clf()
    # plt.close(fig)

def visual_eval(fig, input_img, pred_obj, gSDF_obj, gt_obj, save_img_path):
    input_img = input_img.cpu().detach().numpy()
    pred_obj = pred_obj.cpu().detach().numpy()
    gSDF_obj = gSDF_obj.view(np.ndarray)
    gt_obj = gt_obj.cpu().detach().numpy()

    ax = fig.add_subplot(
        1, 3, 1
    )
    ax.imshow(input_img)
    ax.axis("off")

    ax = fig.add_subplot(
        1, 3, 2, projection="3d",
    )
    add_hand_obj_meshes(
        ax,
        pred_objpoints3d=pred_obj,
        gt_objpoints3d=gt_obj
    )

    ax = fig.add_subplot(
        1, 3, 3, projection="3d",
    )
    add_hand_obj_meshes(
        ax,
        pred_objpoints3d=gSDF_obj,
        gt_objpoints3d=gt_obj
    )

    plt.savefig(save_img_path, dpi=100)
    plt.clf()