#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
#@File        :pose_utils.py
#@Date        :2022/11/29 14:58:27
#@Author      :zerui chen
#@Contact     :zerui.chen@inria.fr

import torch
from torch.nn import functional as F


def soft_argmax(heatmaps, num_joints):
    heatmap_size = [64, 64, 64]
    depth_dim = heatmaps.shape[1] // num_joints
    H_heatmaps = heatmaps.shape[2]
    W_heatmaps = heatmaps.shape[3]
    heatmaps = heatmaps.reshape((-1, num_joints, depth_dim * H_heatmaps * W_heatmaps))
    heatmaps = F.softmax(heatmaps, 2)
    confidence, _ = torch.max(heatmaps, 2)
    heatmaps = heatmaps.reshape((-1, num_joints, depth_dim, H_heatmaps, W_heatmaps))

    accu_x = heatmaps.sum(dim=(2, 3))
    accu_y = heatmaps.sum(dim=(2, 4))
    accu_z = heatmaps.sum(dim=(3, 4))

    accu_x = accu_x * torch.arange(heatmap_size[1]).float().cuda()[None, None, :]
    accu_y = accu_y * torch.arange(heatmap_size[0]).float().cuda()[None, None, :]
    accu_z = accu_z * torch.arange(heatmap_size[2]).float().cuda()[None, None, :]

    accu_x = accu_x.sum(dim=2, keepdim=True)
    accu_y = accu_y.sum(dim=2, keepdim=True)
    accu_z = accu_z.sum(dim=2, keepdim=True)

    coord_out = torch.cat((accu_x, accu_y, accu_z), dim=2)

    return coord_out, confidence


def decode_volume(heatmaps, center3d, cam_intr):
    image_size = 256
    heatmap_size = 64
    depth_dim = 0.28
    hm_pred = heatmaps.clone()
    hm_pred[:, :, 0] *= (image_size // heatmap_size)
    hm_pred[:, :, 1] *= (image_size // heatmap_size)
    hm_pred[:, :, 2] = (hm_pred[:, :, 2] / heatmap_size * 2 - 1) * depth_dim + center3d[:, [2]]

    fx = cam_intr[:, 0, 0].unsqueeze(1)
    fy = cam_intr[:, 1, 1].unsqueeze(1)
    cx = cam_intr[:, 0, 2].unsqueeze(1)
    cy = cam_intr[:, 1, 2].unsqueeze(1)

    cam_x = ((hm_pred[:, :, 0] - cx) / fx * hm_pred[:, :, 2]).unsqueeze(2)
    cam_y = ((hm_pred[:, :, 1] - cy) / fy * hm_pred[:, :, 2]).unsqueeze(2)
    cam_z = hm_pred[:, :, [2]]
    cam_coords = torch.cat([cam_x, cam_y, cam_z], 2)

    return cam_coords