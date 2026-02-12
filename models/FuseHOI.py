import torch
from torch.nn import functional as F
import torch.nn as nn
from vis.visual import visualize, hand_visualize
import os
from models.base_utils.atlasnet import AtlasNet, ChamferLoss
import numpy as np
from scipy.spatial import cKDTree as KDTree
from models.freeze import rec_freeze

def joint_eval(shape_result, pose_result, inputs, targets):
    bs = shape_result['rec_pc'].shape[0]
    obj_verts = shape_result['rec_pc'] + pose_result['obj_trans']
    gt_obj_verts = shape_result['vis_gt'] + inputs['trans'].unsqueeze(1)

    hand_verts = pose_result['hand_verts']
    gt_hand_verts = targets['hand_verts']

    pred_mano_joint = pose_result['hand_joints_3d']
    gt_mano_joint = targets['hand_joints_3d']

    chamfer_objs = []
    fscore_obj_5s = []
    fscore_obj_10s = []
    chamfer_hands = []
    fscore_hand_1s = []
    fscore_hand_5s = []
    mano_joint = []

    for i in range(0, bs):
        np_obj_verts = obj_verts[i].cpu().detach().numpy() * 100.
        np_gt_obj_verts = gt_obj_verts[i].cpu().detach().numpy() * 100.
        np_hand_verts = hand_verts[i].cpu().detach().numpy() * 100.
        np_gt_hand_verts = gt_hand_verts[i].cpu().detach().numpy() * 100.
        np_pred_mano_joint = pred_mano_joint[i].cpu().detach().numpy()
        np_gt_mano_joint = gt_mano_joint[i].cpu().detach().numpy()

        mano_joint_err = np.mean(np.linalg.norm(np_pred_mano_joint - np_gt_mano_joint, axis=1)) * 1000.
        mano_joint.append(mano_joint_err)

        gen_points_kd_tree = KDTree(np_hand_verts)
        one_distances, one_vertex_ids = gen_points_kd_tree.query(np_gt_hand_verts)
        gt_to_gen_chamfer = np.mean(np.square(one_distances))
        gt_points_kd_tree = KDTree(np_gt_hand_verts)
        two_distances, two_vertex_ids = gt_points_kd_tree.query(np_hand_verts)
        gen_to_gt_chamfer = np.mean(np.square(two_distances))
        chamfer_hand = gt_to_gen_chamfer + gen_to_gt_chamfer
        chamfer_hands.append(chamfer_hand)

        threshold = 0.1 # 1 mm
        precision_1 = np.mean(one_distances < threshold).astype(np.float32)
        precision_2 = np.mean(two_distances < threshold).astype(np.float32)
        fscore_hand_1 = 2 * precision_1 * precision_2 / (precision_1 + precision_2 + 1e-7)
        threshold = 0.5 # 5 mm
        precision_1 = np.mean(one_distances < threshold).astype(np.float32)
        precision_2 = np.mean(two_distances < threshold).astype(np.float32)
        fscore_hand_5 = 2 * precision_1 * precision_2 / (precision_1 + precision_2 + 1e-7)
        fscore_hand_1s.append(fscore_hand_1)
        fscore_hand_5s.append(fscore_hand_5)

        gen_points_kd_tree = KDTree(np_obj_verts)
        one_distances, one_vertex_ids = gen_points_kd_tree.query(np_gt_obj_verts)
        gt_to_gen_chamfer = np.mean(np.square(one_distances))
        gt_points_kd_tree = KDTree(np_gt_obj_verts)
        two_distances, two_vertex_ids = gt_points_kd_tree.query(np_obj_verts)
        gen_to_gt_chamfer = np.mean(np.square(two_distances))
        chamfer_obj = gt_to_gen_chamfer + gen_to_gt_chamfer
        chamfer_objs.append(chamfer_obj)

        threshold = 0.5 # 5 mm
        precision_1 = np.mean(one_distances < threshold).astype(np.float32)
        precision_2 = np.mean(two_distances < threshold).astype(np.float32)
        fscore_obj_5 = 2 * precision_1 * precision_2 / (precision_1 + precision_2 + 1e-7)
        threshold = 1.0 # 10 mm
        precision_1 = np.mean(one_distances < threshold).astype(np.float32)
        precision_2 = np.mean(two_distances < threshold).astype(np.float32)
        fscore_obj_10 = 2 * precision_1 * precision_2 / (precision_1 + precision_2 + 1e-7)
        fscore_obj_5s.append(fscore_obj_5)
        fscore_obj_10s.append(fscore_obj_10)

    eval_ = {
        'chamfer_obj': chamfer_objs,
        'fscore_obj_5': fscore_obj_5s,
        'fscore_obj_10': fscore_obj_10s,
        'chamfer_hand': chamfer_hands,
        'fscore_hand_1': fscore_hand_1s,
        'fscore_hand_5': fscore_hand_5s,
        'mano_joint': mano_joint
    } 
    return eval_


def joint_test(cfg, fig, pose_model, shape_model, inputs, targets, metas, sample_idx):
    shape_result, _ = shape_model.module.recontrust(inputs, metas)
    pose_result, _ = pose_model.module.recontrust(inputs, targets, metas)
    obj_verts = shape_result['rec_pc']
    gt_obj_verts = shape_result['vis_gt']
    obj_center = pose_result['obj_trans']
    obj_verts = obj_verts + obj_center
    gt_obj_verts = gt_obj_verts + inputs['trans'].unsqueeze(1)

    # for i in range(0, cfg.test_batch_size):
    #     recon = obj_verts[i]
    #     gt_obj = gt_obj_verts[i]
    #     pred_obj_points_path = os.path.join(cfg.result_dir, 'obj_pc', str(sample_idx[i]) + '_obj.pth')
    #     torch.save(recon, pred_obj_points_path)

    #     # pred_obj_points_path = os.path.join(cfg.result_dir, 'obj_pc_gt', str(sample_idx[i]) + '_obj.pth')
    #     # torch.save(gt_obj, pred_obj_points_path)

    # pose_result['vis_pred'] = obj_verts
    # vis_path = cfg.vis_dir_test + "/test_{}.jpg".format(sample_idx[0])
    # hand_visualize(vis_path, fig, inputs, targets, pose_result)
    eval_ = joint_eval(shape_result, pose_result, inputs, targets)
    return eval_

class FuseHOI(nn.Module):
    def __init__(self, pose_model, shape_model):
        super(FuseHOI, self).__init__()
        self.shape_block = shape_model
        self.pose_block = pose_model
        self.chamfer = ChamferLoss()
    
    def forward(self, inputs, targets, metas):
        shape_result, shape_loss = self.shape_block.module.recontrust(inputs, metas)
        pose_result, pose_loss = self.pose_block.module.recontrust(inputs, targets, metas)
        obj_center = pose_result['obj_trans']

        pred = {
            'vis_pred': shape_result['rec_pc'] + obj_center,
            'hand_joints_3d': pose_result['hand_joints_3d'],
            'vis_gt': shape_result['vis_gt'] + inputs['trans'].unsqueeze(1),
            'hand_verts': pose_result['hand_verts'],
            'hand_joints': pose_result['hand_joints']
        }

        labels = {
            'gt_pc': shape_result['vis_gt'] + inputs['trans'].unsqueeze(1)
        }

        loss = self.compute_loss(labels, pred)
        for k,v in shape_loss.items():
            loss[k] = v
        for k,v in pose_loss.items():
            loss[k] = v
        return pred, loss
    
    def compute_loss(self, labels, pred):
        pred_trans = pred['vis_pred'].mean(1)
        gt_trans = labels['gt_pc'].mean(1)

        trans_loss = nn.MSELoss()(pred_trans, gt_trans)
        chamfer_loss = self.chamfer(pred['vis_pred'], labels['gt_pc'])

        loss = {
            'r_trans_loss' : trans_loss,
            'r_chamfer_loss' : chamfer_loss
        }

        return loss