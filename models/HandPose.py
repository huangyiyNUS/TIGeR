from models.base_utils.resnet import ResNetBackbone
from models.base_utils.unet import UNet
from models.mano_utils.inverse_kinematics import ik_solver_mano

import torch
from torch.nn import functional as F
import torch.nn as nn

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

class ConvHead(nn.Module):
    def __init__(self, feat_dims, kernel=3, stride=1, padding=1, bnrelu_final=True):
        super().__init__()
        layers = []
        for i in range(len(feat_dims)-1):
            layers.append(nn.Conv2d(in_channels=feat_dims[i], out_channels=feat_dims[i + 1], kernel_size=kernel, stride=stride, padding=padding))
        # Do not use BN and ReLU for final estimation
        if i < len(feat_dims) - 2 or (i == len(feat_dims) - 2 and bnrelu_final):
            layers.append(nn.BatchNorm2d(feat_dims[i + 1]))
            layers.append(nn.ReLU(inplace=True))
        self.layers = nn.Sequential(*layers) 

    def forward(self, inp):
        return self.layers(inp)

class HandPose(nn.Module):
    def __init__(self):
        super(HandPose, self).__init__()
        self.backbone = ResNetBackbone(18)
        self.dim_backbone_feat = 512
        self.neck = UNet(self.dim_backbone_feat, 256, 3)
        self.volume_head = ConvHead([256, 21 * 64], kernel=1, stride=1, padding=0, bnrelu_final=False)
        self.volume_head_obj = ConvHead([256, 1 * 64], kernel=1, stride=1, padding=0, bnrelu_final=False)

        self.loss_l2 = torch.nn.MSELoss()
    
    def forward(self, inputs, targets, metas=None):
        input_img = inputs['img']
        prior = inputs['prior']
        rot = inputs['rot']
        trans = inputs['trans']
        hand_center = metas['hand_center_3d']

        backbone_feat = self.backbone(input_img)
        hm_feat = self.neck(backbone_feat)
        hm_pred = self.volume_head(hm_feat)
        hm_pred, hm_conf = soft_argmax(hm_pred, 21)
        volume_joint_preds = decode_volume(hm_pred, metas['hand_center_3d'], inputs['camera'])
        
        hm_obj_pred = self.volume_head_obj(hm_feat)
        obj_hm_pred, obj_hm_conf = soft_argmax(hm_obj_pred, 1)
        volume_trans_preds = decode_volume(obj_hm_pred, metas['hand_center_3d'], inputs['camera'])
        
        targets['hand_joints_3d'] = targets['hand_joints_3d']
        hand_pose_results = ik_solver_mano(None, volume_joint_preds[:, :21]) # verts, joints, shape, pose, global_trans, rot_center, vis, mean_pose

        targets['obj_trans'] = trans.cuda().unsqueeze(1)
        vis_pred = torch.matmul(prior, rot) + volume_trans_preds
        vis_gt = torch.matmul(prior, rot) + trans.unsqueeze(1)

        preds = {
            'hand_joints_3d': volume_joint_preds[:, :21],
            'pose_feat': hand_pose_results['pose'],
            'hand_verts': hand_pose_results['verts'],
            'hand_joints': hand_pose_results['joints'],
            'obj_trans': volume_trans_preds,
            'vis_gt': vis_gt,
            'vis_pred': vis_pred
        }

        loss = self.compute_loss(targets, preds)
        
        return preds, loss
    
    def compute_loss(self, targets, preds):
        volume_joint_preds = preds['hand_joints_3d']
        volume_joint_targets = targets['hand_joints_3d']
        joint_loss = self.loss_l2(volume_joint_preds, volume_joint_targets)
        trans_loss = self.loss_l2(preds['obj_trans'], targets['obj_trans'])
        loss = {
            'volume_joint': joint_loss,
            'trans_loss': trans_loss
        }
        return loss

    def compute_mano_loss(self, targets, preds):
        vol_loss = self.loss_l2(preds['hand_joints_3d'], targets['hand_joints_3d'].cuda())
        vert_loss = self.loss_l2(preds['hand_verts'], targets['hand_verts'].cuda())
        jtr_loss = self.loss_l2(preds['hand_joints'], targets['hand_jtr'].cuda())
        trans_loss = self.loss_l2(preds['obj_trans'], targets['obj_trans'].cuda())

        loss = {
            'vol_loss': vol_loss,
            'vert_loss': vert_loss,
            'jtr_loss': jtr_loss,
            'trans_loss': trans_loss
        }
        return loss


    def recontrust(self, inputs, targets, metas=None):
        input_img = inputs['img']
        prior = inputs['prior']
        rot = inputs['rot']
        trans = inputs['trans']
        hand_center = metas['hand_center_3d']

        backbone_feat = self.backbone(input_img)
        hm_feat = self.neck(backbone_feat)
        hm_pred = self.volume_head(hm_feat)
        hm_pred, hm_conf = soft_argmax(hm_pred, 21)
        volume_joint_preds = decode_volume(hm_pred, metas['hand_center_3d'], inputs['camera'])
        
        hm_obj_pred = self.volume_head_obj(hm_feat)
        obj_hm_pred, obj_hm_conf = soft_argmax(hm_obj_pred, 1)
        volume_trans_preds = decode_volume(obj_hm_pred, metas['hand_center_3d'], inputs['camera'])
        
        targets['hand_joints_3d'] = targets['hand_joints_3d']
        hand_pose_results = ik_solver_mano(None, volume_joint_preds[:, :21]) # verts, joints, shape, pose, global_trans, rot_center, vis, mean_pose

        targets['obj_trans'] = trans.cuda().unsqueeze(1)
        vis_pred = torch.matmul(prior, rot) + volume_trans_preds
        vis_gt = torch.matmul(prior, rot) + trans.unsqueeze(1)

        preds = {
            'hand_joints_3d': volume_joint_preds[:, :21],
            'pose_feat': hand_pose_results['pose'],
            'hand_verts': hand_pose_results['verts'],
            'hand_joints': hand_pose_results['joints'],
            'obj_trans': volume_trans_preds,
            'vis_gt': vis_gt,
            'vis_pred': vis_pred
        }

        loss = self.compute_mano_loss(targets, preds)
        
        return preds, loss