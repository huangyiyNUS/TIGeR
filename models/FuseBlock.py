import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from models.attn_utils.attention import FuseMLP, CrossAttention
from models.base_utils.hrnet import HighResolutionNet
from models.base_utils.pointnet import PointNet_MSG, PointNet_MSG_Seg
from models.base_utils.recon import PC_Decoder, PC_Propagation, PC_Atten, PC_MSG, PC_FusePropagation
from models.base_utils.mask_util import BasicBlock
from models.pose_utils.projecter import xyz2uvd
from models.base_utils.atlasnet import AtlasNet, ChamferLoss
import numpy as np

# from models.HandPose import HandPose

from loss.Laplacian import prior_loss, edge_loss

def get_n_vector(b1, b2):
    yz1 = b1[:, 1:].unsqueeze(1)
    yz2 = b2[:, 1:].unsqueeze(1)
    yz = torch.det(torch.cat([yz1, yz2], dim=1)).unsqueeze(1)

    xz1 = b1[:, [0,2]].unsqueeze(1)
    xz2 = b2[:, [0,2]].unsqueeze(1)
    zx = -torch.det(torch.cat([xz1, xz2], dim=1)).unsqueeze(1)

    xy1 = b1[:, :2].unsqueeze(1)
    xy2 = b2[:, :2].unsqueeze(1)
    xy = torch.det(torch.cat([xy1, xy2], dim=1)).unsqueeze(1)

    n_vector = torch.cat([yz, zx, xy], dim=1)
    n_vector = n_vector / torch.norm(n_vector, dim=1).unsqueeze(1)

    return n_vector

class FuseBlock(nn.Module):
    def __init__(self):
        super(FuseBlock, self).__init__()
        # Visual Encoder [2, 18, 64, 64] [2, 36, 32, 32] [2, 72, 16, 16] [2, 144, 8, 8]
        self.visual_encoder = HighResolutionNet()
        self.visual_encoder.init_weights("/home/yiyao/Repos/HRNet/models/HRNet_W18_C_ssld_pretrained.pth")
        self.img_feature_num = 2048

        # Point Cloud Encoder [32, 320, 512] [32, 640, 128] [32, 1024, 1]
        self.pc_encoder = PointNet_MSG()

        # Fuse MLP
        self.attnblock1 = FuseMLP(
            bottleneck_size=2048+320, # 1024+126
            HW=64*64 # 512
        )
        self.attnblock2 = FuseMLP(
            bottleneck_size=2048+640, # 1024+270
            HW=64*64 # 128
        )
        # self.attnblock1 = CrossAttention(
        #     in_q=320, # 1024+126
        #     in_k=126, # 512
        #     emb_dim=128
        # )
        # self.attnblock2 = CrossAttention(
        #     in_q=640, # 1024+270
        #     in_k=270, # 128
        #     emb_dim=256
        # )
        self.pc_decoder = PC_FusePropagation()
        # self.atlasnet = AtlasNet()

        self.basic_channel = 270
        self.mask_decoder = BasicBlock(
            inplanes=self.basic_channel,
            planes=self.basic_channel*2,
            stride=1,
            downsample=nn.Sequential(
                nn.Conv2d(
                    self.basic_channel,
                    self.basic_channel*2,
                    kernel_size=1,
                    stride=1,
                    bias=False,
                ),
                nn.BatchNorm2d(self.basic_channel*2),
            )
        )
        self.sigmoid = nn.Sigmoid()
        self.chamfer = ChamferLoss()

        # self.handpose = HandPose()

    def get_attn_map(self, attn):
        # attn [bs, 128, 64*64]
        bs, N, HW = attn.shape
        H = int(math.sqrt(HW))
        attn_map = attn.view(bs, N, H, H)
        attn_filter = attn_map > 0.5
        attn_map = (attn_map).mean(dim=1).unsqueeze(-1)
        zero_channel = torch.zeros_like(attn_map).cuda()
        attn_map = torch.cat([attn_map, zero_channel, zero_channel], dim=-1)
        return attn_map

    def estimate_pos(self, attn):
        # attn [bs, N, H*W]
        bs, N, HW = attn.shape
        H = int(math.sqrt(HW))
        confidence, _ = torch.max(attn, 2) # [bs, N]
        attn_m = attn.view(bs, N, H, H)
        if H == 64:
            acc_x = attn_m.sum(dim=3) * torch.arange(64).float().cuda()[None, None, :]
            acc_y = attn_m.sum(dim=2) * torch.arange(64).float().cuda()[None, None, :]
        else:
            acc_x = attn_m.sum(dim=3) * torch.arange(8).float().cuda()[None, None, :]
            acc_y = attn_m.sum(dim=2) * torch.arange(8).float().cuda()[None, None, :]

        acc_x = acc_x.sum(dim=2, keepdim=True)
        acc_y = acc_y.sum(dim=2, keepdim=True)

        coord_out = torch.cat([acc_x, acc_y], dim=2) # [bs, N, 2]

        return coord_out, confidence

    def sixpose2rotmatrix(self, sixpose):
        # sixpose: [bs, 6]
        a1 = sixpose[:, :3]
        a2 = sixpose[:, 3:]
        b1 = a1 / torch.norm(a1, dim=1).unsqueeze(1)
        b2 = a2 - b1 * torch.diag(torch.matmul(b1, a2.transpose(0,1))).unsqueeze(-1)
        b2 = b2 / torch.norm(b2, dim=1).unsqueeze(1)
        b3 = get_n_vector(b1, b2)
        
        b1 = b1.unsqueeze(-1)
        b2 = b2.unsqueeze(-1)
        b3 = b3.unsqueeze(-1)
        rot_matrix = torch.cat([b1, b2, b3], dim=2)
        return rot_matrix

    def forward(self, inputs, targets, metas):
        image_crop = inputs['img']
        rot = inputs['rot'].float()
        trans = inputs['trans'].float()
        camera = inputs['camera'].float()
        prior = inputs['prior'].float()
        template = inputs['template'].float()
        # faces = inputs['faces']
        
        # prior = torch.matmul(prior, rot)
        bs = image_crop.shape[0]
        # hand_pose_loss, hand_pose_results = self.handpose(inputs, metas)

        # image encoder: get feature maps l1_img[bs, 126, 64, 64] l2_img[bs, 270, 64, 64] g_img[bs, 2048]
        g_img, l1_img, l2_img = self.visual_encoder(image_crop)

        # pc encoder: l1_pc[bs, 320, 512] l2_pc[bs, 640, 128] g_pc[bs, 1024, 1] l1_xyz[bs, 512, 3] l2_xyz[bs, 128, 3] l3_xyz[bs, 1, 3]
        l1_pc, l2_pc, g_pc, l1_xyz, l2_xyz = self.pc_encoder.forward_local(prior)
        pose1_xyz = torch.matmul(l1_xyz, rot) + trans.unsqueeze(1)
        pose2_xyz = torch.matmul(l2_xyz, rot) + trans.unsqueeze(1)
        uvd1 = xyz2uvd(pose1_xyz, camera)
        uvd2 = xyz2uvd(pose2_xyz, camera)

        # mask predictor
        pred_mask_feat = self.mask_decoder(l2_img).max(dim=1)[0]
        prob = self.sigmoid(pred_mask_feat) # [bs, 64, 64]

        # attn
        N1 = l1_pc.shape[2]
        N2 = l2_pc.shape[2]
        _, dim1, H1, W1 = l1_img.shape
        _, dim2, H2, W2 = l2_img.shape
        kv1 = torch.cat([l1_pc, g_img.unsqueeze(-1).repeat(1, 1, N1)], dim=1)
        kv2 = torch.cat([l2_pc, g_img.unsqueeze(-1).repeat(1, 1, N2)], dim=1)
        attn1 = F.softmax(self.attnblock1(kv1), dim=1).permute(0, 2, 1) # [bs, 512, H*W]
        attn2 = F.softmax(self.attnblock2(kv2), dim=1).permute(0, 2, 1) # [bs, 128, H*W]
        # attn1 = self.attnblock1(l1_pc.permute(0, 2, 1), l1_img.view(bs, dim1, H1*W1).permute(0, 2, 1)).permute(0, 2, 1) # [bs, 512, H*W]
        # attn2 = self.attnblock2(l2_pc.permute(0, 2, 1), l2_img.view(bs, dim2, H2*W2).permute(0, 2, 1)).permute(0, 2, 1) # [bs, 128, H*W]

        # project
        coord_out1, confidence1 = self.estimate_pos(attn1)
        coord_out2, confidence2 = self.estimate_pos(attn2)
        
        # cross-atten
        l1_img_hw = l1_img.view(bs, dim1, H1*W1).permute(0, 2, 1)
        l2_img_hw = l2_img.view(bs, dim2, H2*W2).permute(0, 2, 1)
        weighted_img1 = torch.matmul(attn1, l1_img_hw).permute(0, 2, 1) # [bs, 126, 512]
        weighted_img2 = torch.matmul(attn2, l2_img_hw).permute(0, 2, 1) # [bs, 270, 128]

        img_pc1 = torch.cat([l1_pc, weighted_img1], dim=1) # [bs, 320+126, 512] [bs, 446, 512]
        img_pc2 = torch.cat([l2_pc, weighted_img2], dim=1) # [bs, 640+270, 128] [bs, 910, 512]

        # rec_pc = self.pc_decoder(img_pc1, img_pc2)
        rec_pc = self.pc_decoder(img_pc1, img_pc2, l1_xyz, l2_xyz, prior)
        vis_gt = self.centerize(pose1_xyz) * 100
        rec_pc = self.centerize(rec_pc)
        rec_proj = xyz2uvd(rec_pc[:, :512] + trans.unsqueeze(1), camera)
        rec_pc = rec_pc * 100

        result = {
            'rec_pc': rec_pc,
            'coord_out1': uvd1[:, :, :2],
            'coord_out2': coord_out2,
            'confidence2': confidence2,
            'uvd1': uvd1[:, :, :2],
            'uvd2': uvd2[:, :, :2],
            'pred_mask': prob,
            "rec_proj": rec_proj[:, :, :2]
        }

        gt_mask1 = inputs['mask1'].permute(0, 2, 3, 1)[:,:,:,0]
        gt_mask2 = inputs['mask2'].permute(0, 2, 3, 1)[:,:,:,0]
        gt_mask1 = (inputs['mask1'].permute(0, 2, 3, 1)[:,:,:,0] > 0).float()
        gt_mask2 = (inputs['mask2'].permute(0, 2, 3, 1)[:,:,:,0] > 0).float()
        labels = {
            'rot': rot,
            'trans': trans,
            'vis_gt': vis_gt,
            'prior': prior*100,
            'gt_mask1': gt_mask1,
            'gt_mask2': gt_mask2
        }
        vis_mask = prob.unsqueeze(-1).repeat(1,1,1,3)

        loss = self.compute_loss(labels, result)
        # loss['hand_loss'] = hand_pose_loss
        vis_gt = self.centerize(torch.matmul(prior, rot)) * 100
        result['vis_gt'] = vis_gt
        # result['mask'] = gt_mask1.unsqueeze(-1).repeat(1,1,1,3)
        result['mask'] = gt_mask1
        result['rec_pc'] = rec_pc[:,:512,:]
        result['atlas_pc'] = rec_pc[:,512:,:]
        result['uvd2'] = uvd2[:, :, :2]
        
        return result, loss

    def recontrust(self, inputs, metas):
        image_crop = inputs['img']
        rot = inputs['rot'].float()
        trans = inputs['trans'].float()
        camera = inputs['camera'].float()
        prior = inputs['prior'].float()
        # faces = inputs['faces']
        
        bs = image_crop.shape[0]
        # prior = torch.matmul(prior, rot)
        # hand_pose_loss, hand_pose_results = self.handpose(inputs, metas)

        # image encoder: get feature maps l1_img[bs, 126, 64, 64] l2_img[bs, 270, 64, 64] g_img[bs, 2048]
        g_img, l1_img, l2_img = self.visual_encoder(image_crop)

        # pc encoder: l1_pc[bs, 320, 512] l2_pc[bs, 640, 128] g_pc[bs, 1024, 1] l1_xyz[bs, 512, 3] l2_xyz[bs, 128, 3] l3_xyz[bs, 1, 3]
        l1_pc, l2_pc, g_pc, l1_xyz, l2_xyz = self.pc_encoder.forward_local(prior)
        pose1_xyz = torch.matmul(l1_xyz, rot) + trans.unsqueeze(1)
        pose2_xyz = torch.matmul(l2_xyz, rot) + trans.unsqueeze(1)
        uvd1 = xyz2uvd(pose1_xyz, camera)
        uvd2 = xyz2uvd(pose2_xyz, camera)

        # mask predictor
        pred_mask_feat = self.mask_decoder(l2_img).max(dim=1)[0]
        prob = self.sigmoid(pred_mask_feat) # [bs, 64, 64]

        # attn
        N1 = l1_pc.shape[2]
        N2 = l2_pc.shape[2]
        _, dim1, H1, W1 = l1_img.shape
        _, dim2, H2, W2 = l2_img.shape
        kv1 = torch.cat([l1_pc, g_img.unsqueeze(-1).repeat(1, 1, N1)], dim=1)
        kv2 = torch.cat([l2_pc, g_img.unsqueeze(-1).repeat(1, 1, N2)], dim=1)
        attn1 = F.softmax(self.attnblock1(kv1), dim=1).permute(0, 2, 1) # [bs, 512, H*W]
        attn2 = F.softmax(self.attnblock2(kv2), dim=1).permute(0, 2, 1) # [bs, 128, H*W]
        # attn1 = self.attnblock1(l1_pc.permute(0, 2, 1), l1_img.view(bs, dim1, H1*W1).permute(0, 2, 1)).permute(0, 2, 1) # [bs, 512, H*W]
        # attn2 = self.attnblock2(l2_pc.permute(0, 2, 1), l2_img.view(bs, dim2, H2*W2).permute(0, 2, 1)).permute(0, 2, 1) # [bs, 128, H*W]

        # gt pose 2 local img feature
        # weighted_img1 = project(l1_xyz, camera, l1_img)
        # weighted_img2 = project(l2_xyz, camera, l2_img)

        # project
        coord_out1, confidence1 = self.estimate_pos(attn1)
        coord_out2, confidence2 = self.estimate_pos(attn2)
        
        # cross-atten
        l1_img_hw = l1_img.view(bs, dim1, H1*W1).permute(0, 2, 1)
        l2_img_hw = l2_img.view(bs, dim2, H2*W2).permute(0, 2, 1)
        weighted_img1 = torch.matmul(attn1, l1_img_hw).permute(0, 2, 1) # [bs, 126, 512]
        weighted_img2 = torch.matmul(attn2, l2_img_hw).permute(0, 2, 1) # [bs, 270, 128]

        img_pc1 = torch.cat([l1_pc, weighted_img1], dim=1) # [bs, 320+126, 512] [bs, 446, 512]
        img_pc2 = torch.cat([l2_pc, weighted_img2], dim=1) # [bs, 640+270, 128] [bs, 910, 512]

        # rec_pc = self.pc_decoder(img_pc1, img_pc2)
        rec_pc = self.pc_decoder(img_pc1, img_pc2, l1_xyz, l2_xyz, prior)
        vis_gt = self.centerize(torch.matmul(l1_xyz, rot)) * 100
        rec_pc = self.centerize(rec_pc)
        c_prior = self.centerize(prior)
        rec_proj = xyz2uvd(rec_pc[:, :512] + trans.unsqueeze(1), camera)

        result = {
            'rec_pc': rec_pc,
            'coord_out1': uvd1[:, :, :2],
            'coord_out2': coord_out2,
            'confidence2': confidence2,
            'uvd1': uvd1[:, :, :2],
            'uvd2': uvd2[:, :, :2],
            'pred_mask': prob,
            'rec_proj': rec_proj[:, :, :2]
        }

        gt_mask1 = inputs['mask1'].permute(0, 2, 3, 1)[:,:,:,0]
        gt_mask2 = inputs['mask2'].permute(0, 2, 3, 1)[:,:,:,0]
        labels = {
            'rot': rot,
            'trans': trans,
            'vis_gt': vis_gt,
            'prior': prior*100,
            'gt_mask1': gt_mask1,
            'gt_mask2': gt_mask2
        }
        vis_mask = prob.unsqueeze(-1).repeat(1,1,1,3)

        loss = self.compute_loss(labels, result)
        # loss['hand_loss'] = hand_pose_loss
        vis_gt = self.centerize(torch.matmul(prior, rot))
        result['vis_gt'] = c_prior
        result['mask'] = vis_mask
        result['rec_pc'] = rec_pc[:,:,:]
        result['atlas_pc'] = rec_pc[:,512:,:]
        result['uvd2'] = uvd2[:, :, :2]
        
        return result, loss
    
    def centerize(self, pc):
        c_pc = pc - pc.mean(1).unsqueeze(1)
        return c_pc
    
    def compute_scale(self, pc):
        c_pc = pc - pc.mean(1).unsqueeze(1)
        scale = torch.norm(c_pc, p=2, dim=2).max(1)[0]
        return scale

    def compute_loss(self, labels, pred):
        attn_loss = nn.MSELoss()(pred['coord_out2'], pred['uvd2'] / 4)
        chamfer_loss = self.chamfer(pred['rec_pc'][:,512:,:], labels['vis_gt'])

        obj_scales = torch.norm(labels['vis_gt'], 2, 2).max(1)[0]
        pred_scales = torch.norm(pred['rec_pc'], 2, 2).max(1)[0]
        scale_loss = nn.MSELoss()(pred_scales, obj_scales)

        gt_objverts = labels['vis_gt']
        vertex_loss_l2 = nn.MSELoss()(pred['rec_pc'][:,:512,:], labels['vis_gt'])
        proj_loss = nn.L1Loss()(pred['rec_proj'], pred['uvd1'])

        # mask_loss
        # threhold = labels['gt_mask1'].sum(dim=(1,2)) / (64*64)
        # threhold = (threhold < 0.2).unsqueeze(-1).unsqueeze(-1).repeat(1, 64, 64)
        # weight = torch.ones(labels['gt_mask1'].shape).cuda() + labels['gt_mask1'] * threhold * 4
        mask_loss = F.binary_cross_entropy(pred['pred_mask'], labels['gt_mask1'], weight=None)

        ed_loss = torch.exp(-(pred['rec_pc']*pred['rec_pc']).sum(dim=-1)).mean()

        loss = {
            'attn_loss' : attn_loss / 10,
            "vertex_loss_l2" : vertex_loss_l2,
            "chamfer_loss": chamfer_loss,
            "scale_loss": scale_loss,
            "mask_loss" : mask_loss,
            "edge_loss" : ed_loss, 
            "proj_loss": proj_loss / 100
        }
        return loss