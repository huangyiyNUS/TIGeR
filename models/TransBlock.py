import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from models.attn_utils.attention import FuseMLP
from models.attn_utils.crossattn import MultiHeadAttention
from models.base_utils.hrnet import HighResolutionNet
from models.base_utils.pointnet import PointNet_MSG, PointNet_MSG_Seg
from models.base_utils.recon import PC_Decoder, PC_Propagation, PC_Atten
from models.base_utils.mask_util import BasicBlock
from models.pose_utils.projecter import xyz2uvd
from torch.nn.init import kaiming_uniform_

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

class TransBlock(nn.Module):
    def __init__(self, input_emb):
        super(TransBlock, self).__init__()
        self.mha_norm = nn.LayerNorm(input_emb, elementwise_affine = False)
        self.mha = MultiHeadAttention(
            emb_dim=input_emb,
            num_heads=4
        )
        self.mlp_norm = nn.LayerNorm(input_emb, elementwise_affine = False)
        self.mlp = nn.Linear(input_emb, input_emb)
        kaiming_uniform_(self.mlp.weight, nonlinearity='relu')
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.mha(self.mha_norm(x)) + x
        x = self.relu(self.mlp(self.mlp_norm(x))) + x
        return x

class TransEncoder(nn.Module):
    def __init__(self, input_emb):
        super(TransEncoder, self).__init__()
        self.trans1 = TransBlock(input_emb)
        self.trans2 = TransBlock(input_emb)
        self.trans3 = TransBlock(input_emb)
        self.trans4 = TransBlock(input_emb)
    
    def forward(self, x):
        x1 = self.trans1(x)
        x2 = self.trans2(x1)
        x3 = self.trans3(x2)
        x4 = self.trans4(x3)
        return x4

class TransHOI(nn.Module):
    def __init__(self):
        super(TransHOI, self).__init__()
        # Visual Encoder [2, 18, 64, 64] [2, 36, 32, 32] [2, 72, 16, 16] [2, 144, 8, 8]
        self.visual_encoder = HighResolutionNet()
        self.visual_encoder.init_weights("/home/yiyao/Repos/HRNet/models/HRNet_W18_C_ssld_pretrained.pth")
        self.img_feature_num = 2048

        self.inputblock = nn.Linear(2051, 1024)

        self.te1 = TransEncoder(1024)
        self.down_sample1 = nn.Linear(1024, 512)

        self.te2 = TransEncoder(512)
        self.down_sample2 = nn.Linear(512, 256)

        self.te3 = TransEncoder(256)
        self.down_sample3 = nn.Linear(256, 128)

        self.head = nn.Conv1d(128, 3, 1)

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


    def forward(self, inputs, targets, metas):
        image_crop = inputs['img']
        rot = inputs['rot']
        trans = inputs['trans']
        camera = inputs['camera']
        prior = inputs['prior']
        # faces = inputs['faces']
        
        bs = image_crop.shape[0]

        # image encoder: get feature maps l1_img[bs, 126, 64, 64] l2_img[bs, 270, 64, 64] g_img[bs, 2048]
        g_img, l1_img, l2_img = self.visual_encoder(image_crop)
        embedded_prior = torch.cat([prior, g_img.unsqueeze(1).repeat(1,1024,1)], dim=-1)

        x = self.inputblock(embedded_prior)
        x1 = self.te1(x)
        x2 = self.down_sample1(x1)

        x2 = self.te2(x2)
        x3 = self.down_sample2(x2)

        x3 = self.te3(x3)
        rec_pc = self.down_sample3(x3).permute(0,2,1)

        rec_pc = self.centerize(self.head(rec_pc).permute(0,2,1)) * 100
        
        vis_gt = self.centerize(torch.matmul(prior, rot)) * 100

        # mask predictor
        pred_mask_feat = self.mask_decoder(l2_img).max(dim=1)[0]
        prob = self.sigmoid(pred_mask_feat) # [bs, 64, 64]

        result = {
            'rec_pc': rec_pc,
            'vis_gt': vis_gt,
            'pred_mask': prob
        }

        gt_mask = inputs['mask1'].permute(0, 2, 3, 1)[:,:,:,0]
        labels = {
            'rot': rot,
            'trans': trans,
            'vis_gt': vis_gt,
            'gt_mask': gt_mask
        }

        loss = self.compute_loss(labels, result)
        vis_mask = prob.unsqueeze(-1).repeat(1,1,1,3)
        result['mask'] = vis_mask
        
        return result, loss

    def recontrust(self, inputs, metas):
        image_crop = inputs['img']
        rot = inputs['rot']
        trans = inputs['trans']
        camera = inputs['camera']
        prior = inputs['prior']
        
        bs = image_crop.shape[0]

        # image encoder: get feature maps l1_img[bs, 126, 64, 64] l2_img[bs, 270, 64, 64] g_img[bs, 2048]
        g_img, l1_img, l2_img = self.visual_encoder(image_crop)
        embedded_prior = torch.cat([prior, g_img.unsqueeze(1).repeat(1,1024,1)], dim=-1)

        x = self.inputblock(embedded_prior)
        x1 = self.te1(x)
        x2 = self.down_sample1(x1)

        x2 = self.te2(x2)
        x3 = self.down_sample2(x2)

        x3 = self.te3(x3)
        rec_pc = self.down_sample3(x3).permute(0,2,1)

        rec_pc = self.centerize(self.head(rec_pc).permute(0,2,1))
        
        vis_gt = self.centerize(torch.matmul(prior, rot))

        # mask predictor
        pred_mask_feat = self.mask_decoder(l2_img).max(dim=1)[0]
        prob = self.sigmoid(pred_mask_feat) # [bs, 64, 64]
        vis_mask = prob.unsqueeze(-1).repeat(1,1,1,3)

        result = {
            'rec_pc': rec_pc,
            'vis_gt': vis_gt,
            'pred_mask': prob,
            'mask': vis_mask
        }

        return result
    
    def centerize(self, pc):
        c_pc = pc - pc.mean(1).unsqueeze(1)
        return c_pc
    
    def compute_scale(self, pc):
        c_pc = pc - pc.mean(1).unsqueeze(1)
        scale = torch.norm(c_pc, p=2, dim=2).max(1)[0]
        return scale

    def compute_loss(self, labels, pred):
        vertex_loss_l2 = nn.MSELoss()(pred['rec_pc'], labels['vis_gt'])

        # mask_loss
        mask_loss = F.binary_cross_entropy(pred['pred_mask'], labels['gt_mask'])
        ed_loss = torch.exp(-(pred['rec_pc']*pred['rec_pc']).sum(dim=-1)).mean()

        loss = {
            "vertex_loss_l2" : vertex_loss_l2,
            "mask_loss" : mask_loss,
            "edge_loss" : ed_loss
        }
        return loss