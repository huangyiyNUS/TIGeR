import torch
import torch.nn.functional as F
import torch.nn as nn
from models.attn_utils.crossattn import CrossAttention
from models.base_utils.pointnet2_utils import PointNetSetAbstractionMsg
from pointnet2_ops import pointnet2_utils
from pointnet2_ops.pointnet2_modules import PointnetFPModule

def three_interpolation(unknown, known, feature):
    dist, idx = pointnet2_utils.three_nn(unknown, known)
    dist_recip = 1.0 / (dist + 1e-8)
    norm = torch.sum(dist_recip, dim=2, keepdim=True)
    weight = dist_recip / norm

    feature = feature.contiguous()
    interpolated_feats = pointnet2_utils.three_interpolate(
        feature, idx, weight
    )
    return interpolated_feats

class RecMLP(nn.Module):
    def __init__(self, bottleneck_size=1024, out_size=1024):
        self.bottleneck_size = bottleneck_size
        super(RecMLP, self).__init__()
        self.conv1 = torch.nn.Conv1d(
            self.bottleneck_size, self.bottleneck_size, 1
        )
        self.conv2 = torch.nn.Conv1d(
            self.bottleneck_size, int(self.bottleneck_size / 2), 1
        )
        self.conv3 = torch.nn.Conv1d(
            int(self.bottleneck_size / 2), int(self.bottleneck_size / 2), 1
        )
        self.conv4 = torch.nn.Conv1d(int(self.bottleneck_size / 2), out_size, 1)

        self.bn1 = torch.nn.BatchNorm1d(self.bottleneck_size)
        self.bn2 = torch.nn.BatchNorm1d(int(self.bottleneck_size / 2))
        self.bn3 = torch.nn.BatchNorm1d(int(self.bottleneck_size / 2))

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)
        return x

class PC_Decoder(nn.Module):
    def __init__(self):
        super(PC_Decoder, self).__init__()
        self.layer1 = RecMLP(bottleneck_size=910, out_size=446)
        self.layer2 = RecMLP(bottleneck_size=892, out_size=512)
        self.layer3 = RecMLP(bottleneck_size=512, out_size=256)
        self.head = torch.nn.Conv1d(256, 9, 1)

    def forward(self, weighted_img1, weighted_img2):
        bs, dim, N = weighted_img2.shape 

        rec1 = self.layer1(weighted_img2) # [bs, 126, 128]
        f1 = F.interpolate(rec1, N*4, mode='linear', align_corners=True)

        f1 = torch.cat([f1, weighted_img1], dim=1) # [bs, 512+126, 512]
        # f1 = f1 + weighted_img1
        rec2 = self.layer2(f1) # [bs, 126, 512]
        
        f2 = F.interpolate(rec2, N*4*2, mode='linear', align_corners=True)
        rec3 = self.layer3(f2)
        rec_pc = self.head(rec3)

        return rec_pc.permute(0, 2, 1)

class PC_Atten(nn.Module):
    def __init__(self):
        super(PC_Atten, self).__init__()
        self.layer1 = CrossAttention(
            in_channels=910+256,
            emb_dim=512,
            out_dim=256
        )
        self.bn1 = torch.nn.BatchNorm1d(256)
        self.conv1 = torch.nn.Conv1d(
            256, 256, 1
        )

        self.layer2 = CrossAttention(
            in_channels=702+256,
            emb_dim=512,
            out_dim=256
        )
        self.bn2 = torch.nn.BatchNorm1d(256)
        self.conv2 = torch.nn.Conv1d(
            256, 256, 1
        )

        self.layer3 = CrossAttention(
            in_channels=256,
            emb_dim=256,
            out_dim=128
        )
        self.bn3 = torch.nn.BatchNorm1d(128)
        self.conv3 = torch.nn.Conv1d(
            128, 128, 1
        )
        self.head = torch.nn.Conv1d(128, 3, 1)

    def forward(self, weighted_img1, weighted_img2, l1_xyz, l2_xyz):
        bs, dim, N = weighted_img2.shape 
        rec1 = self.layer1(weighted_img2.permute(0, 2, 1), weighted_img2.permute(0, 2, 1)).permute(0, 2, 1)
        rec1 = F.relu(self.bn1(self.conv1(rec1)))
        # f1 = F.interpolate(rec1, N*4, mode='linear', align_corners=True)
        f1 = three_interpolation(l1_xyz, l2_xyz, rec1)

        f1 = torch.cat([f1, weighted_img1], dim=1)
        rec2 = self.layer2(f1.permute(0, 2, 1), f1.permute(0, 2, 1)).permute(0, 2, 1)
        rec2 = F.relu(self.bn2(self.conv2(rec2)))

        f2 = F.interpolate(rec2, N*4*2, mode='linear', align_corners=True)
        rec3 = self.layer3(f2.permute(0, 2, 1), f2.permute(0, 2, 1)).permute(0, 2, 1)
        rec3 = F.relu(self.bn3(self.conv3(rec3)))
        rec_pc = self.head(rec3)

        return rec_pc.permute(0, 2, 1)

class PC_MSG(nn.Module):
    def __init__(self):
        super(PC_MSG, self).__init__()
        self.bottleneck1 =  nn.Sequential(
            nn.Linear(
                910, 256
            ),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.sa1 = PointnetSAModuleMSG(
                npoint=128,
                radii=[0.1, 0.2, 0.4],
                nsamples=[4, 8, 16],
                mlps=[[256, 128, 128, 64], [256, 128, 64, 32], [256, 64, 64, 32]],
                use_xyz=False,
                decoder=True,
            )
        self.bottleneck2 =  nn.Sequential(
            nn.Linear(
                574, 128
            ),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.sa2 = PointnetSAModuleMSG(
                npoint=512,
                radii=[0.2],
                nsamples=[32],
                mlps=[[574, 128, 128, 64]],
                use_xyz=False,
                decoder=True,
            )
        self.head = torch.nn.Conv1d(64, 3, 1)
    
    def forward(self, weighted_img1, weighted_img2):
        bs, dim, N = weighted_img2.shape
        _, rec1 = self.sa1.forward_pytorch(weighted_img2)
        f1 = F.interpolate(rec1, N*4, mode='linear', align_corners=True)

        f1 = torch.cat([f1, weighted_img1], dim=1)
        _, rec2 = self.sa2.forward_pytorch(f1)

        f2 = F.interpolate(rec2, N*4*2, mode='linear', align_corners=True)
        rec_pc = self.head(f2)

        return rec_pc.permute(0, 2, 1)

class PC_Propagation(nn.Module):
    def __init__(self):
        super(PC_Propagation, self).__init__()
        self.pa1 = PointnetFPModule(
                mlp=[910, 512, 256, 128]
            )
        self.pa2 = PointnetFPModule(
                mlp=[128+446, 256, 128, 64]
            )
        self.head = torch.nn.Conv1d(64, 3, 1)
    
    def forward(self, weighted_img1, weighted_img2, l1_xyz, l2_xyz, prior):
        bs, dim, N = weighted_img2.shape
        rec1 = self.pa1(
            unknown=l1_xyz, 
            known=l2_xyz, 
            unknow_feats=None, 
            known_feats=weighted_img2
        )

        rec1 = torch.cat([rec1, weighted_img1], dim=1)
        rec2 = self.pa2(
            unknown=prior, 
            known=l1_xyz,
            unknow_feats=None,
            known_feats=rec1
        )
        rec_pc = self.head(rec2)

        return rec_pc.permute(0, 2, 1)

class PC_FusePropagation(nn.Module):
    def __init__(self):
        super(PC_FusePropagation, self).__init__()
        self.pa1 = PointnetFPModule(
                mlp=[910, 512, 256, 128]
            )
        self.pa2 = RecMLP(bottleneck_size=128+446, out_size=256)
        
        self.head = torch.nn.Conv1d(256, 3, 1)
    
    def forward(self, weighted_img1, weighted_img2, l1_xyz, l2_xyz, prior):
        bs, dim, N = weighted_img2.shape
        rec1 = self.pa1(
            unknown=l1_xyz, 
            known=l2_xyz, 
            unknow_feats=None, 
            known_feats=weighted_img2
        )

        rec2 = torch.cat([rec1, weighted_img1], dim=1)
        f2 = F.interpolate(rec2, 1024, mode='linear')
        rec2 = self.pa2(f2)

        rec_pc = self.head(rec2)
        rec_pc = rec_pc.view(bs, 3, 512, 2)
        rec_pc = torch.cat([rec_pc[:,:,:,0], rec_pc[:,:,:,1]], dim=-1)

        return rec_pc.permute(0, 2, 1)