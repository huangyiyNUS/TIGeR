import numpy as np
import torch
from torch import nn
import torch.nn.functional as torch_f
import trimesh

class ChamferLoss(nn.Module):
    def __init__(self):
        super(ChamferLoss, self).__init__()
        self.use_cuda = torch.cuda.is_available()

    def forward(self, preds, gts):
        P = self.batch_pairwise_dist(gts, preds)
        mins, _ = torch.min(P, 1)
        loss_1 = torch.mean(mins, 1)
        mins, _ = torch.min(P, 2)
        loss_2 = torch.mean(mins, 1)

        return torch.mean(loss_1 + loss_2)

    def batch_pairwise_dist(self, x, y):
        bs, num_points_x, points_dim = x.size()
        _, num_points_y, _ = y.size()
        xx = torch.bmm(x, x.transpose(2, 1))
        yy = torch.bmm(y, y.transpose(2, 1))
        zz = torch.bmm(x, y.transpose(2, 1))
        if self.use_cuda:
            dtype = torch.cuda.LongTensor
        else:
            dtype = torch.LongTensor
        diag_ind_x = torch.arange(0, num_points_x).type(dtype)
        diag_ind_y = torch.arange(0, num_points_y).type(dtype)
        rx = (
            xx[:, diag_ind_x, diag_ind_x]
            .unsqueeze(1)
            .expand_as(zz.transpose(2, 1))
        )
        ry = yy[:, diag_ind_y, diag_ind_y].unsqueeze(1).expand_as(zz)
        P = rx.transpose(2, 1) + ry - 2 * zz
        return P

class PointGenCon(nn.Module):
    def __init__(self, bottleneck_size=2500, use_tanh=False, out_factor=1):
        self.bottleneck_size = bottleneck_size
        self.use_tanh = use_tanh
        self.out_factor = out_factor
        super(PointGenCon, self).__init__()
        self.conv1 = torch.nn.Conv1d(
            self.bottleneck_size, self.bottleneck_size, 1
        )
        self.conv2 = torch.nn.Conv1d(
            self.bottleneck_size, int(self.bottleneck_size / 2), 1
        )
        self.conv3 = torch.nn.Conv1d(
            int(self.bottleneck_size / 2), int(self.bottleneck_size / 4), 1
        )
        self.conv4 = torch.nn.Conv1d(int(self.bottleneck_size / 4), 3, 1)

        if self.use_tanh:
            self.th = nn.Tanh()
        self.bn1 = torch.nn.BatchNorm1d(self.bottleneck_size)
        self.bn2 = torch.nn.BatchNorm1d(int(self.bottleneck_size / 2))
        self.bn3 = torch.nn.BatchNorm1d(int(self.bottleneck_size / 4))

    def forward(self, x):
        x = torch_f.relu(self.bn1(self.conv1(x)))
        x = torch_f.relu(self.bn2(self.conv2(x)))
        x = torch_f.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)

        if self.use_tanh:
            x = self.out_factor * self.th(x)
        else:
            x = self.out_factor * x
        return x

class AtlasNet(nn.Module):
    def __init__(self, bottleneck_size=512, out_factor=100, points_nb=512):
        super(AtlasNet, self).__init__()
        self.bottle_block = nn.Sequential(
            nn.Linear(2048, bottleneck_size),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.decoder = PointGenCon(
            bottleneck_size=3+bottleneck_size,
            out_factor=out_factor,
            use_tanh=False
        )
        self.points_nb = points_nb
        test_mesh = trimesh.creation.icosphere(
            subdivisions=3
        )

        self.decode_scale = torch.nn.Sequential(
            torch.nn.Linear(
                bottleneck_size, int(bottleneck_size / 2)
            ),
            torch.nn.ReLU(),
            torch.nn.Linear(int(bottleneck_size / 2), 1),
        )

        # Initialize inference vertices and faces
        test_faces = np.array(test_mesh.faces)
        test_verts = test_mesh.vertices
        self.test_verts = torch.Tensor(
            np.array(test_verts).astype(np.float32)
        ).cuda()
        self.test_faces = test_faces
    
    def forward(self, img_feature):
        img_features = self.bottle_block(img_feature)
        scales = self.decode_scale(img_features)
        # Sample random points on unit sphere
        test_grid = (
            self.test_verts.unsqueeze(0)
            .repeat(img_features.shape[0], 1, 1)
            .transpose(2, 1)
        )
        dec_img_features = img_features.unsqueeze(2).repeat(
            1, 1, test_grid.size(2)
        )
        dec_img_features_grid = torch.cat((test_grid, dec_img_features), 1)
        verts = self.decoder(dec_img_features_grid).transpose(2, 1)
        scaled_verts = scales.unsqueeze(1) * verts
        return scaled_verts, scales