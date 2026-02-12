import torch
import torch.nn.functional as F
import torch.nn as nn

class FuseMLP(nn.Module):
    def __init__(self, bottleneck_size=1024, HW=1024):
        self.bottleneck_size = bottleneck_size
        self.HW = HW
        super(FuseMLP, self).__init__()
        self.conv1 = torch.nn.Conv1d(
            self.bottleneck_size, self.bottleneck_size, 1
        )
        self.conv2 = torch.nn.Conv1d(
            self.bottleneck_size, int(self.bottleneck_size / 2), 1
        )
        self.conv3 = torch.nn.Conv1d(
            int(self.bottleneck_size / 2), int(self.bottleneck_size / 4), 1
        )
        self.conv4 = torch.nn.Conv1d(int(self.bottleneck_size / 4), self.HW, 1)

        self.bn1 = torch.nn.BatchNorm1d(self.bottleneck_size)
        self.bn2 = torch.nn.BatchNorm1d(int(self.bottleneck_size / 2))
        self.bn3 = torch.nn.BatchNorm1d(int(self.bottleneck_size / 4))

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)
        return x

class FuseAttention(nn.Module):
    def __init__(self, bottleneck_size=1024, HW=1024):
        self.bottleneck_size = bottleneck_size
        self.HW = HW
        super(FuseAttention, self).__init__()
        self.conv1 = torch.nn.Conv1d(
            self.bottleneck_size, self.bottleneck_size, 1
        )
        self.conv2 = torch.nn.Conv1d(
            self.bottleneck_size, int(self.bottleneck_size / 2), 1
        )
        self.conv3 = torch.nn.Conv1d(
            int(self.bottleneck_size / 2), int(self.bottleneck_size / 4), 1
        )
        self.conv4 = torch.nn.Conv1d(int(self.bottleneck_size / 4), self.HW, 1)

        self.bn1 = torch.nn.BatchNorm1d(self.bottleneck_size)
        self.bn2 = torch.nn.BatchNorm1d(int(self.bottleneck_size / 2))
        self.bn3 = torch.nn.BatchNorm1d(int(self.bottleneck_size / 4))

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)
        return x

class CrossAttention(nn.Module):
    def __init__(self, in_q, in_k, emb_dim, out_dim=None, att_dropout=0.0, aropout=0.0):
        super(CrossAttention, self).__init__()
        self.emb_dim = emb_dim
        self.scale = emb_dim ** -0.5

        self.Wq = nn.Linear(in_q, emb_dim)
        self.Wk = nn.Linear(in_k, emb_dim)
        self.l_x = nn.LayerNorm(in_q, eps=1e-06)
        self.l_c = nn.LayerNorm(in_k, eps=1e-06)

    def forward(self, x, context, pad_mask=None):
        '''

        :param x: [batch_size, n, cq]
        :param context: [batch_szie, hw, ck]
        :param pad_mask: [batch_size, seq_len, seq_len]
        :return:
        '''
        x = self.l_x(x)
        context = self.l_c(context)
        # print(x.shape, " ", context.shape)
        Q = self.Wq(x)  # [batch_size, h*w, emb_dim] = [3, 262144, 512]
        K = self.Wk(context)  # [batch_szie, seq_len, emb_dim] = [3, 5, 512]

        # [batch_size, h*w, seq_len]
        att_weights = torch.einsum('bid,bjd -> bij', Q, K)
        att_weights = att_weights * self.scale

        if pad_mask is not None:
            # [batch_size, h*w, seq_len]
            att_weights = att_weights.masked_fill(pad_mask, -1e9)

        att_weights = F.softmax(att_weights, dim=2)

        return att_weights.permute(0, 2, 1)