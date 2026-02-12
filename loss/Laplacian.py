import torch
from pytorch3d.ops import knn_points

def prior_loss(prior, pred):
    bs, N, _ = prior.shape
    neighbor_n = 4

    prior_neighbor = knn_points(prior, prior, K=neighbor_n+1).idx[:,:,1:].reshape(bs*N, -1)

    row_prior = prior.reshape(bs*N, 3)
    row_pred = pred.reshape(bs*N, 3)

    bs_idx = torch.arange(bs).long().cuda() * N
    bs_idx = bs_idx.unsqueeze(1).unsqueeze(1).repeat(1, N, neighbor_n).reshape(bs*N, -1)
    prior_idx = (prior_neighbor + bs_idx).reshape(-1)
    pred_idx = (prior_neighbor + bs_idx).reshape(-1)

    prior_n = torch.sum(row_prior[prior_idx].reshape(bs, N, neighbor_n, 3), dim=2) / neighbor_n
    pred_n = torch.sum(row_pred[pred_idx].reshape(bs, N, neighbor_n, 3), dim=2) / neighbor_n

    dprior = prior - prior_n
    dpred = pred - pred_n

    return torch.nn.MSELoss()(dprior, dpred)

def edge_loss(prior, pred):
    bs, N, _ = prior.shape
    neighbor_n = 4

    prior_neighbor = knn_points(prior, prior, K=neighbor_n+1).idx[:,:,1:].reshape(bs*N, -1)

    row_prior = prior.reshape(bs*N, 3)
    row_pred = pred.reshape(bs*N, 3)

    bs_idx = torch.arange(bs).long().cuda() * N
    bs_idx = bs_idx.unsqueeze(1).unsqueeze(1).repeat(1, N, neighbor_n).reshape(bs*N, -1)
    prior_idx = (prior_neighbor + bs_idx).reshape(-1)
    pred_idx = (prior_neighbor + bs_idx).reshape(-1)

    prior_n = row_prior[prior_idx].reshape(bs, N, neighbor_n, 3)
    pred_n = row_pred[pred_idx].reshape(bs, N, neighbor_n, 3)

    edge_prior = prior.unsqueeze(2).repeat(1,1,neighbor_n,1) - prior_n
    edge_pred = pred.unsqueeze(2).repeat(1,1,neighbor_n,1) - pred_n

    edge_prior = torch.mean(torch.sum(edge_prior * edge_prior, dim=-1), dim=-1)
    edge_pred = torch.mean(torch.sum(edge_pred * edge_pred, dim=-1), dim=-1)

    return torch.nn.MSELoss()(edge_prior, edge_pred)

if __name__ == '__main__':
    bs = 2
    N = 128
    prior = torch.randn(bs, N, 3).cuda()
    pred = torch.randn(bs, N, 3).cuda()
    loss = prior_loss(prior, pred)

    print(loss)