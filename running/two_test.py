import os
import torch
import argparse
from _init_paths import add_path
from loguru import logger
from vis.visual import visualize, hand_visualize, visualize_trans
from tqdm import tqdm
from matplotlib import pyplot as plt
import trimesh
from models.FuseHOI import joint_test
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', '-e', required=True, type=str)
    parser.add_argument('--gpu', type=str, dest='gpu_ids')
    parser.add_argument('--local_rank', default=0, type=int)
    parser.add_argument('--test_epoch', default=0, type=int)
    parser.add_argument('opts', help="Modify config options using the command-line", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if not args.gpu_ids:
        assert 0, "Please set propoer gpu ids"

    if '-' in args.gpu_ids:
        gpus = args.gpu_ids.split('-')
        gpus[0] = int(gpus[0])
        gpus[1] = int(gpus[1]) + 1
        args.gpu_ids = ','.join(map(lambda x: str(x), list(range(*gpus))))

    return args

def main():
    print("two_test")
    chamfer_objs = []
    fscore_obj_5s = []
    fscore_obj_10s = []
    chamfer_hands = []
    fscore_hand_1s = []
    fscore_hand_5s = []
    mano_joints = []

    args = parse_args()
    task = args.cfg.split('/')[-3]
    add_path(os.path.join('../playground', task))

    from config import cfg, update_config
    from playground.toolkit.dist_utils import reduce_tensor
    update_config(cfg, args, mode='test')

    from  playground.base import Tester
    if args.test_epoch == 0:
        args.test_epoch = cfg.end_epoch - 1
    args.test_epoch = cfg.test_epoch
    
    local_rank = args.local_rank
    device = 'cuda:%d' % local_rank
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend='nccl', init_method='env://')
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    logger.info('Distributed Process %d, Total %d.' % (args.local_rank, world_size))

    tester = Tester(local_rank, args.test_epoch)
    tester._make_batch_generator()
    shape_model, pose_model = tester._make_two_model(local_rank)

    pose_eval = []

    fig = plt.figure(figsize=(12, 12))
    with torch.no_grad():
        for itr, (inputs, targets, metas) in tqdm(enumerate(tester.batch_generator)):
            for k, v in inputs.items():
                if isinstance(v, list):
                    for i in range(len(v)):
                        inputs[k][i] = inputs[k][i].cuda(non_blocking=True)
                else:
                    inputs[k] = inputs[k].cuda(non_blocking=True)

            for k, v in metas.items():
                if k != 'id' and k != 'obj_id':
                    if isinstance(v, list):
                        for i in range(len(v)):
                            metas[k][i] = metas[k][i].cuda(non_blocking=True)
                    else:
                        metas[k] = metas[k].cuda(non_blocking=True)

            sample_idx = metas['id']
            record_dict = {}

            eval_ = joint_test(cfg, fig, pose_model, shape_model, inputs, targets, metas, sample_idx)
            chamfer_objs += eval_['chamfer_obj']
            fscore_obj_5s += eval_['fscore_obj_5']
            fscore_obj_10s += eval_['fscore_obj_10']
            chamfer_hands += eval_['chamfer_hand']
            fscore_hand_1s += eval_['fscore_hand_1']
            fscore_hand_5s += eval_['fscore_hand_5']
            mano_joints += eval_['mano_joint']
    
    mean_chamfer_obj = "mean obj chamfer: {}\n".format(np.mean(chamfer_objs))
    median_chamfer_obj = "median obj chamfer: {}\n".format(np.median(chamfer_objs))
    fscore_obj_5 = "f-score obj @ 5mm: {}\n".format(np.mean(fscore_obj_5s))
    fscore_obj_10 = "f-score obj @ 10mm: {}\n".format(np.mean(fscore_obj_10s))
    
    mean_chamfer_hand = "mean hand chamfer: {}\n".format(np.mean(chamfer_hands))
    median_chamfer_hand = "median hand chamfer: {}\n".format(np.median(chamfer_hands))
    fscore_hand_1 = "f-score hand @ 1mm: {}\n".format(np.mean(fscore_hand_1s))
    fscore_hand_5 = "f-score hand @ 5mm: {}\n".format(np.mean(fscore_hand_5s))
    mean_mano_joint_err = "mean mano joint error: {}\n".format(np.mean(mano_joints))

    print(mean_chamfer_obj)
    print(median_chamfer_obj)
    print(fscore_obj_5)
    print(fscore_obj_10)

    print(mean_chamfer_hand)
    print(median_chamfer_hand)
    print(fscore_hand_1)
    print(fscore_hand_5)
    print(mean_mano_joint_err)

if __name__ == "__main__":
    main()