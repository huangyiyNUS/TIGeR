import os
import torch
import argparse
from _init_paths import add_path
from loguru import logger
from vis.visual import visualize, hand_visualize, visualize_trans
from tqdm import tqdm
from matplotlib import pyplot as plt
import trimesh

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
    tester._make_model(local_rank)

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

            if cfg.model_name == 'HandPose':
                results, loss = tester.model.module.recontrust(inputs, targets, metas)
            else:
                results, loss = tester.model.module.recontrust(inputs, metas)
            for k, v in loss.items():
                record_dict[k] = reduce_tensor(v.detach(), world_size) * 1000.
            screen = ['%s: %.3f' % ('loss_' + k, v) for k, v in record_dict.items()]
            tester.logger.info(' '.join(screen))

            gSDF_objs = []
            if cfg.model_name == 'FuseBlock' or cfg.model_name == 'TransHOI':
                for i in range(0, cfg.test_batch_size):
                    recon = results['rec_pc'][i]
                    gt = results['vis_gt'][i]
                    pred_obj_points_path = os.path.join(cfg.result_dir, 'obj_pc', str(sample_idx[i]) + '_obj.pth')
                    gt_obj_points_path = os.path.join(cfg.result_dir, 'obj_pc_gt', str(sample_idx[i]) + '_obj.pth')
                    torch.save(recon, pred_obj_points_path)
                    torch.save(gt, gt_obj_points_path)

                    gSDF_path = '/home/yiyao/SOTA/old_gSDF/outputs/hsdf_osdf_1net/dexycbs0_29k_resnet18_h1_o1_sdf5_cls0_mano1_d0_ot1_or0_hand_kine_6_obj_kine_6_np2000_e1600_ae1201_pe0_scale6.2_b256_hsw0.5_osw0.5_hcw0.0_mjw0.5_msw5e-07_mpw5e-05_vw0.5_ocrw0.0/result_dexycb_gt_0/sdf_mesh/'
                    gSDF_obj_path = gSDF_path + str(sample_idx[i]) + '_obj.ply'
                    gSDF_obj_mesh = trimesh.load(gSDF_obj_path, process=False)
                    gSDF_obj_points, _ = trimesh.sample.sample_surface(gSDF_obj_mesh, 1024)
                    gSDF_obj_points = gSDF_obj_points - gSDF_obj_points.mean(axis=0)
                    gSDF_objs.append(gSDF_obj_points)
            elif cfg.model_name == 'HandPose':
                pred_pose = results['hand_joints_3d']
                gt_pose = targets['hand_joints_3d'].cuda()
                l1_error = (torch.dist(pred_pose, gt_pose, p=1)).item() / pred_pose.shape[0]
                pose_eval.append(l1_error)

            if itr % 10 == 0:
                if cfg.model_name == 'FuseBlock':
                    # gt_obj_points_path = os.path.join('/home/yiyao/SOTA/simple_ho/datasets/dexycb', 'data', 'mesh_data', 'mesh_obj',  str(sample_idx[0]) + '.obj')
                    # gt_obj_mesh = trimesh.load(gt_obj_points_path, process=False)
                    # gt_obj_points, _ = trimesh.sample.sample_surface(gt_obj_mesh, 1024)
                    # results['vis_gt'] = torch.tensor(gt_obj_points).unsqueeze(0)

                    vis_path = cfg.vis_dir + "_test/test_{}.jpg".format(sample_idx[0])
                    visualize(vis_path, fig, inputs, targets, results, gSDF_objs)
                elif cfg.model_name == 'TransHOI':
                    vis_path = cfg.vis_dir_test + "/test_{}.jpg".format(sample_idx[0])
                    visualize_trans(vis_path, fig, inputs, targets, results)

            if cfg.model_name == 'HandPose':
                vis_path = cfg.vis_dir_test + "/test_{}.jpg".format(sample_idx[0])
                hand_visualize(vis_path, fig, inputs, targets, results)

    if cfg.model_name == 'HandPose':
        print("pose_eval: ", sum(pose_eval)/len(pose_eval))

if __name__ == "__main__":
    main()