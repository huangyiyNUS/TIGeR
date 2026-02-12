import os
import os.path as osp
import sys
from contextlib import redirect_stdout
from yacs.config import CfgNode as CN
from loguru import logger

cfg = CN()
cfg.cur_dir = osp.dirname(os.path.abspath(__file__))
cfg.log_dir = ''
cfg.model_dir = ''
cfg.checkpoint = ''

cfg.lr = 5e-5
cfg.warm_up_epoch = 0
cfg.lr_dec_style = 'step'
cfg.lr_dec_epoch = [600, 1200]
cfg.end_epoch = 1600

cfg.trainset_3d = 'dexycb'
cfg.trainset_3d_split = '29k'
cfg.testset_3d = 'dexycb'
cfg.testset_3d_split = '5k'
# cfg.trainset_3d = 'obman'
# cfg.trainset_3d_split = '138k'
# cfg.testset_3d = 'obman'
# cfg.testset_3d_split = '6k'
cfg.num_gpus = 4
cfg.train_batch_size = 32
cfg.num_threads = 1
cfg.num_testset_samples = 6285
cfg.test_batch_size = 4

cfg.hand_branch = True
cfg.obj_branch = True
cfg.image_size = (256, 256)
cfg.use_inria_aug = False

cfg.recon_scale = 6.5

cfg.root_dir = osp.join(cfg.cur_dir, '..')
cfg.task = '12_10'
cfg.test_epoch = 1400
cfg.test_with_gt = True
cfg.model_save_freq = 50
cfg.model_name = 'FuseBlock' #FuseHOI, HandPose, TransHOI, FuseBlock, Hasson19
cfg.mapping = True

def update_config(cfg, args, mode='train'):
    cfg.gpu_ids = args.gpu_ids
    cfg.num_gpus = len(cfg.gpu_ids.split(','))
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpu_ids
    logger.info('>>> Using GPU: {}'.format(cfg.gpu_ids))

    if mode == 'train':
        exp_info = [cfg.trainset_3d + cfg.trainset_3d_split, cfg.model_name]
        cfg.output_dir = osp.join(cfg.root_dir, 'outputs', cfg.task, '_'.join(exp_info))
        cfg.model_dir = osp.join(cfg.output_dir, 'model_dump')
        cfg.vis_dir = osp.join(cfg.output_dir, 'vis')
        cfg.log_dir = osp.join(cfg.output_dir, 'log')
        cfg.result_dir = osp.join(cfg.output_dir, '_'.join(['result', cfg.testset_3d, 'gt', str(int(cfg.test_with_gt))]))
        cfg.hand_pose_result_dir = os.path.join(cfg.result_dir, 'hand_pose')
    
        os.makedirs(cfg.output_dir, exist_ok=True)
        os.makedirs(cfg.model_dir, exist_ok=True)
        os.makedirs(cfg.vis_dir, exist_ok=True)
        os.makedirs(cfg.log_dir, exist_ok=True)
        os.makedirs(cfg.result_dir, exist_ok=True)
        os.makedirs(cfg.hand_pose_result_dir, exist_ok=True)

        cfg.freeze()
        with open(osp.join(cfg.output_dir, 'exp.yaml'), 'w') as f:
            with redirect_stdout(f): print(cfg.dump())
    else:
        exp_info = [cfg.trainset_3d + cfg.trainset_3d_split, cfg.model_name]
        cfg.output_dir = osp.join(cfg.root_dir, 'outputs', cfg.task, '_'.join(exp_info))
        cfg.result_dir = osp.join(cfg.output_dir, '_'.join(['result', cfg.testset_3d, 'gt', str(int(cfg.test_with_gt))]))
        cfg.log_dir = osp.join(cfg.output_dir, 'test_log')
        cfg.model_dir = osp.join(cfg.output_dir, 'model_dump')
        cfg.hand_pose_result_dir = os.path.join(cfg.result_dir, 'hand_pose')
        cfg.pred_dir = os.path.join(cfg.result_dir, 'obj_pc')
        cfg.gt_dir = os.path.join(cfg.result_dir, 'obj_pc_gt')
        cfg.vis_dir = osp.join(cfg.output_dir, 'vis')
        cfg.vis_dir_test = osp.join(cfg.output_dir, 'vis_test')

        os.makedirs(cfg.result_dir, exist_ok=True)
        os.makedirs(cfg.log_dir, exist_ok=True)
        os.makedirs(cfg.hand_pose_result_dir, exist_ok=True)
        os.makedirs(cfg.pred_dir, exist_ok=True)
        os.makedirs(cfg.gt_dir, exist_ok=True)
        os.makedirs(cfg.vis_dir, exist_ok=True)
        os.makedirs(cfg.vis_dir_test, exist_ok=True)
    
        cfg.freeze()