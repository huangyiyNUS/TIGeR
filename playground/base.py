import abc
import os
import os.path as osp
import torch
import glob
import numpy as np
import math

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as NativeDDP

from loguru import logger
from playground.toolkit.timer import Timer
from config import cfg

from datasets.dataset import HOIDataset
from models.net import get_model
from models.FusePrior import FuseBlock
from models.HandPose import HandPose
from models.FuseHOI import FuseHOI
from models.freeze import rec_freeze

class Base(object):
    __metaclass__ = abc.ABCMeta
    def __init__(self, log_name ='logs.txt'):
        self.cur_epoch = 0
        # timer
        self.tot_timer = Timer()
        self.gpu_timer = Timer()
        self.read_timer = Timer()
        # logger
        self.logger = logger
        self.logger.add(osp.join(cfg.log_dir, log_name))

    @abc.abstractmethod
    def _make_batch_generator(self):
        return

    @abc.abstractmethod
    def _make_model(self):
        return
    
class Trainer(Base):
    def __init__(self):
        super(Trainer, self).__init__(log_name = 'train_logs.txt')
    
    def get_optimizer(self, model):
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.lr)
        return optimizer

    def save_model(self, state, epoch):
        file_path = osp.join(cfg.model_dir, 'snapshot_{}.pth.tar'.format(str(epoch)))
        torch.save(state, file_path)
        self.logger.info("Write snapshot into {}".format(file_path))
    
    def load_model(self, model, optimizer):
        model_file_list = glob.glob(osp.join(cfg.model_dir, '*.pth.tar'))
        if len(model_file_list) == 0:
            if os.path.exists(cfg.checkpoint):
                ckpt = torch.load(cfg.checkpoint, map_location=torch.device('cpu'))
                model.load_state_dict(ckpt['network'])
                start_epoch = 0
                self.logger.info('Load checkpoint from {}'.format(cfg.checkpoint))
                return start_epoch, model, optimizer
            else:
                start_epoch = 0
                self.logger.info('Start training from scratch')
                return start_epoch, model, optimizer
        else:
            cur_epoch = max([int(file_name[file_name.find('snapshot_') + 9 : file_name.find('.pth.tar')]) for file_name in model_file_list])
            ckpt_path = osp.join(cfg.model_dir, 'snapshot_' + str(cur_epoch) + '.pth.tar')
            ckpt = torch.load(ckpt_path) 
            start_epoch = ckpt['epoch'] + 1
            model.load_state_dict(ckpt['network'])
            optimizer.load_state_dict(ckpt['optimizer'])
            self.logger.info('Continue training and load checkpoint from {}'.format(ckpt_path))
            return start_epoch, model, optimizer
    
    def set_lr(self, epoch, iter_num):
        if epoch < cfg.warm_up_epoch:
            cur_lr = cfg.lr / cfg.warm_up_epoch * epoch
        else:
            cur_lr = cfg.lr
            if cfg.lr_dec_style == 'step':
                for i in range(len(cfg.lr_dec_epoch)):
                    if epoch >= cfg.lr_dec_epoch[i]:
                        cur_lr = cur_lr * 0.5

            elif cfg.lr_dec_style == 'cosine':
                total_iters = cfg.end_epoch * len(self.batch_generator)
                warmup_iters = cfg.warm_up_epoch * len(self.batch_generator)
                cur_iter = epoch * len(self.batch_generator) + iter_num + 1
                cur_lr = 0.5 * (1 + np.cos(((cur_iter - warmup_iters) * np.pi) / (total_iters - warmup_iters))) * cfg.lr
            self.optimizer.param_groups[0]['lr'] = cur_lr

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def _make_batch_generator(self):
        self.logger.info("Creating dataset...")
        exec(f'from datasets.{cfg.trainset_3d}.{cfg.trainset_3d} import {cfg.trainset_3d}')
        trainset3d_db = eval(cfg.trainset_3d)('train_' + cfg.trainset_3d_split)

        self.trainset_loader = HOIDataset(trainset3d_db, cfg=cfg)

        self.itr_per_epoch = math.ceil(len(self.trainset_loader) / cfg.num_gpus / cfg.train_batch_size)
        self.train_sampler = DistributedSampler(self.trainset_loader)
        self.batch_generator = DataLoader(dataset=self.trainset_loader, batch_size=cfg.train_batch_size, shuffle=False, num_workers=cfg.num_threads, pin_memory=True, sampler=self.train_sampler, drop_last=True, persistent_workers=False)

    def _make_model(self, local_rank):
        self.logger.info("Creating graph and optimizer...")
        model = get_model(cfg)
        model = model.cuda()
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

        optimizer = self.get_optimizer(model)
        model = NativeDDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

        start_epoch, model, optimizer = self.load_model(model, optimizer)
        model.train()
        self.start_epoch = start_epoch
        self.model = model
        self.optimizer = optimizer

    def _make_two_model(self, local_rank):
        shape_model_path = os.path.join('/home/yiyao/SOTA/simple_ho/outputs/8_15/dexycb29k_FuseBlock/model_dump', 'snapshot_800.pth.tar')
        pose_model_path = os.path.join('/home/yiyao/SOTA/simple_ho/outputs/8_15/dexycb29k_HandPose/model_dump', 'snapshot_1599.pth.tar')

        shape_model = FuseBlock().cuda()
        pose_model = HandPose().cuda()

        shape_ckpt = torch.load(shape_model_path)
        pose_ckpt = torch.load(pose_model_path)
        shape_model = NativeDDP(shape_model, device_ids=[local_rank], output_device=local_rank)
        pose_model = NativeDDP(pose_model, device_ids=[local_rank], output_device=local_rank)
        shape_model.load_state_dict(shape_ckpt['network'])
        pose_model.load_state_dict(pose_ckpt['network'])

        model = FuseHOI(pose_model, shape_model)
        rec_freeze(model.shape_block.module)
        rec_freeze(model.pose_block.module.backbone)
        rec_freeze(model.pose_block.module.neck)
        rec_freeze(model.pose_block.module.volume_head)
        model = NativeDDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        model.train()

        optimizer = self.get_optimizer(model)
        start_epoch = 0

        self.start_epoch = start_epoch
        self.model = model
        self.optimizer = optimizer

class Tester(Base):
    def __init__(self, local_rank, test_epoch):
        self.local_rank = local_rank
        self.test_epoch = test_epoch
        super(Tester, self).__init__(log_name = 'test_logs.txt')
    
    def _make_batch_generator(self):
        start_points = []
        end_points = []
        tot_test_samples = cfg.num_testset_samples

        division = tot_test_samples // cfg.num_gpus
        for i in range(cfg.num_gpus):
            start_point = i * division
            if i != cfg.num_gpus - 1:
                end_point = start_point + division
            else:
                end_point = tot_test_samples
            start_points.append(start_point)
            end_points.append(end_point)
        self.logger.info(f"Creating dataset from {start_points[self.local_rank]} to {end_points[self.local_rank]}")
        exec(f'from datasets.{cfg.testset_3d}.{cfg.testset_3d} import {cfg.testset_3d}')
        testset3d_db = eval(cfg.testset_3d)('test_' + cfg.testset_3d_split)

        self.testset_loader = HOIDataset(testset3d_db, cfg=cfg, mode='test')
        self.itr_per_epoch = math.ceil(len(self.testset_loader) / cfg.num_gpus / cfg.test_batch_size)
        self.batch_generator = DataLoader(dataset=self.testset_loader, batch_size=cfg.test_batch_size, shuffle=False, num_workers=cfg.num_threads, pin_memory=True, drop_last=False, persistent_workers=False)

    def _make_model(self, local_rank):
        model_path = os.path.join(cfg.model_dir, 'snapshot_%d.pth.tar' % self.test_epoch)
        assert os.path.exists(model_path), 'Cannot find model at ' + model_path
        self.logger.info('Load checkpoint from {}'.format(model_path))

        # prepare network
        self.logger.info("Creating graph...")
        model = get_model(cfg)
        model = model.cuda()
        model = NativeDDP(model, device_ids=[local_rank], output_device=local_rank)
        ckpt = torch.load(model_path)
        model.load_state_dict(ckpt['network'])
        model.eval()

        self.model = model
    
    def _make_two_model(self, local_rank):
        shape_model_path = os.path.join('/home/yiyao/SOTA/simple_ho/outputs/8_15/dexycb29k_FuseBlock/model_dump', 'snapshot_800.pth.tar')
        pose_model_path = os.path.join('/home/yiyao/SOTA/simple_ho/outputs/8_15/dexycb29k_HandPose/model_dump', 'snapshot_1599.pth.tar')

        shape_model = FuseBlock().cuda()
        pose_model = HandPose().cuda()

        shape_ckpt = torch.load(shape_model_path)
        pose_ckpt = torch.load(pose_model_path)
        shape_model = NativeDDP(shape_model, device_ids=[local_rank], output_device=local_rank)
        pose_model = NativeDDP(pose_model, device_ids=[local_rank], output_device=local_rank)
        shape_model.load_state_dict(shape_ckpt['network'])
        pose_model.load_state_dict(pose_ckpt['network'])

        shape_model.eval()
        pose_model.eval()

        return shape_model, pose_model