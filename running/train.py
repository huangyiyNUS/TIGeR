import argparse
import os
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
from _init_paths import add_path, this_dir
from loguru import logger
import warnings
from matplotlib import pyplot as plt
from vis.visual import visualize, hand_visualize, visualize_trans
import wandb

wandb.init(
    # set the wandb project where this run will be logged
    project="simple_ho",

    # track hyperparameters and run metadata
    config={
    "learning_rate": 1e5,
    "architecture": "sho",
    "dataset": "obman",
    "epochs": 1600,
    }
)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slurm", dest="slurm", action='store_true')
    parser.add_argument('--cfg', '-e', required=True, type=str)
    parser.add_argument('--gpu', type=str, dest='gpu_ids')
    parser.add_argument('--local_rank', default=0, type=int)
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
    add_path(os.path.join(os.path.dirname(os.path.abspath(args.cfg)), os.pardir))
    from config import cfg, update_config
    from playground.base import Trainer, Tester
    from playground.toolkit.dist_utils import reduce_tensor
    update_config(cfg, args)

    cudnn.benchmark = True
    local_rank = args.local_rank
    device = 'cuda:%d' % local_rank
    torch.cuda.set_device(local_rank)

    local_rank = args.local_rank
    device = 'cuda:%d' % local_rank
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend='nccl', init_method='env://')
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    logger.info('Distributed Process %d, Total %d.' % (args.local_rank, world_size))

    if local_rank == 0:
        writer_dict = {'writer': SummaryWriter(log_dir = cfg.log_dir), 'train_global_steps': 0}

    trainer = Trainer()
    trainer._make_batch_generator()
    if cfg.model_name == 'FuseHOI':
        trainer._make_two_model(local_rank)
    else:
        trainer._make_model(local_rank)

    fig = plt.figure(figsize=(12, 12))
    # train
    for epoch in range(trainer.start_epoch, cfg.end_epoch):
        trainer.tot_timer.tic()
        trainer.read_timer.tic()
        trainer.train_sampler.set_epoch(epoch)

        for itr, (inputs, targets, metas) in enumerate(trainer.batch_generator):
            trainer.set_lr(epoch, itr)
            trainer.read_timer.toc()
            trainer.gpu_timer.tic()

            for k, v in inputs.items():
                if isinstance(v, list):
                    for i in range(len(v)):
                        inputs[k][i] = inputs[k][i].cuda(non_blocking=True)
                else:
                    inputs[k] = inputs[k].cuda(non_blocking=True)

            for k, v in targets.items():
                if isinstance(v, list):
                    for i in range(len(v)):
                        targets[k][i] = targets[k][i].cuda(non_blocking=True)
                else:
                    targets[k] = targets[k].cuda(non_blocking=True)
            
            metas['epoch'] = epoch
            for k, v in metas.items():
                if k != 'id' and k != 'epoch' and k != 'obj_id':
                    if isinstance(v, list):
                        for i in range(len(v)):
                            metas[k][i] = metas[k][i].cuda(non_blocking=True)
                    else:
                        metas[k] = metas[k].cuda(non_blocking=True)
            
            # forward
            trainer.optimizer.zero_grad()
            results, loss = trainer.model.module(inputs, targets, metas)
            all_loss = sum(loss[k] for k in loss)
            all_loss.backward()

            wandb.log({"loss": all_loss})
            # for name, param in trainer.model.named_parameters():
            #     if param.grad is None:
            #         print(name)

            trainer.optimizer.step()
            torch.cuda.synchronize()

            trainer.gpu_timer.toc()
            screen = [
                'Epoch %d/%d itr %d/%d:' % (epoch, cfg.end_epoch, itr, trainer.itr_per_epoch),
                'lr: %g' % (trainer.get_lr()),
                'speed: %.2f(%.2fs r%.2f)s/itr' % (trainer.tot_timer.average_time, trainer.gpu_timer.average_time, trainer.read_timer.average_time),
                '%.2fs/epoch' % (trainer.tot_timer.average_time * trainer.itr_per_epoch),
                ]

            record_dict = {}
            for k, v in loss.items():
                record_dict[k] = reduce_tensor(v.detach(), world_size) * 1000.
            screen += ['%s: %.3f' % ('loss_' + k, v) for k, v in record_dict.items()]

            if local_rank == 0:
                tb_writer = writer_dict['writer']
                global_steps = writer_dict['train_global_steps']
                if itr % 10 == 0:
                    trainer.logger.info(' '.join(screen))
                    for k, v in record_dict.items():
                        tb_writer.add_scalar('loss_' + k, v, global_steps)
                    tb_writer.add_scalar('lr', trainer.get_lr(), global_steps)
                    writer_dict['train_global_steps'] = global_steps + 10
                if itr % 50 == 0:
                    vis_path = cfg.vis_dir + "/{}_{}.jpg".format(epoch, itr)
                    if cfg.model_name == 'FuseBlock' or cfg.model_name == 'Hasson19':
                        visualize(vis_path, fig, inputs, targets, results)
                    elif cfg.model_name == 'HandPose' or cfg.model_name == 'FuseHOI':
                        hand_visualize(vis_path, fig, inputs, targets, results)
                    elif cfg.model_name == 'TransHOI':
                        visualize_trans(vis_path, fig, inputs, targets, results)

            trainer.tot_timer.toc()
            trainer.tot_timer.tic()
            trainer.read_timer.tic()

        if local_rank == 0 and (epoch % cfg.model_save_freq == 0 or epoch == cfg.end_epoch - 1):
            trainer.save_model({
                'epoch': epoch,
                'model': trainer.model,
                'network': trainer.model.state_dict(),
                'optimizer': trainer.optimizer.state_dict(),
            }, epoch)
            writer_dict['writer'].close()
        
    torch.cuda.empty_cache()
    # tester = Tester(local_rank, cfg.end_epoch - 1)
    # tester._make_batch_generator()
    # tester._make_model(local_rank)

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()