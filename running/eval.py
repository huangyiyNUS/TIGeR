import os
import yaml
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
from multiprocessing import Process, Queue
from _init_paths import add_path

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', '-e', required=True, type=str)
    parser.add_argument('--num_proc', default=1, type=int)
    args = parser.parse_args()

    return args

def evaluate(queue, db, output_dir, mapping):
    for idx, sample in tqdm(enumerate(db.data)):
        error_dict = db._evaluate(output_dir, idx)
        queue.put([tuple(error_dict.values())])
    # for idx in mapping:
    #     error_dict = db._evaluate(output_dir, idx)
    #     queue.put([tuple(error_dict.values())])

import torch
def main():
    args = parse_args()
    add_path('../datasets')
    testset = args.dir.strip('/').split('/')[-1].split('_')[1]
    from datasets.dexycb.dexycb import dexycb
    from datasets.obman.obman import obman

    data_root = '../datasets/dexycb/data/'
    from datasets.dexycb.toolkit import _SUBJECTS
    mesh_obj_source = ''

    with open(os.path.join(args.dir, '../exp.yaml'), 'r') as f:
        cfg = yaml.safe_load(f)
    
    # if cfg.mapping == True:
    # mapping = torch.load('/home/yiyao/SOTA/simple_ho/datasets/dexycb/ycb_idx/test/ycb_3.pt')
    # cfg['num_testset_samples'] = len(mapping)

    start_points = []
    end_points = []
    division = cfg['num_testset_samples'] // args.num_proc
    for i in range(args.num_proc):
        start_point = i * division
        if i != args.num_proc - 1:
            end_point = start_point + division
        else:
            end_point = cfg['num_testset_samples']
        start_points.append(start_point)
        end_points.append(end_point)

    for i in range(1, 2):
        mapping = torch.load('/home/yiyao/SOTA/simple_ho/datasets/dexycb/ycb_idx/test/ycb_{}.pt'.format(i))
        queue = Queue()
        process_list = []
        for i in range(args.num_proc):
            testset_db = eval(testset)('test_' + cfg['testset_3d_split'], start_points[i], end_points[i])
            p = Process(target=evaluate, args=(queue, testset_db, args.dir, mapping))
            p.start()
            process_list.append(p)

        summary = []
        for p in process_list:
            while p.is_alive():
                while False == queue.empty():
                    data = queue.get()
                    summary = summary + data
        
        for p in process_list:
            p.join()

        summary = sorted(summary, reverse=False, key=lambda result: result[0])
        summary_filename = "eval_result.txt"

        with open(os.path.join(args.dir, summary_filename), "w") as f:
            eval_result = [[] for i in range(3)]
            name_list = ['sample_id', 'chamfer obj', 'fs_obj@5mm', 'fs_obj@10mm']
            data_list = []
            for idx, result in enumerate(summary):
                data_sample = [result[0]]
                for i in range(3):
                    if result[i + 1] is not None:
                        eval_result[i].append(result[i + 1])
                        data_sample.append(result[i + 1].round(3))
                    else:
                        data_sample.append(result[i + 1])
                data_list.append(data_sample)
            f.write(pd.DataFrame(data_list, columns=name_list, index=[''] * len(summary), dtype=str).to_string())
            f.write('\n')

            for idx, _ in enumerate(eval_result):
                new_array = []
                for number in eval_result[idx]:
                    if not np.isnan(number) and number is not None:
                        new_array.append(number)
                eval_result[idx] = new_array

            print("[len]", len(eval_result[0]))
            mean_chamfer_obj = "mean obj chamfer: {}\n".format(np.mean(eval_result[0]))
            median_chamfer_obj = "median obj chamfer: {}\n".format(np.median(eval_result[0]))
            fscore_obj_1 = "f-score obj @ 5mm: {}\n".format(np.mean(eval_result[1]))
            fscore_obj_5 = "f-score obj @ 10mm: {}\n".format(np.mean(eval_result[2]))

            print(mean_chamfer_obj); f.write(mean_chamfer_obj)
            print(median_chamfer_obj); f.write(median_chamfer_obj)
            print(fscore_obj_1); f.write(fscore_obj_1)
            print(fscore_obj_5); f.write(fscore_obj_5)

if __name__ == "__main__":
    main()