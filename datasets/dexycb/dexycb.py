import os
import json
import torch
import trimesh
import numpy as np
from datasets.dexycb.toolkit import _SUBJECTS, _SERIALS, _YCB_CLASSES, read_obj
from pycocotools.coco import COCO
from scipy.spatial import cKDTree as KDTree
from vis.visual import visual_eval
import cv2
from matplotlib import pyplot as plt
from torchvision import transforms

def split_obj_from_mesh(objMesh):
    object_points1, _ = trimesh.sample.sample_surface(objMesh, 128)
    object_points2, _ = trimesh.sample.sample_surface(objMesh, 384)
    object_points3, _ = trimesh.sample.sample_surface(objMesh, 512)
    obj_pc = np.concatenate((object_points1,object_points2,object_points3), axis=0)
    return obj_pc

class dexycb:
    ycb_classes = _YCB_CLASSES
    def __init__(self, data_split, start_point=None, end_point=None, video_mode=False):
        self.name = 'dexycb'
        self.data_split = data_split
        self.start_point = start_point
        self.end_point = end_point

        self.stage_split = '_'.join(data_split.split('_')[:-1])
        split = self.stage_split.split('_')[-1] # train
        self.cur_dir = os.path.dirname(__file__) # datasets/dexycb
        self.img_source = os.path.join(self.cur_dir, 'data', f'rgb_s0') # datasets/dexycb/data/rgb_s0(.lmdb)
        self.mask_source = os.path.join(self.cur_dir, 'data', f'mask_s0')

        with open(os.path.join(self.cur_dir, 'splits', self.data_split + '.json'), 'r') as f:
            self.split = json.load(f)
        self.split = [int(idx) for idx in self.split]

        self.anno_file = os.path.join(self.cur_dir, f'{self.name}_{self.stage_split}_s0.json') # datasets/dexycb/dexycb_train_s0.json
        self.image_size = (480, 640)
        self.subject = _SUBJECTS
        self.camera = _SERIALS

        # load object
        objName_list = os.listdir(os.path.join(self.cur_dir, 'data', 'models'))
        # objmesh_all = {}
        # objects_point_all = {}

        # for i in range(len(objName_list)):
        #     mesh_path = os.path.join(self.cur_dir, 'data', 'models', objName_list[i], 'textured_simple.obj')
        #     # objMesh = read_obj(mesh_path)
        #     # object_points = np.loadtxt(os.path.join(self.cur_dir, 'data', 'models', objName_list[i], 'points.xyz'))
        #     objMesh = trimesh.load(mesh_path, process=False)
        #     object_points = split_obj_from_mesh(objMesh)
        #     # object_points, _ = trimesh.sample.sample_surface(objMesh, 1024)
        #     objmesh_all[objName_list[i]] = objMesh
        #     objects_point_all[objName_list[i]] = object_points[:1024]
        # self.objmesh_all = objmesh_all
        # self.objects_point_all = objects_point_all

        self.prior_all = {}
        self.temp = {}
        for i in range(len(objName_list)):
            prior_path = os.path.join(self.cur_dir, '..', '..', 'preprocess', 'Dexycb', 'icp', 'prior', objName_list[i]+'.pth')
            temp_path = os.path.join(self.cur_dir, '..', '..', 'preprocess', 'Dexycb', 'icp', 'template', objName_list[i]+'.pth')
            prior_points = torch.load(prior_path)
            temp_points = torch.load(temp_path)
            self.prior_all[objName_list[i]] = prior_points
            self.temp[objName_list[i]] = temp_points

        self.data = self.load_data()
    
    def load_data(self):
        db = COCO(self.anno_file)
        data = []
        if self.start_point is None:
            self.start_point = 0
        if self.end_point is None:
            self.end_point = len(self.split)

        for aid in self.split[self.start_point:self.end_point]:
            sample = dict()
            ann = db.anns[aid]
            img_data = db.loadImgs(ann['image_id'])[0]

            # file name
            sample['id'] = img_data['file_name']
            sample['subject_id'] = _SUBJECTS[int(sample['id'].split('_')[0]) - 1]
            sample['video_id'] = '_'.join(sample['id'].split('_')[1:3])
            sample['cam_id'] = sample['id'].split('_')[-2]
            sample['frame_id'] = sample['id'].split('_')[-1].rjust(6, '0')
            sample['ycb_id'] = ann['ycb_id']

            sample['img_path'] = os.path.join(self.cur_dir, 'data', sample['subject_id'], sample['video_id'], sample['cam_id'], 'color_' + sample['frame_id'] + '.jpg')
            sample['mask_path'] = os.path.join(self.cur_dir, 'data', sample['subject_id'], sample['video_id'], sample['cam_id'], 'mask_' + sample['frame_id'] + '.jpg')

            sample['fx'] = ann['fx']
            sample['fy'] = ann['fy']
            sample['cx'] = ann['cx']
            sample['cy'] = ann['cy']

            sample['bbox'] = ann['bbox']
            sample['hand_side'] = np.array(1)
            sample['hand_joints_3d'] = np.array(ann['hand_joints_3d'], dtype=np.float32)
            sample['hand_poses'] = np.array(ann['hand_poses'], dtype=np.float32)
            sample['hand_shapes'] = np.array(ann['hand_shapes'], dtype=np.float32)
            sample['hand_trans'] = np.array(ann['hand_trans'], dtype=np.float32)
            sample['obj_transform'] = np.array(ann['obj_transform'], dtype=np.float32)
            sample['obj_corners_3d'] = np.array(ann['obj_corners_3d'], dtype=np.float32)
            sample['obj_rest_corners_3d'] = np.array(ann['obj_rest_corners_3d'], dtype=np.float32)
            sample['obj_center_3d'] = np.array(ann['obj_center_3d'], dtype=np.float32)
            sample['ycb_ids'] = ann['ycb_id']

            object_rotation = sample['obj_transform'][:3, :3]
            object_trs = sample['obj_transform'][:3, 3]

            object_name = self.ycb_classes[sample['ycb_ids']]
            obj_point_model = self.temp[object_name]
            # obj_face = self.objmesh_all[object_name]['f']

            sample['obj_verts'] = (np.matmul(obj_point_model, object_rotation.T) + object_trs)
            sample['obj_temp'] = obj_point_model
            sample['obj_prior'] = self.prior_all[object_name]
            # sample['obj_faces'] = obj_face

            data.append(sample)
        
        return data

    def _evaluate(self, output_path, idx):
        fig = plt.figure(figsize=(12, 4))
        
        sample = self.data[idx]
        sample_idx = sample['id']
        ycb_id = _YCB_CLASSES[int(sample['ycb_id'])]

        # get input image:
        sample['subject_id'] = _SUBJECTS[int(sample['id'].split('_')[0]) - 1]
        sample['video_id'] = '_'.join(sample['id'].split('_')[1:3])
        sample['cam_id'] = sample['id'].split('_')[-2]
        sample['frame_id'] = sample['id'].split('_')[-1].rjust(6, '0')
        sample['img_path'] = os.path.join(self.cur_dir, 'data', sample['subject_id'], sample['video_id'], sample['cam_id'], 'color_' + sample['frame_id'] + '.jpg')
        img = cv2.imread(sample['img_path'], cv2.IMREAD_UNCHANGED)
        img = img.astype(np.uint8)
        img = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.ToTensor(),
                    # transforms.Normalize([0.5, 0.5, 0.5], [1, 1, 1])
        ])(img).permute(1,2,0)
        img = torch.cat([img[:,:,2].unsqueeze(-1), img[:,:,1].unsqueeze(-1), img[:,:,0].unsqueeze(-1)], dim=2)

        pred_obj_points_path = os.path.join(output_path, 'obj_pc', sample_idx + '_obj.pth')
        gt_obj_points_path = os.path.join(output_path, 'obj_pc_gt', sample_idx + '_obj.pth')

        gSDF_gt_path = '/home/yiyao/SOTA/gSDF/datasets/dexycb/data/mesh_data/mesh_obj/' + sample_idx + '.obj'
        gSDF_path = "/home/yiyao/SOTA/old_gSDF/outputs/hsdf_osdf_1net/dexycbs0_29k_resnet18_h1_o1_sdf5_cls0_mano1_d0_ot1_or0_hand_kine_6_obj_kine_6_np2000_e1600_ae1201_pe0_scale6.2_b256_hsw0.5_osw0.5_hcw0.0_mjw0.5_msw5e-07_mpw5e-05_vw0.5_ocrw0.0/result_dexycb_gt_0/sdf_mesh/"
        gSDF_obj_points_path = os.path.join(gSDF_path, sample_idx + '_obj.ply')

        try:
            pred_obj_points = torch.load(pred_obj_points_path, map_location=torch.device('cpu'))
            gt_obj_points = torch.load(gt_obj_points_path, map_location=torch.device('cpu'))

            gSDF_obj_mesh = trimesh.load(gSDF_obj_points_path, process=False)
            gSDF_obj_points, _ = trimesh.sample.sample_surface(gSDF_obj_mesh, 30000)
            gSDF_gt_mesh = trimesh.load(gSDF_gt_path, process=False)
            gSDF_gt_points, _ = trimesh.sample.sample_surface(gSDF_gt_mesh, 30000)

            pred_obj_points *= 100.
            gt_obj_points *= 100.
            gSDF_obj_points *= 100.
            gSDF_gt_points *= 100.

            pred_obj_points = pred_obj_points - pred_obj_points.mean(axis=0)
            gt_obj_points = gt_obj_points - gt_obj_points.mean(axis=0)
            gSDF_obj_points = gSDF_obj_points - gSDF_obj_points.mean(axis=0)
            gSDF_gt_points = gSDF_gt_points - gSDF_gt_points.mean(axis=0)

            pred_obj_points = gSDF_obj_points
            gt_obj_points = gSDF_gt_points

            # gt_obj_points = gSDF_obj_points - gSDF_obj_points.mean(axis=0)
            # print("[pred]", pred_obj_points.mean(axis=0), " [gt]", gSDF_obj_points.mean(axis=0))

            # eval_img_path = '/home/yiyao/SOTA/simple_ho/outputs/8_15/dexycb29k_FuseHOI/eval_img/' + sample_idx + '.jpg'
            # visual_eval(fig, img, pred_obj_points, gSDF_obj_points, gt_obj_points, eval_img_path)

            # one direction
            gen_points_kd_tree = KDTree(pred_obj_points)
            one_distances, one_vertex_ids = gen_points_kd_tree.query(gt_obj_points)
            gt_to_gen_chamfer = np.mean(np.square(one_distances))
            # other direction
            gt_points_kd_tree = KDTree(gt_obj_points)
            two_distances, two_vertex_ids = gt_points_kd_tree.query(pred_obj_points)
            gen_to_gt_chamfer = np.mean(np.square(two_distances))
            chamfer_obj = gt_to_gen_chamfer + gen_to_gt_chamfer

            threshold = 0.5 # 5 mm
            precision_1 = np.mean(one_distances < threshold).astype(np.float32)
            precision_2 = np.mean(two_distances < threshold).astype(np.float32)
            fscore_obj_5 = 2 * precision_1 * precision_2 / (precision_1 + precision_2 + 1e-7)

            threshold = 1.0 # 10 mm
            precision_1 = np.mean(one_distances < threshold).astype(np.float32)
            precision_2 = np.mean(two_distances < threshold).astype(np.float32)
            fscore_obj_1 = 2 * precision_1 * precision_2 / (precision_1 + precision_2 + 1e-7)
        except:
            chamfer_obj = None
            fscore_obj_1 = None
            fscore_obj_5 = None

        error_dict = {}
        error_dict['id'] = sample_idx
        # error_dict['object_name'] = ycb_id
        error_dict['chamfer_obj'] = chamfer_obj
        error_dict['fscore_obj_1'] = fscore_obj_1
        error_dict['fscore_obj_5'] = fscore_obj_5

        return error_dict
    
    def mapping_len(self):
        return len(self.mapping)