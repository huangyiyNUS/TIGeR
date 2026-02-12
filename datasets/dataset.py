import copy
import torch
import numpy as np
from datasets.base_dataset import BaseDataset
from playground.toolkit.camera import PerspectiveCamera
from kornia.geometry.conversions import rotation_matrix_to_axis_angle, axis_angle_to_rotation_matrix

from models.mano_utils.manopth.manolayer import ManoLayer
import open3d as o3d
import trimesh

class HOIDataset(BaseDataset):
    def __init__(self, db, cfg, mode='train'):
        super(HOIDataset, self).__init__(db, cfg, mode)
        self.recon_scale = cfg.recon_scale
        self.mano_layer = ManoLayer(flat_hand_mean=False,
                                ncomps=45,
                                side='right',
                                mano_root='/home/yiyao/SOTA/simple_ho/models/mano_utils/misc/mano',
                                use_pca=True)
        mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.01,
                                                            resolution=100)
        pcd = o3d.geometry.TriangleMesh.sample_points_uniformly(mesh_sphere, number_of_points=1024)
        self.template = np.asarray(pcd.points)
        self.cfg = cfg

    def load_obj(self, path):
        objMesh = trimesh.load(path, force='mesh')
        object_points, _ = trimesh.sample.sample_surface(objMesh, 1024)
        return object_points

    def __getitem__(self, index):
        # sample_data = copy.deepcopy(self.db[index])
        # index = self.mapping[index]
        sample_data = self.db[index]

        sample_key = sample_data['id']
        img_path = sample_data['img_path']
        mask_path = sample_data['mask_path']
        bbox = sample_data['bbox']

        # Load data from original dataset
        hand_joints_3d = torch.from_numpy(sample_data['hand_joints_3d'])
        hand_poses = torch.from_numpy(sample_data['hand_poses'])
        hand_shapes = torch.from_numpy(sample_data['hand_shapes'])
        # hand_trans = torch.from_numpy(sample_data['hand_trans'])

        # obj_center_3d = torch.from_numpy(sample_data['obj_center_3d'])
        obj_transform = torch.from_numpy(sample_data['obj_transform'])
        if self.cfg.trainset_3d == 'dexycb':
            # obj_verts = torch.from_numpy(sample_data['obj_verts']).float()
            # prior = torch.from_numpy(sample_data['obj_prior']).float()
            obj_verts = sample_data['obj_verts'].float()
            prior = sample_data['obj_prior'].float()
            template = sample_data['obj_temp'].float()
        else:
            # obj_verts = torch.from_numpy(self.load_obj(sample_data['obj_path'])).float()
            # obj_verts = torch.from_numpy(sample_data['obj_verts']).float()
            path = sample_data['obj_path']
            obj_verts = self.points[path]
            prior = obj_verts
            template = self.template
        
        # print("[sample_key]", sample_key)
        if self.use_lmdb and self.mode == 'train':
            img = self.load_img_lmdb(self.img_env, sample_key, (3, self.input_image_size[0], self.input_image_size[1]))
            mask = self.load_img_lmdb(self.mask_env, sample_key, (3, self.input_image_size[0], self.input_image_size[1]))
        else:
            img = self.load_img(img_path)
            mask = self.load_img(mask_path)

        camera = PerspectiveCamera(sample_data['fx'], sample_data['fy'], sample_data['cx'], sample_data['cy'])

        # data augmentation
        if self.mode == 'train' and self.cfg.trainset_3d == 'dexycb':
            trans, scale, rot, do_flip, color_scale = self.get_aug_config(self.dataset_name)
            rot_aug_mat = torch.from_numpy(np.array([[np.cos(np.deg2rad(-rot)), -np.sin(np.deg2rad(-rot)), 0], [np.sin(np.deg2rad(-rot)), np.cos(np.deg2rad(-rot)), 0], [0, 0, 1]], dtype=np.float32))
        else:
            trans, scale, rot, do_flip, color_scale = [0, 0], 1, 0., False, [1.0, 1.0, 1.0]
            rot_aug_mat = torch.from_numpy(np.array([[np.cos(np.deg2rad(-rot)), -np.sin(np.deg2rad(-rot)), 0], [np.sin(np.deg2rad(-rot)), np.cos(np.deg2rad(-rot)), 0], [0, 0, 1]], dtype=np.float32))
    
        if self.use_lmdb and self.mode == 'train':
            img, _ = self.generate_patch_image(img, [0, 0, self.input_image_size[1], self.input_image_size[0]], self.input_image_size, do_flip, scale, rot)
            mask, _ = self.generate_patch_image(mask, [0, 0, self.input_image_size[1], self.input_image_size[0]], self.input_image_size, do_flip, scale, rot)
        else:
            bbox[0] = bbox[0] + bbox[2] * trans[0]
            bbox[1] = bbox[1] + bbox[3] * trans[1]
            img, _ = self.generate_patch_image(img, bbox, self.input_image_size, do_flip, scale, rot)
            mask, _ = self.generate_patch_image(mask, bbox, self.input_image_size, do_flip, scale, rot)

        for i in range(3):
            img[:, :, i] = np.clip(img[:, :, i] * color_scale[i], 0, 255)
            mask[:, :, i] = np.clip(mask[:, :, i] * color_scale[i], 0, 255)

        camera.update_virtual_camera_after_crop(bbox)
        camera.update_intrinsics_after_resize((bbox[-1], bbox[-2]), self.input_image_size)
        if self.cfg.trainset_3d == 'obman':
            extrinsics= np.array([[1., 0., 0., 0.], [0., -1., 0., 0.],
                                  [0., 0., -1., 0.]]).astype(np.float32)
        else:
            extrinsics = camera.extrinsics
        rot_cam_extr = torch.from_numpy(extrinsics[:3, :3].T)

        if self.mode == 'train':
            rot_aug_mat = rot_aug_mat @ rot_cam_extr
        else:
            rot_aug_mat = rot_aug_mat @ rot_cam_extr
        img = self.image_transform(img)
        mask1 = self.mask_transform1(mask)
        mask2 = self.mask_transform2(mask)
        cam_intr = torch.from_numpy(camera.intrinsics)
        cam_extr = torch.from_numpy(camera.extrinsics)
        # if self.cfg.trainset_3d == 'obman':
        #     cam_extr = np.array([[1., 0., 0., 0.], [0., -1., 0., 0.],
        #                          [0., 0., -1., 0.]]).astype(np.float32)

        # Generate Mano hand by using info from original dataset
        beta = hand_shapes.unsqueeze(0)
        hand_pose = hand_poses.unsqueeze(0)
        # hand_tran = hand_trans.unsqueeze(0)

        if self.cfg.trainset_3d == 'dexycb':
            hand_trans = torch.from_numpy(sample_data['hand_trans'])
            hand_tran = hand_trans.unsqueeze(0)
            hand_verts, hand_jtr, _, _, _ = self.mano_layer(hand_pose, beta, hand_tran)
            hand_verts = hand_verts[0] # [778, 3]
            hand_jtr = hand_jtr[0] # [21, 3]
        elif self.cfg.trainset_3d == 'obman':
            hand_verts = torch.tensor(sample_data['hand_verts'])
            hand_jtr = torch.tensor(sample_data['hand_jtrs'])

        hand_verts = torch.mm(rot_aug_mat, hand_verts.transpose(1,0)).transpose(1,0)
        hand_jtr = torch.mm(rot_aug_mat, hand_jtr.transpose(1,0)).transpose(1,0)
        # hand_poses[:3] = rotation_matrix_to_axis_angle(rot_aug_mat @ axis_angle_to_rotation_matrix(hand_poses[:3].unsqueeze(0))).squeeze(0)

        # Load posed object
        obj_verts = torch.mm(rot_aug_mat, obj_verts.transpose(1, 0)).transpose(1, 0)
        # obj_center_3d = torch.mm(rot_aug_mat, obj_center_3d.unsqueeze(1)).squeeze()
        if self.cfg.trainset_3d == 'dexycb':
            trans_with_rot = torch.zeros((4, 4))
            trans_with_rot[:3, :3] = rot_aug_mat
            trans_with_rot[3, 3] = 1.
            obj_transform = torch.mm(trans_with_rot, obj_transform)
            aug_rot = obj_transform[:3, :3].T
            aug_trans = obj_transform[:3, 3]
            # obj_transform[:3, 3] = obj_transform[:3, 3] - hand_joints_3d[0]
        elif self.cfg.trainset_3d == 'obman':
            trans_with_rot = np.zeros((4, 4))
            trans_with_rot[:3, :3] = cam_extr[:3, :3]
            trans_with_rot[3, 3] = 1.
            obj_transform = trans_with_rot.dot(obj_transform)
            aug_rot = obj_transform[:3, :3].T
            aug_trans = obj_transform[:3, 3]

        hand_joints_3d = torch.mm(rot_aug_mat, hand_joints_3d.transpose(1,0)).transpose(1,0)
        hand_center_3d = hand_joints_3d[0]
        # hand_verts = hand_verts - hand_center_3d
        # obj_verts = obj_verts - hand_center_3d

        input_iter = dict(img=img, mask1=mask1, mask2=mask2, camera=cam_intr, trans=aug_trans, rot=aug_rot, prior=prior, template=template)
        label_iter = dict(obj_verts=obj_verts, hand_joints_3d=hand_joints_3d, hand_verts=hand_verts, hand_jtr=hand_jtr)
        meta_iter = dict(id=sample_key, hand_center_3d=hand_center_3d, hand_poses=hand_poses, hand_shapes=hand_shapes, obj_transform=obj_transform)

        return input_iter, label_iter, meta_iter