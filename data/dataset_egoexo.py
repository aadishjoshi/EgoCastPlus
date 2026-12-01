import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import json
import os
import shutil
import random
from PIL import Image
from tqdm import tqdm
import multiprocessing
import random
import threading
import glob
import skimage.io as io
import torchvision.transforms as T
from tqdm import tqdm
import matplotlib.pyplot as plt
import joblib
#from mpi4py import MPI
from scipy.spatial.transform import Rotation as R
from utils.utils_gt_clean import gt_clean_config, clean_annotation, summarize_stats

# seeding is done in the training script from opt['train']['manual_seed']

def my_collate_multiprocessing(batch):

    images = [sample['image'] for sample in batch]
    condition = torch.stack([sample['cond'] for sample in batch])
    skeletons_window = torch.stack([sample['gt'] for sample in batch])
    head_offset = torch.stack([sample['offset'] for sample in batch])
    aria_window = torch.stack([sample['aria'] for sample in batch])
    frames_window = [sample['t'] for sample in batch]
    flags_window = torch.stack([sample['visible'] for sample in batch])
    take_name = [sample['take_name'] for sample in batch]
    take_uid = [sample['take_uid'] for sample in batch]
    
    return {
        'image':images, 
        'cond': condition, 
        'gt': skeletons_window,
        'visible': flags_window,
        't': frames_window,
        'aria': aria_window,
        'offset':head_offset,
        'take_name':take_name,
        'take_uid':take_uid}


def my_collate(batch):
    images = [sample['image'] for sample in batch]
    conds = torch.stack([sample['cond'] for sample in batch])
    gts = torch.stack([sample['gt'] for sample in batch])
    offsets = torch.stack([sample['offset'] for sample in batch])
    activities = [sample['activity'] for sample in batch]
    return {
        'image': images,
        'cond': conds,
        'gt': gts,
        'offset': offsets,
        'activity': activities}

class Dataset_EgoExo_images(Dataset):
    """Stage-1 dataset. With opt['depth_model'] it also returns 'depth': window x 1 x 224 x 224 depth maps
    precomputed by precompute_depth.py into <dataroot>/<depth_folder>/<take_uid>/<frame>.png
    (default depth_folder: image_takes/aria_214_depth)."""
    def __init__(self, opt, root="dataset", slice_window=21,
                image_folder="image_takes/aria_214", use_pseudo=False):
        super(Dataset_EgoExo_images,self).__init__()
        self.root = opt.get('dataroot',root) 
        self.split = opt['split']

        print('loading from root:',self.root)
        self.root_poses = os.path.join(self.root, "annotations", "ego_pose", self.split, "body")
        self.use_pseudo = opt['use_pseudo']
        self.use_rot = opt["use_rot"]
        self.coord = opt["coord"]
        self.slice_window =  slice_window
        # optional cleaning of the GT annotations (utils/utils_gt_clean.py), before any coordinate change
        self.gt_clean = gt_clean_config(opt.get('gt_clean'))
        self.gt_clean_stats = []
        # load sequences paths
        
        self.image_folder = self.root+'/'+ image_folder
        self.depth_model = bool(opt.get('depth_model'))
        self.depth_folder = os.path.join(self.root, opt.get('depth_folder') or image_folder + '_depth')
        
        manually_annotated_takes = sorted(os.listdir(os.path.join(self.root_poses,"annotation")))
        manually_annotated_takes = [take.split(".")[0] for take in manually_annotated_takes]

        #Some video takes folders are empty when downloading them from egoexo-4D and need to be removed.

        if opt['video_model']:
            video_takes = set(os.listdir(self.image_folder))  # Use a set for O(1) lookups

            manually_annotated_takes = [take for take in manually_annotated_takes if take in video_takes]
        if self.depth_model:
            if not os.path.isdir(self.depth_folder):
                raise FileNotFoundError('depth folder [{}] not found: run precompute_depth.py first'.format(self.depth_folder))
            depth_takes = set(os.listdir(self.depth_folder))
            manually_annotated_takes = [take for take in manually_annotated_takes if take in depth_takes]

        
        if self.use_pseudo:
            pseudo_annotated_takes = sorted(os.listdir(os.path.join(self.root_poses,"automatic")))
            pseudo_annotated_takes = [take.split(".")[0] for take in pseudo_annotated_takes]
        
        cameras = os.listdir(self.root_poses.replace("body", "camera_pose"))
        self.metadata = json.load(open(os.path.join(self.root,"takes.json")))
        
        self.takes_uids = pseudo_annotated_takes if self.use_pseudo else manually_annotated_takes
        self.takes_metadata = {}
        img_list = os.listdir(self.image_folder)
        for take_uid in self.takes_uids:
            take_temp = self.get_metadata_take(take_uid)
            if take_temp and 'bouldering' not in take_temp['take_name']:
                self.takes_metadata[take_uid] = take_temp

        self.poses = {}
        self.trajectories = {}
        self.cameras = {}
        manually = 0
        no_man = 0
        no_cam = 0
        no_cam_list = []
        for take_uid in tqdm(self.takes_metadata):
            trajectory = {}

            if take_uid+".json" in cameras:
                camera_json = json.load(open(os.path.join(self.root_poses.replace("body", "camera_pose"),take_uid+".json")))
                take_name = camera_json['metadata']['take_name']
                self.cameras[take_uid] = camera_json
                if not take_uid in manually_annotated_takes:
         
                    no_man +=1
                if self.use_pseudo and take_uid in pseudo_annotated_takes:
                    pose_json = json.load(open(os.path.join(self.root_poses,"automatic",take_uid+".json")))
                    if (len(pose_json) > (self.slice_window +2)) and self.split == "train":
                        ann, traj = self.translate_poses(pose_json, camera_json, self.coord, self.use_rot)
                        if len(traj) > (self.slice_window +2):
                            self.poses[take_uid] = ann
                            self.trajectories[take_uid] = traj
                    elif self.split != "train":
                        ann, traj = self.translate_poses(pose_json, camera_json, self.coord, self.use_rot)
                        self.poses[take_uid] = ann
                        self.trajectories[take_uid] = traj
                elif take_uid in manually_annotated_takes:
                    pose_json = json.load(open(os.path.join(self.root_poses,"annotation",take_uid+".json")))
                    if (len(pose_json) > (self.slice_window +2)) and self.split == "train":
                        ann, traj = self.translate_poses(pose_json, camera_json, self.coord, self.use_rot)
                        if len(traj) > (self.slice_window +2):
                            self.poses[take_uid] = ann
                            self.trajectories[take_uid] = traj
                    elif self.split != "train":
                        ann, traj = self.translate_poses(pose_json, camera_json, self.coord, self.use_rot)
                        self.poses[take_uid] = ann
                        self.trajectories[take_uid] = traj

            else:
                #print("No take uid {} in camera poses".format(take_uid))
                no_cam += 1
                no_cam_list.append(take_uid)
        new_pose = {}
        for pose in self.poses:
            #if(len(self.poses[pose]))>self.slice_window+2:
            if self.poses[pose]:  # empty: dropped by gt_clean
                new_pose[pose] = self.poses[pose]
        self.poses = new_pose
        if self.gt_clean:
            print('[{}] {}'.format(self.split, summarize_stats(self.gt_clean_stats)))

        #Keep only frames with an extracted image (and depth map); drop takes whose folders are empty or too short.
        if opt['video_model'] or self.depth_model:
            min_frames = self.slice_window + 1 if self.split == "train" else 1
            dropped = 0
            for take_uid in list(self.poses.keys()):
                available = None
                folders = ([self.image_folder] if opt['video_model'] else []) + ([self.depth_folder] if self.depth_model else [])
                for folder in folders:
                    take_dir = os.path.join(folder, take_uid)
                    frames_ = {f[:-4] for f in os.listdir(take_dir) if f.endswith(".png")} if os.path.isdir(take_dir) else set()
                    available = frames_ if available is None else available & frames_
                frames = {k: v for k, v in self.poses[take_uid].items() if k in available}
                if len(frames) < min_frames:
                    del self.poses[take_uid]
                    self.trajectories.pop(take_uid, None)
                    dropped += 1
                else:
                    self.poses[take_uid] = frames
            print('Dropped {} takes with missing/insufficient images'.format(dropped))

        self.joint_idxs = [i for i in range(17)]
        self.joint_names = ['nose','left-eye','right-eye','left-ear','right-ear','left-shoulder','right-shoulder','left-elbow','right-elbow','left-wrist','right-wrist','left-hip','right-hip','left-knee','right-knee','left-ankle','right-ankle']
        self.single_joint = opt['single_joint']
        self.video_model = opt['video_model']
        # whole takes for the train split too (used to export stage-1 predictions)
        self.full_sequence = opt.get('full_sequence', False)
        self.image_transforms = T.Compose([
            T.Resize(224),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        #self.image_folder =  image_folder
        self.poses_takes_uids = list(self.poses.keys())
        

        print('Dataset lenght: {}'.format(len(self.poses)))
        print('Split: {}'.format(self.split))
        print('No Manually: {}'.format(no_man))
        print('No camera: {}'.format(no_cam))
        print('No camera list: {}'.format(no_cam_list))

    def translate_poses(self, anno, cams, coord,use_rot=False):
        if self.gt_clean:  # raw annotations are in world coordinates here; a dropped take comes back empty
            anno, stats = clean_annotation(anno, self.gt_clean)
            self.gt_clean_stats.append(stats)
            if anno is None:
                return {}, {}
        trajectory = {}
        to_remove = []
        for key in cams.keys():
            if "aria" in key:
                aria_key =  key
                break
        first = next(iter(anno))
        first_cam =  cams[aria_key]['camera_extrinsics'][first]
        T_first_camera = np.eye(4)
        T_first_camera[:3, :] = np.array(first_cam)
        for frame in anno:
            try:
                current_anno = anno[frame]
                current_cam =  cams[aria_key]['camera_extrinsics'][frame]
                T_world_camera_ = np.eye(4)
                T_world_camera_[:3, :] = np.array(current_cam)
                
                if coord == 'global':
                    T_world_camera = np.linalg.inv(T_world_camera_)
                elif coord == 'aria':
                    T_world_camera = np.dot(T_first_camera,np.linalg.inv(T_world_camera_))
                else:
                    T_world_camera = T_world_camera_
                assert len(current_anno) != 0 
                for idx in range(len(current_anno)):
                    joints = current_anno[idx]["annotation3D"]
                    for joint_name in joints:
                        joint4d = np.ones(4)
                        joint4d[:3] = np.array([joints[joint_name]["x"], joints[joint_name]["y"], joints[joint_name]["z"]])
                        if coord == 'global':
                            new_joint4d = joint4d
                        elif coord == 'aria':
                            new_joint4d = T_first_camera.dot(joint4d)
                        else:
                            new_joint4d = T_world_camera_.dot(joint4d) #The skels always stay in 0,0,0 wrt their camera frame
                        joints[joint_name]["x"] = new_joint4d[0]
                        joints[joint_name]["y"] = new_joint4d[1]
                        joints[joint_name]["z"] = new_joint4d[2]
                    current_anno[idx]["annotation3D"] = joints
                traj = T_world_camera[:3,3]
                rot = R.from_matrix(T_world_camera[:3,:3])
                q_rot = rot.as_quat()
                if use_rot:
                    traj = np.concatenate([traj,q_rot])
                trajectory[frame] = traj
            except:
                to_remove.append(frame)
            anno[frame] = current_anno
        keys_old = list(anno.keys())
        for frame in keys_old:
            if frame in to_remove:
                del anno[frame]
        return anno, trajectory

    def get_metadata_take(self, uid):
        for take in self.metadata:
            if take["take_uid"]==uid:
                return take
    def get_metadata_take_from_name(self, name):
        for take in self.metadata:
            if take["_s3_root_dir"].split("/")[-1]==name:
                return take
    def parse_skeleton(self, skeleton):
        poses = []
        flags = []
        keypoints = skeleton.keys()
        for keyp in self.joint_names:
            if keyp in keypoints:
                flags.append(1) #visible
                poses.append([skeleton[keyp]['x'], skeleton[keyp]['y'], skeleton[keyp]['z']]) #visible
            else:
                flags.append(0) #not visible
                poses.append([-1,-1,-1]) #not visible
        return poses, flags

    def __getitem__(self, index):
        take_uid = self.poses_takes_uids[index]
        pose = self.poses[take_uid]
        aria_trajectory =  self.trajectories[take_uid]

        capture_frames =  list(pose.keys())

        if self.split == "train" and not self.full_sequence:
            frames_idx = random.randint(self.slice_window, len(capture_frames)-1)
            frames_window = capture_frames[frames_idx-self.slice_window: frames_idx]
        else:
            frames_window = capture_frames
        images_window = []
        depth_window = []
        skeletons_window = []
        flags_window = []
        t_window = []
        aria_window = []
        #choose images

        for frame in frames_window:
            t_window.append(int(frame))
            skeleton = pose[frame][0]["annotation3D"]
            skeleton, flags = self.parse_skeleton(skeleton)
            skeletons_window.append(skeleton)
            flags_window.append(flags)
            aria_window.append(aria_trajectory[frame])
            
            if self.video_model:
                image_path =  os.path.join(self.image_folder,take_uid, f"{frame}.png")
  
                image =  Image.open(image_path)
                if self.image_transforms is not None:
                    image =  self.image_transforms(image)
                images_window.append(image)
            if self.depth_model:
                depth_window.append(self.load_depth(take_uid, frame))
    
        skeletons_window =  torch.Tensor(np.array(skeletons_window))
        flags_window =  torch.Tensor(np.array(flags_window))
        aria_window =  torch.Tensor(np.array(aria_window))
        head_offset = aria_window.unsqueeze(1).repeat(1,17,1)
        skeletons_window = skeletons_window #- head_offset

        if self.video_model:
            images_window =  torch.stack(images_window)
        
        if self.single_joint:
            condition =  aria_window
        else:
            condition = skeletons_window[:,[0,10, 2],:] #left wrist, right wrist, nose
        task = torch.tensor(self.takes_metadata[take_uid]['task_id'])
        take_name = self.takes_metadata[take_uid]['root_dir']
        
        extra = {'depth': torch.stack(depth_window)} if self.depth_model else {}
        if not self.video_model:
            return {**extra, 'cond': condition, 
                    'gt': skeletons_window,
                    'visible': flags_window,
                    't': frames_window,#t_window,
                    'aria': aria_window,
                    'offset':head_offset,
                    'task':task,
                    'task_name':self.takes_metadata[take_uid]['parent_task_name'],
                    'take_name':take_name,
                    'take_uid':take_uid}
        else:
            return {**extra, 'image':images_window,
                    'cond': condition, 
                    'gt': skeletons_window,
                    'visible': flags_window,
                    't': frames_window,#t_window,
                    'aria': aria_window,
                    'offset':head_offset,
                    'task':task,
                    'task_name':self.takes_metadata[take_uid]['parent_task_name'],
                    'take_name':take_name,
                    'take_uid':take_uid}
    
    def load_depth(self, take_uid, frame):
        """1 x 224 x 224 depth map: 16-bit png of the per-frame normalized relative inverse depth
        (Depth-Anything-V2, 1 = near), standardized to about zero mean / unit variance."""
        depth = np.array(Image.open(os.path.join(self.depth_folder, take_uid, f"{frame}.png")), dtype=np.float32) / 65535.0
        depth = torch.from_numpy(depth)[None]
        if depth.shape[-2:] != (224, 224):
            depth = torch.nn.functional.interpolate(depth[None], size=(224, 224), mode='bilinear', align_corners=False)[0]
        return (depth - 0.5) / 0.25

    def __len__(self):
        return len(self.poses)


class Dataset_EgoExo_forecast(Dataset_EgoExo_images):
    """Forecasting (stage 2): a past window of skeletons + aria poses -> the next future_frames.

    The past skeletons are the stage-1 (current-frame estimation) predictions read from
    opt['stage1_pred'] when pred_input is true, otherwise the ground truth. The predictions are
    converted from the stage-1 coordinates (opt['stage1_coord']) to the coordinates of this dataset.
    Train: one random anchor per take and epoch. Val: every test_stride-th anchor of every take.

    Padding (defaults reproduce the original full-window-only behaviour):
      min_past:    fewest real past frames (incl. the anchor) a window needs (default window_size).
                   Shorter pasts are left-padded; past_mask marks the real frames.
      min_future:  fewest real future frames a window needs (default future_frames). Shorter futures
                   are right-padded with visible = 0 and future_mask = 0.
      max_gap:     largest jump between consecutive frame ids (video frames) treated as continuous
                   (default null = never cut). Past frames before a larger jump and future frames after
                   one are masked out like padding.
      frame_rate:  video frame rate of the frame ids, for dt (default 30).
    Every window also returns dt (window), the time of each past frame relative to the anchor in seconds,
    and full (bool): all window + future frames are real.

    stage1_uncertainty: also return 'conf' (window x 17), the per-joint Laplace log-scale log b of the
                   stage-1 predictions (zero on padding). Needs pred_input and a stage-1 model trained
                   with netG.uncertainty (its exported predictions hold "log_b").
    """
    def __init__(self, opt):
        self.window = opt['window_size']
        self.future = opt['future_frames']
        self.min_past = opt.get('min_past') or self.window
        self.min_future = opt.get('min_future') or self.future
        self.max_gap = opt.get('max_gap')
        self.frame_rate = opt.get('frame_rate') or 30
        assert 1 <= self.min_past <= self.window and 1 <= self.min_future <= self.future
        # camera json id -> first annotated frame, which defines the 'aria' coordinates of a take
        self.first_frames = {}
        super(Dataset_EgoExo_forecast, self).__init__(opt, slice_window=self.window + self.future)
        self.pred_input = opt['pred_input']
        self.stage1_uncertainty = bool(opt.get('stage1_uncertainty'))
        if self.stage1_uncertainty and not self.pred_input:
            raise ValueError('stage1_uncertainty needs pred_input: true (ground-truth inputs have no stage-1 uncertainty)')
        self.stage1_coord = opt.get('stage1_coord', self.coord)
        preds = None
        if self.pred_input:
            print('loading stage-1 predictions from:', opt['stage1_pred'])
            preds = json.load(open(opt['stage1_pred']))
            if self.stage1_coord != self.coord:
                print('converting stage-1 predictions from coord [{}] to [{}]'.format(self.stage1_coord, self.coord))

        self.takes = {}
        no_pred = 0
        for take_uid in self.poses_takes_uids:
            pose = self.poses[take_uid]
            frames = list(pose.keys())
            if preds is not None:
                if take_uid not in preds:
                    no_pred += 1
                    continue
                body = preds[take_uid]['body']
                frames = [f for f in frames if f in body]
                if self.stage1_uncertainty and 'log_b' not in preds[take_uid]:
                    raise KeyError('stage1_uncertainty: no "log_b" in [{}]. Was stage 1 trained with netG.uncertainty? '
                                   'If so, the cached predictions are stale: delete the file to re-export.'.format(opt['stage1_pred']))
            if len(frames) < self.min_past + self.min_future:
                continue
            skeletons, flags = zip(*[self.parse_skeleton(pose[f][0]["annotation3D"]) for f in frames])
            skeletons = torch.Tensor(np.array(skeletons))
            self.takes[take_uid] = {
                'frames': frames,
                'gt': skeletons,
                'visible': torch.Tensor(np.array(flags)),
                'aria': torch.Tensor(np.array([self.trajectories[take_uid][f] for f in frames])),
                'skel_in': torch.Tensor(self.to_coord(take_uid, frames, np.array([body[f] for f in frames]))) if preds is not None else skeletons}
            if self.stage1_uncertainty:
                # one isotropic scale per joint: unchanged by the coordinate conversion
                log_b = preds[take_uid]['log_b']
                self.takes[take_uid]['log_b'] = torch.Tensor(np.array([log_b[f] for f in frames]))
        del preds

        # valid anchors (index of the last observed frame) of every take
        self.take_anchors = {}
        for take_uid, take in self.takes.items():
            take['frame_ids'] = np.array([int(f) for f in take['frames']])
            # segment id: increases after every jump larger than max_gap
            gaps = np.diff(take['frame_ids'])
            breaks = gaps > self.max_gap if self.max_gap else np.zeros(len(gaps), dtype=bool)
            take['segment'] = np.concatenate([[0], np.cumsum(breaks)])
            counts = [self.real_counts(take, a) for a in range(len(take['frames']))]
            valid = [a for a, (p, f) in enumerate(counts) if p >= self.min_past and f >= self.min_future]
            if valid:
                self.take_anchors[take_uid] = valid
        for take_uid in [t for t in self.takes if t not in self.take_anchors]:
            del self.takes[take_uid]
        self.takes_uids_forecast = list(self.takes.keys())

        # (take_uid, index of the last observed frame)
        stride = opt.get('test_stride') or 1
        self.anchors = [(take_uid, anchor) for take_uid in self.takes_uids_forecast
                        for anchor in self.take_anchors[take_uid][::stride]]
        full = sum(self.is_full(self.takes[t], a) for t, a in self.anchors)
        print('Forecast takes: {}, anchors: {} (full: {}, padded: {}), takes without stage-1 predictions: {}'.format(
            len(self.takes), len(self.anchors), full, len(self.anchors) - full, no_pred))

    def real_counts(self, take, anchor):
        """Real past (incl. the anchor) and future frames of the window ending at anchor: limited by the
        take boundaries, window / future_frames and the segment (max_gap) of the anchor."""
        seg = take['segment']
        lo = max(0, anchor - self.window + 1)
        hi = min(len(seg), anchor + 1 + self.future)
        past = int((seg[lo:anchor + 1] == seg[anchor]).sum())
        future = int((seg[anchor + 1:hi] == seg[anchor]).sum())
        return past, future

    def is_full(self, take, anchor):
        past, future = self.real_counts(take, anchor)
        return past == self.window and future == self.future

    def translate_poses(self, anno, cams, coord, use_rot=False):
        self.first_frames[id(cams)] = next(iter(anno))
        return super(Dataset_EgoExo_forecast, self).translate_poses(anno, cams, coord, use_rot)

    def world_to_coord(self, coord, T_first, T_frames):
        """Per-frame 4x4 transforms from world to `coord`, as applied to the joints in translate_poses."""
        if coord == 'global':
            return np.repeat(np.eye(4)[None], len(T_frames), axis=0)
        if coord == 'aria':
            return np.repeat(T_first[None], len(T_frames), axis=0)
        return T_frames

    def to_coord(self, take_uid, frames, skeletons):
        """Convert T x 17 x 3 stage-1 skeletons from the stage-1 coordinates to self.coord."""
        if self.stage1_coord == self.coord:
            return skeletons
        cams = self.cameras[take_uid]
        aria_key = next(key for key in cams if "aria" in key)
        extrinsics = cams[aria_key]['camera_extrinsics']
        def to_4x4(extrinsic):
            T = np.eye(4)
            T[:3, :] = np.array(extrinsic)
            return T
        T_first = to_4x4(extrinsics[self.first_frames[id(cams)]])
        T_frames = np.stack([to_4x4(extrinsics[f]) for f in frames])
        T = self.world_to_coord(self.coord, T_first, T_frames) @ np.linalg.inv(self.world_to_coord(self.stage1_coord, T_first, T_frames))
        return np.einsum('tij,tkj->tki', T[:, :3, :3], skeletons) + T[:, None, :3, 3]

    def __getitem__(self, index):
        if self.split == "train":
            take_uid = self.takes_uids_forecast[index]
            anchor = random.choice(self.take_anchors[take_uid])
        else:
            take_uid, anchor = self.anchors[index]
        take = self.takes[take_uid]
        n_past, n_future = self.real_counts(take, anchor)
        past = slice(anchor - n_past + 1, anchor + 1)
        future = slice(anchor + 1, anchor + 1 + n_future)

        # left-pad the past, right-pad the future with zeros
        real_cond = torch.cat([take['skel_in'][past].reshape(n_past, -1), take['aria'][past]], dim=1)
        condition = real_cond.new_zeros(self.window, real_cond.shape[1])
        condition[self.window - n_past:] = real_cond
        past_mask = torch.zeros(self.window)
        past_mask[self.window - n_past:] = 1
        dt = torch.zeros(self.window)
        dt[self.window - n_past:] = torch.from_numpy(
            (take['frame_ids'][past] - take['frame_ids'][anchor]) / self.frame_rate).float()

        extra = {}
        if self.stage1_uncertainty:
            conf = torch.zeros(self.window, 17)
            conf[self.window - n_past:] = take['log_b'][past]
            extra['conf'] = conf

        def pad_future(x):
            out = x.new_zeros((self.future,) + tuple(x.shape[1:]))
            out[:n_future] = x[future]
            return out
        future_mask = torch.zeros(self.future)
        future_mask[:n_future] = 1
        return {**extra,
                'cond': condition,
                'past_mask': past_mask,
                'dt': dt,
                'gt': pad_future(take['gt']),
                'visible': pad_future(take['visible']),
                'aria': pad_future(take['aria']),
                'future_mask': future_mask,
                'full': n_past == self.window and n_future == self.future,
                'task': torch.tensor(self.takes_metadata[take_uid]['task_id']),
                'task_name': self.takes_metadata[take_uid]['parent_task_name'],
                'take_uid': take_uid,
                'anchor': anchor,
                't': take['frames'][anchor]}

    def __len__(self):
        return len(self.takes_uids_forecast) if self.split == "train" else len(self.anchors)


class Dataset_EgoExo_images_multi(Dataset):
    def __init__(self, opt, root="dataset", slice_window=21,
                image_folder="image_takes/aria_214", use_pseudo=False):
        
        super(Dataset_EgoExo_images_multi,self).__init__()

        self.root = opt.get('dataroot',root)
        #self.root_takes = os.path.join(root, "takes")
        self.split = opt['split']

        
        self.root_poses = os.path.join(self.root, "annotations", "ego_pose", self.split, "body")
        self.use_pseudo = opt['use_pseudo']
        self.use_rot = opt["use_rot"]
        self.coord = opt["coord"]
        self.slice_window =  slice_window
        # optional cleaning of the GT annotations (utils/utils_gt_clean.py), before any coordinate change
        self.gt_clean = gt_clean_config(opt.get('gt_clean'))
        self.gt_clean_stats = []
        # load sequences paths
        
        self.image_folder = self.root+'/'+image_folder
        
        manually_annotated_takes = sorted(os.listdir(os.path.join(self.root_poses,"annotation")))
        manually_annotated_takes = [take.split(".")[0] for take in manually_annotated_takes]

        #Some video takes folders are empty when downloading them from egoexo-4D and need to be removed.

        if opt['video_model']:
            video_takes = set(os.listdir(self.image_folder))  # Use a set for O(1) lookups

            manually_annotated_takes = [take for take in manually_annotated_takes if take in video_takes]

        if self.use_pseudo:
            pseudo_annotated_takes = sorted(os.listdir(os.path.join(self.root_poses,"automatic")))
            pseudo_annotated_takes = [take.split(".")[0] for take in pseudo_annotated_takes]
        
        cameras = os.listdir(self.root_poses.replace("body", "camera_pose"))
        
        self.metadata = json.load(open(os.path.join(self.root,"takes.json")))

        #distribution_path = "/media/SSD5/mcescobar/EgoExo/annotations/egoexo_split_latest_train_val_test.csv"
        #self.distribution = pd.read_csv(distribution_path)
        #self.distribution = self.distribution[self.distribution["split"]==self.split.upper()]
        #self.takes_uids = self.distribution["take_uid"].values
        self.takes_uids = pseudo_annotated_takes if self.use_pseudo else manually_annotated_takes
        self.takes_metadata = {}
        img_list = os.listdir(self.image_folder)
        for take_uid in self.takes_uids:
            take_temp = self.get_metadata_take(take_uid)
            if take_temp and 'bouldering' not in take_temp['take_name']:
                self.takes_metadata[take_uid] = take_temp

        self.poses = {}
        self.trajectories = {}
        self.cameras = {}
        manually = 0
        no_man = 0
        no_cam = 0
        no_cam_list = []


        for take_uid in tqdm(self.takes_metadata):
            trajectory = {}

            if take_uid+".json" in cameras:
                camera_json = json.load(open(os.path.join(self.root_poses.replace("body", "camera_pose"),take_uid+".json")))
                take_name = camera_json['metadata']['take_name']
                self.cameras[take_uid] = camera_json
                if not take_uid in manually_annotated_takes:
                    #print("Not in manually annotated")
                    no_man +=1
                if self.use_pseudo and take_uid in pseudo_annotated_takes:
                    pose_json = json.load(open(os.path.join(self.root_poses,"automatic",take_uid+".json")))
                    if (len(pose_json) > (self.slice_window +2)) and self.split == "train":
                        ann, traj = self.translate_poses(pose_json, camera_json, self.coord, self.use_rot)
                        if len(traj) > (self.slice_window +2):
                            self.poses[take_uid] = ann
                            self.trajectories[take_uid] = traj
                    elif self.split != "train":
                        ann, traj = self.translate_poses(pose_json, camera_json, self.coord, self.use_rot)
                        self.poses[take_uid] = ann
                        self.trajectories[take_uid] = traj
                elif take_uid in manually_annotated_takes:
                    pose_json = json.load(open(os.path.join(self.root_poses,"annotation",take_uid+".json")))
                    if (len(pose_json) > (self.slice_window +2)) and self.split == "train":
                        ann, traj = self.translate_poses(pose_json, camera_json, self.coord, self.use_rot)
                        if len(traj) > (self.slice_window +2):
                            self.poses[take_uid] = ann
                            self.trajectories[take_uid] = traj
                    elif self.split != "train":
                        ann, traj = self.translate_poses(pose_json, camera_json, self.coord, self.use_rot)
                        self.poses[take_uid] = ann
                        self.trajectories[take_uid] = traj

            else:
                #print("No take uid {} in camera poses".format(take_uid))
                no_cam += 1
                no_cam_list.append(take_uid)
        new_pose = {}
        for pose in self.poses:
            #if(len(self.poses[pose]))>self.slice_window+2:
            if self.poses[pose]:  # empty: dropped by gt_clean
                new_pose[pose] = self.poses[pose]
        self.poses = new_pose
        if self.gt_clean:
            print('[{}] {}'.format(self.split, summarize_stats(self.gt_clean_stats)))
        self.joint_idxs = [i for i in range(17)] # 17 keypoints in total
        #self.joint_names = ['left-wrist', 'left-eye', 'nose', 'right-elbow', 'left-ear', 'left-shoulder', 'right-hip', 'right-ear', 'left-knee', 'left-hip', 'right-wrist', 'right-ankle', 'right-eye', 'left-elbow', 'left-ankle', 'right-shoulder', 'right-knee']
        self.joint_names = ['nose','left-eye','right-eye','left-ear','right-ear','left-shoulder','right-shoulder','left-elbow','right-elbow','left-wrist','right-wrist','left-hip','right-hip','left-knee','right-knee','left-ankle','right-ankle']
        self.single_joint = opt['single_joint']
        self.video_model = opt['video_model']
        self.image_transforms = T.Compose([
            T.Resize(224),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        #self.image_folder =  image_folder
        self.poses_takes_uids = list(self.poses.keys())
        
        print('Dataset lenght: {}'.format(len(self.poses)))
        print('Split: {}'.format(self.split))
        print('No Manually: {}'.format(no_man))
        print('No camera: {}'.format(no_cam))
        print('No camera list: {}'.format(no_cam_list))

    def translate_poses(self, anno, cams, coord,use_rot=False):
        if self.gt_clean:  # raw annotations are in world coordinates here; a dropped take comes back empty
            anno, stats = clean_annotation(anno, self.gt_clean)
            self.gt_clean_stats.append(stats)
            if anno is None:
                return {}, {}
        trajectory = {}
        to_remove = []
        for key in cams.keys():
            if "aria" in key:
                aria_key =  key
                break
        first = next(iter(anno))
        first_cam =  cams[aria_key]['camera_extrinsics'][first]
        T_first_camera = np.eye(4)
        T_first_camera[:3, :] = np.array(first_cam)
        for frame in anno:
            try:
                current_anno = anno[frame]
                current_cam =  cams[aria_key]['camera_extrinsics'][frame]
                T_world_camera_ = np.eye(4)
                T_world_camera_[:3, :] = np.array(current_cam)
                
                if coord == 'global':
                    T_world_camera = np.linalg.inv(T_world_camera_)
                elif coord == 'aria':
                    T_world_camera = np.dot(T_first_camera,np.linalg.inv(T_world_camera_))
                else:
                    T_world_camera = T_world_camera_
                assert len(current_anno) != 0 
                for idx in range(len(current_anno)):
                    joints = current_anno[idx]["annotation3D"]
                    for joint_name in joints:
                        joint4d = np.ones(4)
                        joint4d[:3] = np.array([joints[joint_name]["x"], joints[joint_name]["y"], joints[joint_name]["z"]])
                        if coord == 'global':
                            new_joint4d = joint4d
                        elif coord == 'aria':
                            new_joint4d = T_first_camera.dot(joint4d)
                        else:
                            new_joint4d = T_world_camera_.dot(joint4d) #The skels always stay in 0,0,0 wrt their camera frame
                        joints[joint_name]["x"] = new_joint4d[0]
                        joints[joint_name]["y"] = new_joint4d[1]
                        joints[joint_name]["z"] = new_joint4d[2]
                    current_anno[idx]["annotation3D"] = joints
                traj = T_world_camera[:3,3]
                rot = R.from_matrix(T_world_camera[:3,:3])
                q_rot = rot.as_quat()
                if use_rot:
                    traj = np.concatenate([traj,q_rot])
                trajectory[frame] = traj
            except:
                to_remove.append(frame)
            anno[frame] = current_anno
        keys_old = list(anno.keys())
        for frame in keys_old:
            if frame in to_remove:
                del anno[frame]
        return anno, trajectory

    def get_metadata_take(self, uid):
        for take in self.metadata:
            if take["take_uid"]==uid:
                return take
    def get_metadata_take_from_name(self, name):
        for take in self.metadata:
            if take["_s3_root_dir"].split("/")[-1]==name:
                return take
    def parse_skeleton(self, skeleton):
        poses = []
        flags = []
        keypoints = skeleton.keys()
        for keyp in self.joint_names:
            if keyp in keypoints:
                flags.append(1) #visible
                poses.append([skeleton[keyp]['x'], skeleton[keyp]['y'], skeleton[keyp]['z']]) #visible
            else:
                flags.append(0) #not visible
                poses.append([-1,-1,-1]) #not visible
        return poses, flags

    def __getitem__(self, index):

        take_uid = self.poses_takes_uids[index]
        pose = self.poses[take_uid]
        aria_trajectory =  self.trajectories[take_uid]
        capture_frames =  list(pose.keys())
        if self.split == "train":
            frames_idx = random.randint(self.slice_window, len(capture_frames)-1)
            frames_window = capture_frames[frames_idx-self.slice_window: frames_idx]
        else:
            frames_window = capture_frames
        images_window = []
        skeletons_window = []
        flags_window = []
        t_window = []
        aria_window = []
        #choose images

        for frame in frames_window:
            t_window.append(int(frame))
            skeleton = pose[frame][0]["annotation3D"]
            skeleton, flags = self.parse_skeleton(skeleton)
            skeletons_window.append(skeleton)
            flags_window.append(flags)
            aria_window.append(aria_trajectory[frame])
            if self.video_model:
                image_path =  os.path.join(self.image_folder,take_uid, f"{frame}.png")
                # image =  Image.open(image_path)
                # if self.image_transforms is not None:
                #     image =  self.image_transforms(image)
                images_window.append(image_path)
                
        skeletons_window =  torch.Tensor(np.array(skeletons_window))
        flags_window =  torch.Tensor(np.array(flags_window))
        aria_window =  torch.Tensor(np.array(aria_window))
        head_offset = aria_window.unsqueeze(1).repeat(1,17,1)
        skeletons_window = skeletons_window #- head_offset

        if self.single_joint:
            condition =  aria_window
        else:
            condition = skeletons_window[:,[0,10, 2],:] #left wrist, right wrist, nose
        task = torch.tensor(self.takes_metadata[take_uid]['task_id'])
        take_name = self.takes_metadata[take_uid]['root_dir']
        
        if not self.video_model:
            return {'cond': condition, 
                    'gt': skeletons_window,
                    'visible': flags_window,
                    't': frames_window,#t_window,
                    'aria': aria_window,
                    'offset':head_offset,
                    'task':task,
                    'take_name':take_name,
                    'take_uid':take_uid}
        else:
            return {'image':images_window,
                    'cond': condition, 
                    'gt': skeletons_window,
                    'visible': flags_window,
                    't': frames_window,#t_window,
                    'aria': aria_window,
                    'offset':head_offset,
                    'task':task,
                    'take_name':take_name,
                    'take_uid':take_uid}
    
    def __len__(self):
        return len(self.poses)

