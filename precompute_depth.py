"""Precompute monocular depth maps for the stage-1 depth branch (netG.depth_model).

For every <dataroot>/<image_folder>/<take_uid>/<frame>.png writes
<dataroot>/<image_folder>_depth/<take_uid>/<frame>.png: the Depth-Anything-V2 relative inverse depth
(1 = near) at 224 x 224, min-max normalized per frame, as a 16-bit png (read by
Dataset_EgoExo_images.load_depth). Existing outputs are skipped, so the script can be resumed, and
--shard / --num_shards split the takes over several GPUs:

    python precompute_depth.py --dataroot /path/to/dataset --gpu 0 --shard 0 --num_shards 4 &
    python precompute_depth.py --dataroot /path/to/dataset --gpu 1 --shard 1 --num_shards 4 &
    ...
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

OUT_SIZE = 224


class Frames(Dataset):
    def __init__(self, items, size):
        self.items = items
        self.transform = T.Compose([
            T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        src, dst = self.items[i]
        return self.transform(Image.open(src).convert('RGB')), dst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataroot', required=True)
    parser.add_argument('--image_folder', default='image_takes/aria_214')
    parser.add_argument('--out_folder', default=None, help='default: <image_folder>_depth')
    parser.add_argument('--model', default='depth-anything/Depth-Anything-V2-Small-hf')
    parser.add_argument('--input_size', type=int, default=518, help='multiple of 14')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--num_shards', type=int, default=1)
    parser.add_argument('--takes', nargs='*', default=None, help='only these take uids')
    args = parser.parse_args()

    from transformers import AutoModelForDepthEstimation

    image_dir = os.path.join(args.dataroot, args.image_folder)
    out_dir = os.path.join(args.dataroot, args.out_folder or args.image_folder + '_depth')
    takes = sorted(args.takes or os.listdir(image_dir))[args.shard::args.num_shards]

    items = []
    for take in takes:
        take_dir = os.path.join(image_dir, take)
        if not os.path.isdir(take_dir):
            continue
        os.makedirs(os.path.join(out_dir, take), exist_ok=True)
        for f in sorted(os.listdir(take_dir)):
            dst = os.path.join(out_dir, take, f)
            if f.endswith('.png') and not os.path.exists(dst):
                items.append((os.path.join(take_dir, f), dst))
    print('{} takes, {} frames to process -> [{}]'.format(len(takes), len(items), out_dir))
    if not items:
        return

    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    model = AutoModelForDepthEstimation.from_pretrained(args.model).to(device).eval()
    if device.type == 'cuda':
        model = model.half()
    loader = DataLoader(Frames(items, args.input_size), batch_size=args.batch_size,
                        num_workers=args.num_workers, pin_memory=True)
    with torch.no_grad():
        for images, dsts in tqdm(loader):
            images = images.to(device, dtype=next(model.parameters()).dtype)
            depth = model(pixel_values=images).predicted_depth.float()            # B x h x w
            depth = F.interpolate(depth[:, None], size=(OUT_SIZE, OUT_SIZE), mode='bilinear', align_corners=False)[:, 0]
            lo = depth.amin(dim=(1, 2), keepdim=True)
            hi = depth.amax(dim=(1, 2), keepdim=True)
            depth = ((depth - lo) / (hi - lo).clamp(min=1e-6) * 65535).round().clamp(0, 65535)
            for d, dst in zip(depth.cpu().numpy().astype(np.uint16), dsts):
                tmp = dst[:-4] + '.tmp.png'
                Image.fromarray(d).save(tmp)
                os.replace(tmp, dst)


if __name__ == '__main__':
    main()
