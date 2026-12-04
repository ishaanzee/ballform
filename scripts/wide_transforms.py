"""A rectangular training shape for rfdetr 1.12.1, whose data pipeline only makes squares.

rfdetr's model takes any height and width that are multiples of 32 (it resizes the learned 40x40
position embeddings to the patch grid on every forward pass and splits that grid into 2x2 windows),
but its dataset transforms resize every image to resolution x resolution. `install(height, width)`
replaces the transform builder of the square path so that training and validation images come out
height x width:

- validation: the whole frame resized to height x width (what Ballform feeds the detector);
- training: with equal odds the whole frame resized to height x width, or the frame resized to a
  short side of 400, 500 or 600, a random crop of the target's aspect ratio (384 to 600 high) and
  that crop resized to height x width; then the horizontal flip, as before.

The second branch is rfdetr's own crop branch with one change: its crop is square, which stretched
to a 5:3 target would make every ball 1.67 times wider than tall, a shape no frame has.

Multi-scale must be off (rfdetr's per-batch multi-scale resizes each batch to a square).
"""
from __future__ import annotations

import torch


class AspectCrop:
    """A random crop `aspect` (width / height) wide, `min_max_height` high, resized to `size`."""

    def __init__(self, min_max_height, size):
        self.min_max_height = (int(min_max_height[0]), int(min_max_height[1]))
        self.size = (int(size[0]), int(size[1]))

    def __call__(self, image, target=None):
        from rfdetr.datasets._torchvision import Resize, _image_size, crop

        height, width = _image_size(image)
        aspect = self.size[1] / self.size[0]
        low, high = self.min_max_height
        high = min(high, height, int(width / aspect))
        low = min(low, high)
        crop_height = int(torch.randint(low, high + 1, ()).item()) if high > low else high
        crop_width = min(width, round(crop_height * aspect))
        top = int(torch.randint(0, height - crop_height + 1, ()).item()) if height > crop_height else 0
        left = int(torch.randint(0, width - crop_width + 1, ()).item()) if width > crop_width else 0
        image, target = crop(image, target, top, left, crop_height, crop_width)
        return Resize(self.size)(image, target)


def pipeline(image_set, height, width, scale_jitter=True):
    from torchvision.transforms.v2 import ToDtype, ToImage

    from rfdetr.datasets._torchvision import Compose, RandomHorizontalFlip, RandomResize, RandomSelect, Resize
    from rfdetr.datasets.transforms import Normalize

    tail = [ToImage(), ToDtype(torch.float32, scale=True), Normalize()]
    whole = Resize((height, width))
    if image_set != "train":
        return Compose([whole, *tail])
    resize = whole
    if scale_jitter:
        resize = RandomSelect(whole, Compose([RandomResize([400, 500, 600]), AspectCrop((384, 600), (height, width))]))
    return Compose([resize, RandomHorizontalFlip(p=0.5, keypoint_flip_pairs=None), *tail])


def install(height, width):
    """Make rfdetr's square-path datasets produce height x width images. Returns the replaced builder."""
    import rfdetr.datasets.coco as coco

    if height % 32 or width % 32:
        raise ValueError("height and width must be multiples of 32")
    original = coco.make_coco_transforms_square_div_64

    def wide(image_set, resolution, multi_scale=False, expanded_scales=False, skip_random_resize=False,
             patch_size=16, num_windows=4, aug_config=None, scale_jitter=True, gpu_postprocess=False,
             keypoint_flip_pairs=None):
        if multi_scale or aug_config not in (None, {}) or gpu_postprocess or keypoint_flip_pairs:
            raise ValueError("the wide pipeline needs multi_scale off and the default CPU augmentation")
        print(f"wide pipeline: {image_set} images are {width}x{height} (width x height)", flush=True)
        return pipeline(image_set, height, width, scale_jitter)

    coco.make_coco_transforms_square_div_64 = wide
    return original
