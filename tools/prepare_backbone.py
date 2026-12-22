"""Turn a pretrained image-backbone checkpoint into the ``load_from`` format.

Keeps the image backbone (and neck) weights, renames ``backbone.``/``neck.``
to ``img_backbone.``/``img_neck.`` and wraps them in ``{'state_dict': ...}``.

``load_from`` is not strict: check the training log for missing
``img_backbone`` keys.

Usage: python tools/prepare_backbone.py <in.pth> <out.pth>
"""
import os
import sys

import torch

RENAME = {'backbone.': 'img_backbone.', 'neck.': 'img_neck.'}


def convert(checkpoint):
    out = {}
    for key, value in checkpoint.get('state_dict', checkpoint).items():
        for old, new in RENAME.items():
            if key.startswith(old):
                key = new + key[len(old):]
        if key.startswith(('img_backbone.', 'img_neck.')):
            out[key] = value
    if not any(k.startswith('img_backbone.') for k in out):
        raise ValueError('no image backbone weights found')
    return out


if __name__ == '__main__':
    src, dst = sys.argv[1:3]
    state_dict = convert(torch.load(src, map_location='cpu', weights_only=False))
    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    torch.save({'state_dict': state_dict}, dst)
    print(f'wrote {len(state_dict)} tensors to {dst}')
