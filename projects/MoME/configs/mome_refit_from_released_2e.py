# MoME: re-fit the router starting from the authors' released checkpoint.
_base_ = ['./mome_voxel0075_vov_1600x640_cbgs.py']

load_from = 'work_dirs/pretrained/mome.pth'
resume = False
