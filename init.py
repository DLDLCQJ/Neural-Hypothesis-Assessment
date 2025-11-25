import argparse
from metrics import METRICS

def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Transfer Learning implementation in sMRI using PyTorch.')
    parser.add_argument('--path', type=str, default='/users/b158155/meta-data/', help='Path of data files')
    parser.add_argument('--img_path', type=str, default='/users/b158155/Occlusion_BYOL2/data/', help='Path of data files')
    parser.add_argument('--pretrain_img_file', type=str, default='co_CI_brain_jacobian_withoutcbl_lure_eng_spanish_melb_hk', help='Path of data files')
    parser.add_argument('--pretrain_label_file', type=str, default="CI_Meta_lure_eng_spanish_melb_hk_filled", help='Path of label files')
    parser.add_argument('--img_file', type=str, default='co_CI_brain_jacobian_withoutcbl_lure_eng_24mon', help='Path of data files')
    parser.add_argument('--label_file', type=str, default="CI_Meta_lure_eng_24mon_filled", help='Path of label files')
    parser.add_argument("--metrics", nargs='+', type=str,default=list(METRICS.keys()),help="Metrics to be computed on validation/test set")                                                                   
    parser.add_argument('--k', type=float, default=3,help='the number of nfold in Cross_validation')   
    parser.add_argument('--save_dir', type=str, default='/users/b158155/Occlusion_BYOL2/24-results/', help='Location of model temporarily')
    ## DDP
    parser.add_argument('--gpu', default=None, type=int, help='GPU id to use')
    parser.add_argument('--world-size', default=-1, type=int, help='number of nodes for distributed training')
    parser.add_argument('--rank', default=-1, type=int, help='node rank for distributed training')
    # parser.add_argument('--dis-url', type=str, default='env://', help='url used to set up distributed training')
    parser.add_argument('--dist_backend', default='nccl', type=str, help='distributed backend')
    parser.add_argument('--local-rank', default=-1, type=int, help='local rank for distributed training')
    return parser.parse_args()  