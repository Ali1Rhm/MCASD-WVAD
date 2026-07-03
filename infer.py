import torch
import torch.utils.data as data

import utils
from dataset_loader import VideoDataset
from models import MCASDNet
from options import parse_args
from test import test

if __name__ == "__main__":
    args = parse_args()
    assert (
        args.ckpt is not None
    ), "infer.py requires --ckpt <path to a saved checkpoint>"

    if args.seed >= 0:
        utils.set_seed(args.seed)

    net = MCASDNet(args.len_feature, args).cuda()
    net.load_state_dict(torch.load(args.ckpt))

    test_loader = data.DataLoader(
        VideoDataset(
            dataset=args.dataset,
            root_dir=args.root_dir,
            mode="Test",
            num_segments=args.num_segments,
            len_feature=args.len_feature,
            list_dir=args.list_dir,
        ),
        batch_size=args.dataset_cfg["ncrops"],
        shuffle=False,
        num_workers=args.num_workers,
    )

    test_info = {"step": [], "AUC": [], "AP": []}
    metrics = test(net, test_loader, test_info, 1, args)

    print(f"{'AUC':>8} {'AP':>8}")
    print(f"{metrics['AUC']:8.2f} {metrics['AP']:8.2f}")
