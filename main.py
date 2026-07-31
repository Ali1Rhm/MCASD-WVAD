import os
import time

import numpy as np
import torch
import torch.utils.data as data
import wandb
from tqdm import tqdm

import stage0_init_prototypes
import train
import utils
from dataset_loader import VideoDataset
from losses import LossComputer
from models import MCASDNet
from options import parse_args
from test import test

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

localtime = time.localtime()
time_ymd = time.strftime("%Y-%m-%d", localtime)

if __name__ == "__main__":
    args = parse_args()
    cfg = args.dataset_cfg

    args.log_path = os.path.join(args.log_path, time_ymd, cfg["log_seg"], args.version)
    args.model_path = os.path.join(
        args.model_path, time_ymd, cfg["log_seg"], args.version
    )
    os.makedirs(args.log_path, exist_ok=True)
    os.makedirs(args.model_path, exist_ok=True)

    wandb.init(
        project="MCASD-WVAD",
        name=args.version,
        config=vars(args),
        # offline is set explicitly here rather than relying on the wandb/settings
        # file that `wandb offline` writes: that file lives inside wandb/, so
        # clearing that directory silently reverts logging to online mode and the
        # run then dies asking for an API key.
        mode=args.wandb_mode,
        settings=wandb.Settings(code_dir=os.path.dirname(os.path.abspath(__file__))),
        save_code=True,
    )

    worker_init_fn = None
    if args.seed >= 0:
        utils.set_seed(args.seed)
        worker_init_fn = np.random.seed(args.seed)

    net = MCASDNet(args.len_feature, args).cuda()

    normal_train_loader = data.DataLoader(
        VideoDataset(
            dataset=args.dataset,
            root_dir=args.root_dir,
            mode="Train",
            num_segments=args.num_segments,
            len_feature=args.len_feature,
            list_dir=args.list_dir,
            is_normal=True,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        worker_init_fn=worker_init_fn,
        drop_last=True,
    )
    abnormal_train_loader = data.DataLoader(
        VideoDataset(
            dataset=args.dataset,
            root_dir=args.root_dir,
            mode="Train",
            num_segments=args.num_segments,
            len_feature=args.len_feature,
            list_dir=args.list_dir,
            is_normal=False,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        worker_init_fn=worker_init_fn,
        drop_last=True,
    )
    test_loader = data.DataLoader(
        VideoDataset(
            dataset=args.dataset,
            root_dir=args.root_dir,
            mode="Test",
            num_segments=args.num_segments,
            len_feature=args.len_feature,
            list_dir=args.list_dir,
        ),
        batch_size=cfg["ncrops"],
        shuffle=False,
        num_workers=args.num_workers,
        worker_init_fn=worker_init_fn,
    )
    # Stage 0 reuses the normal-only training set, iterated without replacement.
    kmeans_loader = data.DataLoader(
        normal_train_loader.dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # ---- Stage 0: Prototype Initialization ----
    if not args.skip_stage0:
        net.embedding.requires_grad_(False)
        net.selfatt.requires_grad_(False)
        stage0_init_prototypes.run(net, kmeans_loader, args, device="cuda")
        net.embedding.requires_grad_(True)
        net.selfatt.requires_grad_(True)

    test_info = {"step": [], "AUC": [], "AP": []}
    primary_metric = cfg["primary_metric"]
    best_scores = {"best_AUC": -1, "best_AP": -1}

    criterion = LossComputer(args)
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=args.lr[0],
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )

    metric = test(net, test_loader, test_info, 0, args)

    for step in tqdm(
        range(1, args.num_iters + 1), total=args.num_iters, dynamic_ncols=True
    ):
        if step > 1 and args.lr[step - 1] != args.lr[step - 2]:
            for param_group in optimizer.param_groups:
                param_group["lr"] = args.lr[step - 1]

        if (step - 1) % len(normal_train_loader) == 0:
            normal_loader_iter = iter(normal_train_loader)
        if (step - 1) % len(abnormal_train_loader) == 0:
            abnormal_loader_iter = iter(abnormal_train_loader)

        if (
            not args.skip_stage0
            and args.reinit_proto_at_joint
            and step == args.warmup_iters + 1
        ):
            net.embedding.requires_grad_(False)
            net.selfatt.requires_grad_(False)
            stage0_init_prototypes.run(net, kmeans_loader, args, device="cuda")
            net.embedding.requires_grad_(True)
            net.selfatt.requires_grad_(True)

        if step <= args.warmup_iters:
            res, losses = train.train_warmup(
                net,
                normal_loader_iter,
                abnormal_loader_iter,
                optimizer,
                criterion,
                args,
            )
        else:
            res, losses = train.train_joint(
                net,
                normal_loader_iter,
                abnormal_loader_iter,
                optimizer,
                criterion,
                args,
            )
        wandb.log(losses, step=step)
        wandb.log(utils.score_component_stats(res), step=step)

        if step % args.plot_freq == 0:
            metric = test(net, test_loader, test_info, step, args)
            if test_info[primary_metric][-1] > best_scores[f"best_{primary_metric}"]:
                utils.save_best_record(
                    test_info,
                    os.path.join(
                        args.log_path, f"{args.dataset}_best_record_{args.seed}.txt"
                    ),
                )
                torch.save(
                    net.state_dict(),
                    os.path.join(
                        args.model_path, f"{args.dataset}_best_{args.seed}.pkl"
                    ),
                )

            for n, v in metric.items():
                best_name = "best_" + n
                best_scores[best_name] = (
                    v if v > best_scores[best_name] else best_scores[best_name]
                )

            pi = net.prototypes.pi.detach().cpu()
            wandb.log(
                {
                    "proto/pi_max": pi.max().item(),
                    "proto/pi_min": pi.min().item(),
                    "proto/n_active": (pi > 0.01).sum().item(),
                    "proto/total_revivals": net.prototypes.total_revivals.item(),
                },
                step=step,
            )

        wandb.log(metric, step=step)
        wandb.log(best_scores, step=step)

    torch.save(
        net.state_dict(),
        os.path.join(args.model_path, f"{args.dataset}_last_{args.seed}.pkl"),
    )
