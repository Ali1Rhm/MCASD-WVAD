import torch


def _step(net, normal_loader, abnormal_loader, optimizer, criterion, stage):
    net.train()
    net.stage = stage

    ninput, _ = next(normal_loader)  # (b,T,1024)
    ainput, _ = next(abnormal_loader)  # (b,T,1024)
    _data = torch.cat((ninput, ainput), 0).cuda()  # normal-first, abnormal-second

    res = net(_data)
    cost, loss = criterion(res, stage=stage)

    optimizer.zero_grad()
    cost.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    optimizer.step()

    return res, loss


def train_warmup(net, normal_loader, abnormal_loader, optimizer, criterion, args):
    """Stage 1: train with L_MIL only. Prototype stats stay fixed (default) or
    are updated with a very slow EMA if --proto_update_in_warmup is set."""
    res, loss = _step(net, normal_loader, abnormal_loader, optimizer, criterion, stage="warmup")

    if args.proto_update_in_warmup:
        _update_prototypes(net, res, momentum=args.proto_momentum_warmup, args=args)

    return res, loss


def train_joint(net, normal_loader, abnormal_loader, optimizer, criterion, args):
    """Stage 2: train with L_MIL + lambda*L_DAC, updating the feature extractor,
    Transformer, gating, classifier, and (via EMA) the prototype statistics.

    If --freeze_proto_in_joint is set, the prototypes are held fixed at their
    (reinit) values and only the encoder/gating/classifier train; L_DAC then
    pulls features toward these fixed anchors instead of the prototypes chasing
    a distribution that collapses under the rich-get-richer pi EMA loop."""
    res, loss = _step(net, normal_loader, abnormal_loader, optimizer, criterion, stage="joint")

    if not args.freeze_proto_in_joint:
        _update_prototypes(net, res, momentum=args.proto_momentum, args=args)

    return res, loss


@torch.no_grad()
def _update_prototypes(net, res, momentum, args):
    half = res["z"].shape[0] // 2
    z_norm_flat = res["z"][:half].reshape(-1, res["z"].shape[-1]).detach()
    r_norm_flat = res["r"][:half].reshape(-1, res["r"].shape[-1]).detach()
    net.prototypes.ema_update(
        z_norm_flat,
        r_norm_flat,
        momentum=momentum,
        momentum_pi=args.proto_momentum_pi,
        pi_floor=args.pi_floor,
        revive_after=args.revive_after,
        revive_frac=args.revive_frac,
        revive_pi_scale=args.revive_pi_scale,
        revive_mu_blend=args.revive_mu_blend,
    )
