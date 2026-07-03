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
        _update_prototypes(net, res, momentum=args.proto_momentum_warmup)

    return res, loss


def train_joint(net, normal_loader, abnormal_loader, optimizer, criterion, args):
    """Stage 2: train with L_MIL + lambda*L_DAC, updating the feature extractor,
    Transformer, gating, classifier, and (via EMA) the prototype statistics."""
    res, loss = _step(net, normal_loader, abnormal_loader, optimizer, criterion, stage="joint")

    _update_prototypes(net, res, momentum=args.proto_momentum)

    return res, loss


@torch.no_grad()
def _update_prototypes(net, res, momentum):
    half = res["z"].shape[0] // 2
    z_norm_flat = res["z"][:half].reshape(-1, res["z"].shape[-1]).detach()
    r_norm_flat = res["r"][:half].reshape(-1, res["r"].shape[-1]).detach()
    net.prototypes.ema_update(z_norm_flat, r_norm_flat, momentum=momentum)
