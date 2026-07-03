import warnings

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_curve

warnings.filterwarnings("ignore")


def get_predicts(test_loader, net, dataset_cfg, chunk_size=200):
    """Stage-3 inference over the test set.

    Mirrors BN-WVAD's test.py::get_predicts: the DataLoader's batch_size is
    set to ncrops with shuffle=False, so one "batch" is exactly one video's
    crops (consecutive list entries); the model runs with n=1 (no internal
    crop-dim), and crop-averaging happens here via `.mean(0)`. Test-mode
    sequences are not resampled to num_segments, so they're processed in
    chunks to bound attention/window memory use; chunk outputs are
    concatenated back to the full sequence length before crop-averaging.
    """
    ncrops = dataset_cfg["ncrops"]
    load_iter = iter(test_loader)
    frame_predict = []

    for _ in range(len(test_loader.dataset) // ncrops):
        _data, _label = next(load_iter)
        _data = _data.cuda()
        t = _data.shape[1]

        chunk_outputs = []
        for start in range(0, t, chunk_size):
            end = min(start + chunk_size, t)
            chunk = _data[:, start:end, :]
            res_chunk = net(chunk)  # (ncrops, end-start)
            chunk_outputs.append(res_chunk)

        res = torch.cat(chunk_outputs, dim=1)  # (ncrops, t)
        a_predict = res.cpu().numpy().mean(0)
        fpre_ = np.repeat(a_predict, 16)
        frame_predict.append(fpre_)

    frame_predict = np.concatenate(frame_predict, axis=0)
    return frame_predict


def get_metrics(frame_predict, frame_gt):
    metrics = {}

    fpr, tpr, _ = roc_curve(frame_gt, frame_predict)
    metrics["AUC"] = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(frame_gt, frame_predict)
    metrics["AP"] = auc(recall, precision)

    return metrics


def test(net, test_loader, test_info, step, args, model_file=None):
    with torch.no_grad():
        net.eval()
        net.stage = "test"
        if model_file is not None:
            net.load_state_dict(torch.load(model_file))

        frame_gt = np.load(args.dataset_cfg["gt_file"])
        frame_predicts = get_predicts(test_loader, net, args.dataset_cfg)

        metrics = get_metrics(frame_predicts, frame_gt)

        test_info["step"].append(step)
        for score_name, score in metrics.items():
            metrics[score_name] = score * 100
            test_info[score_name].append(metrics[score_name])

        return metrics
