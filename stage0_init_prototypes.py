import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans


@torch.no_grad()
def run(net, loader, args, device="cuda"):
    """Stage 0 - Prototype Initialization.

    Freezes the feature extractor + Transformer (caller's responsibility -
    see main.py), forwards all normal training snippets once, runs
    Mini-Batch K-Means over the resulting features, and initializes
    net.prototypes.{mu,sigma2,pi} from the cluster statistics.

    Two streaming passes over `loader` (a DataLoader of normal-only videos):
      pass 1 fits the K-Means centers via partial_fit;
      pass 2 assigns cluster ids and accumulates count/sum/sumsq to derive
      per-cluster variance and prior, since MiniBatchKMeans itself doesn't
      track per-cluster variance.
    """
    net.eval()
    C = net.prototypes.C
    K = args.K

    kmeans = MiniBatchKMeans(
        n_clusters=K, batch_size=args.kmeans_batch_size, n_init="auto"
    )

    for _ in range(args.kmeans_passes):
        for x, _ in loader:
            x = x.to(device)
            z = net.selfatt(net.embedding(x))  # (b,T,C)
            feats = z.reshape(-1, C).cpu().numpy()
            kmeans.partial_fit(feats)

    count = np.zeros(K, dtype=np.float64)
    sum_ = np.zeros((K, C), dtype=np.float64)
    sumsq = np.zeros((K, C), dtype=np.float64)

    for x, _ in loader:
        x = x.to(device)
        z = net.selfatt(net.embedding(x))  # (b,T,C)
        feats = z.reshape(-1, C).cpu().numpy()
        labels = kmeans.predict(feats)

        count += np.bincount(labels, minlength=K)
        np.add.at(sum_, labels, feats)
        np.add.at(sumsq, labels, feats**2)

    safe_count = np.maximum(count, 1.0)
    mu = sum_ / safe_count[:, None]
    sigma2 = sumsq / safe_count[:, None] - mu**2
    pi = count / max(count.sum(), 1.0)

    mu_t = torch.tensor(mu, dtype=torch.float32, device=device)
    sigma2_t = torch.tensor(sigma2, dtype=torch.float32, device=device)
    pi_t = torch.tensor(pi, dtype=torch.float32, device=device)

    net.prototypes.set_from_kmeans(mu_t, sigma2_t, pi_t)

    empty_clusters = int((count < 1.0).sum())
    if empty_clusters > 0:
        print(
            f"[stage0] warning: {empty_clusters}/{K} prototypes received no snippets "
            f"during init (K may be too large for this data)."
        )

    return {"count": count, "pi": pi}
