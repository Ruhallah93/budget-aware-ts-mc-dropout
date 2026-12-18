"""Train an MC-dropout classifier and store raw MC-dropout LOGITS for later analysis.

Storing logits (not probabilities) lets every temperature be applied post hoc to the
*same* dropout masks, so calibrated and uncalibrated predictions are compared pairwise.

Usage examples
    python mcd_collect.py --dataset digits  --seed 0
    python mcd_collect.py --dataset mnist1d --seed 0                 # 1-D CNN
    python mcd_collect.py --dataset mnist1d --arch mlp --p 0.2      # MLP (over-confident regime)
    python mcd_collect.py --dataset cifar10 --seed 0 --epochs 60 --passes 1000   # GPU, needs torchvision
Output: runs/<dataset>_p<p>_s<seed>.npz with
    test_logits (X, N, K) float32, val_logits (Xv, Nv, K), test_det/val_det (deterministic logits),
    y_test, y_val
"""
import argparse, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


CIFAR_URL = "https://www.cs.toronto.edu/~kriz/"
SVHN_URL = "http://ufldl.stanford.edu/housenumbers/test_32x32.mat"


def download(url, path):
    """Resumable download: continues from the bytes already on disk after a dropped connection."""
    import urllib.request, urllib.error
    if os.path.exists(path): return path
    os.makedirs(os.path.dirname(path), exist_ok=True); part = path + ".part"; total = None
    print("downloading", os.path.basename(path), "...", flush=True)
    for attempt in range(200):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if total is not None and have >= total: break
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                total = int(r.headers["Content-Range"].split("/")[1]) if r.status == 206 else int(r.headers["Content-Length"])
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk: break
                    f.write(chunk)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have: total = have            # the partial file is already complete
            else: print("  HTTP error %d; retrying" % e.code, flush=True); time.sleep(3)
        except Exception as e:
            print("  download interrupted (%s); resuming, attempt %d" % (type(e).__name__, attempt + 2), flush=True); time.sleep(3)
    if total is None or os.path.getsize(part) != total: raise RuntimeError("download of %s did not complete" % url)
    os.replace(part, path); return path


def load_cifar(name, root=os.path.expanduser("~/mcdo_data")):
    """Download (once) and read the official CIFAR python archives with the standard library only."""
    import pickle, tarfile
    fn = "cifar-10-python.tar.gz" if name == "cifar10" else "cifar-100-python.tar.gz"
    path = download(CIFAR_URL + fn, os.path.join(root, fn))
    parts = {}
    with tarfile.open(path, "r:gz") as tar:
        for m in tar.getmembers():
            base = os.path.basename(m.name)
            if m.isfile() and (base.startswith("data_batch") or base in ("test_batch", "train", "test")):
                parts[base] = pickle.load(tar.extractfile(m), encoding="bytes")
    key = b"labels" if name == "cifar10" else b"fine_labels"
    train = sorted(k for k in parts if k.startswith("data_batch") or k == "train")
    cat = lambda ks: (np.concatenate([parts[k][b"data"] for k in ks]).reshape(-1, 3, 32, 32), np.concatenate([np.array(parts[k][key]) for k in ks]))
    X, y = cat(train); Xt, yt = cat(["test_batch" if name == "cifar10" else "test"])
    return X, y, Xt, yt


CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32).reshape(1, 3, 1, 1); CIFAR_STD = np.array([0.247, 0.243, 0.261], np.float32).reshape(1, 3, 1, 1)


def load_svhn_test(n=2000, root=os.path.expanduser("~/mcdo_data")):
    """SVHN test images (out-of-distribution for CIFAR), normalised like CIFAR. Needs scipy to read the .mat file."""
    from scipy.io import loadmat
    path = download(SVHN_URL, os.path.join(root, "svhn_test_32x32.mat"))
    X = loadmat(path)["X"].transpose(3, 2, 0, 1)                 # (32, 32, 3, N) -> (N, 3, 32, 32)
    X = X[np.random.default_rng(1234).permutation(len(X))[:n]]
    return ((X.astype(np.float32) / 255.0) - CIFAR_MEAN) / CIFAR_STD


def load_data(name, seed, n_test=5000):
    rng = np.random.default_rng(1234)            # the data split is fixed across model seeds
    if name == "digits":
        from sklearn.datasets import load_digits
        X, y = load_digits(return_X_y=True)
        X = (X / 16.0).astype(np.float32)
        idx = rng.permutation(len(X))
        tr, va, te = idx[:1000], idx[1000:1297], idx[1297:]
        return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])
    if name == "mnist1d":
        from mnist1d.data import make_dataset, get_dataset_args
        a = get_dataset_args(); a.num_samples = 12000
        d = make_dataset(a)                      # procedurally generated, no download
        X = d["x"].astype(np.float32)[:, None, :]; y = d["y"]
        idx = rng.permutation(len(X))
        tr, va = idx[:8000], idx[8000:]
        Xt = d["x_test"].astype(np.float32)[:, None, :][:2000]; yt = d["y_test"][:2000]
        return (X[tr], y[tr]), (X[va], y[va]), (Xt, yt)
    if name in ("cifar10", "cifar100"):
        X, y, Xt, yt = load_cifar(name)                         # uint8 arrays (N, 3, 32, 32); no torchvision needed
        f = lambda a: ((a.astype(np.float32) / 255.0) - CIFAR_MEAN) / CIFAR_STD
        X, Xt = f(X), f(Xt)
        idx = rng.permutation(len(X)); tr, va = idx[:45000], idx[45000:]
        te = rng.permutation(len(Xt))[:n_test]
        return (X[tr], y[tr]), (X[va], y[va]), (Xt[te], yt[te])
    raise ValueError(name)


class MLP(nn.Module):
    def __init__(s, d, k, p):
        super().__init__()
        s.f1, s.f2, s.out, s.p = nn.Linear(d, 256), nn.Linear(256, 256), nn.Linear(256, k), p
    def forward(s, x):
        x = F.dropout(F.relu(s.f1(x)), s.p, s.training)
        x = F.dropout(F.relu(s.f2(x)), s.p, s.training)
        return s.out(x)


class CNN1D(nn.Module):
    def __init__(s, k, p):
        super().__init__()
        s.c1 = nn.Conv1d(1, 32, 5, padding=2); s.c2 = nn.Conv1d(32, 32, 5, stride=2, padding=2)
        s.c3 = nn.Conv1d(32, 32, 5, stride=2, padding=2); s.f = nn.Linear(320, 128); s.out = nn.Linear(128, k); s.p = p
    def forward(s, x):
        for c in (s.c1, s.c2, s.c3):
            x = F.dropout(F.relu(c(x)), s.p, s.training)
        x = F.dropout(F.relu(s.f(x.flatten(1))), s.p, s.training)
        return s.out(x)


class CNN2D(nn.Module):
    """VGG-style net for CIFAR. GroupNorm instead of BatchNorm so that train() only switches dropout."""
    def __init__(s, k, p):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(),
                                            nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(),
                                            nn.MaxPool2d(2), nn.Dropout(p))
        s.body = nn.Sequential(blk(3, 64), blk(64, 128), blk(128, 256))
        s.head = nn.Sequential(nn.Flatten(), nn.Linear(256 * 16, 512), nn.ReLU(), nn.Dropout(p), nn.Linear(512, k))
    def forward(s, x): return s.head(s.body(x))


class BasicBlock(nn.Module):
    """ResNet basic block with dropout between its two convolutions (as in Wide ResNets)."""
    def __init__(s, i, o, stride, p):
        super().__init__()
        s.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); s.b1 = nn.BatchNorm2d(o); s.drop = nn.Dropout(p)
        s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
        s.short = None if stride == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
    def forward(s, x):
        y = s.b2(s.c2(s.drop(F.relu(s.b1(s.c1(x))))))
        return F.relu(y + (x if s.short is None else s.short(x)))


class ResNet18(nn.Module):
    """CIFAR-style ResNet-18 (3x3 stem, no max-pool). MC dropout = BatchNorm in eval mode, Dropout modules active."""
    def __init__(s, k, p):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        cfg = [(64, 1), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), (512, 1)]; blocks = []; i = 64
        for o, st in cfg: blocks.append(BasicBlock(i, o, st, p)); i = o
        s.blocks = nn.Sequential(*blocks); s.fc = nn.Linear(512, k)
    def forward(s, x): return s.fc(F.adaptive_avg_pool2d(s.blocks(s.stem(x)), 1).flatten(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="digits"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p", type=float, default=0.3); ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--passes", type=int, default=2000); ap.add_argument("--val_passes", type=int, default=200)
    ap.add_argument("--out", default="runs"); ap.add_argument("--n_test", type=int, default=5000); ap.add_argument("--n_val", type=int, default=None); ap.add_argument("--holdout", default="", help="comma-separated classes removed from training and used as out-of-distribution test inputs, e.g. 8,9"); ap.add_argument("--arch", default="auto", help="auto | mlp | resnet18")
    ap.add_argument("--ood", default="", help="svhn: also store passes for SVHN test images (CIFAR only)"); ap.add_argument("--n_train", type=int, default=None, help="debugging: train on a subset")
    ap.add_argument("--noise", default="", help="comma-separated noise levels, e.g. 0,0.25,0.5: Gaussian noise with this standard deviation, in units of "
                    "the standard deviation of the training inputs, is added to the test inputs (and, for the matched files, to the validation inputs); "
                    "one file per level is written to <out>_clean (clean validation passes) and <out>_matched (noisy validation passes) instead of the usual file")
    ap.add_argument("--ls", type=float, default=0.0, help="label smoothing used in training")
    ap.add_argument("--mixup", type=float, default=0.0, help="mixup alpha used in training (0 = off); mixup makes networks under-confident")
    ap.add_argument("--save_weights", action="store_true", help="also save the trained weights next to the logit file")
    ap.add_argument("--with_main", action="store_true", help="with --noise: also write the usual clean file (default: only the noise files)")
    ap.add_argument("--noise_passes", type=int, default=None, help="test passes per noise level (default: --passes)")
    ap.add_argument("--noise_kinds", default="clean,matched", help="which noise files to write: clean (clean validation passes) and/or matched (equally noisy validation passes)")
    ap.add_argument("--noise_n", type=int, default=None, help="number of test and validation inputs used for the noise files (default: all)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", dev)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_data(a.dataset, a.seed, a.n_test)
    if a.n_val: Xva, yva = Xva[:a.n_val], yva[:a.n_val]
    if a.n_train: Xtr, ytr = Xtr[:a.n_train], ytr[:a.n_train]
    Xood = None
    if a.holdout:                                              # class-holdout OOD: train on the remaining classes only
        ho = np.array([int(c) for c in a.holdout.split(",")]); keep = np.setdiff1d(np.unique(ytr), ho)
        remap = -np.ones(int(ytr.max()) + 1, int); remap[keep] = np.arange(len(keep))
        Xood = Xte[np.isin(yte, ho)][:1000]
        (Xtr, ytr), (Xva, yva), (Xte, yte) = [(X[np.isin(y, keep)], remap[y[np.isin(y, keep)]]) for X, y in ((Xtr, ytr), (Xva, yva), (Xte, yte))]
    k = int(ytr.max()) + 1
    if a.arch == "mlp" and a.dataset == "mnist1d":            # MLP on MNIST-1D: fits train, generalises poorly -> over-confident
        Xtr, Xva, Xte = Xtr[:, 0], Xva[:, 0], Xte[:, 0]; net, ep, bs = MLP(40, k, a.p), 150, 128
        if Xood is not None: Xood = Xood[:, 0]
    elif a.dataset == "digits": net, ep, bs = MLP(Xtr.shape[1], k, a.p), 300, 64
    elif a.dataset == "mnist1d": net, ep, bs = CNN1D(k, a.p), 150, 128
    elif a.arch == "resnet18": net, ep, bs = ResNet18(k, a.p), 200, 128
    else: net, ep, bs = CNN2D(k, a.p), 60, 128
    if a.ood == "svhn": Xood = load_svhn_test()
    ep = a.epochs or ep
    net.to(dev)
    resnet = a.arch == "resnet18"
    if resnet:   # standard recipe: SGD + momentum, weight decay, cosine schedule, random crop + flip
        opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ep)
    else:        # no weight decay, no label smoothing, long training: the usual recipe for an over-confident network
        opt = torch.optim.Adam(net.parameters(), lr=1e-3); sched = None
    Xt, yt = torch.tensor(Xtr).to(dev), torch.tensor(ytr, dtype=torch.long).to(dev)
    amp = dev == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ar3 = torch.arange(3, device=dev)[None, :, None, None]; ar32 = torch.arange(32, device=dev)
    t0 = time.time()
    for e in range(ep):
        net.train(); perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), bs):
            j = perm[i:i + bs]; xb, yb = Xt[j], yt[j]
            if a.dataset.startswith("cifar"):
                flip = torch.rand(len(xb), device=dev) < 0.5; xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
                if resnet:                                  # per-image random crop from a 4-pixel reflection padding
                    xp = F.pad(xb, (4, 4, 4, 4), mode="reflect"); B = len(xb)
                    r = torch.randint(0, 9, (B,), device=dev); c = torch.randint(0, 9, (B,), device=dev)
                    xb = xp[torch.arange(B, device=dev)[:, None, None, None], ar3, (r[:, None] + ar32)[:, None, :, None], (c[:, None] + ar32)[:, None, None, :]]
            opt.zero_grad()
            if a.mixup > 0:                                 # mixup (Zhang et al. 2018): convex combination of inputs and of targets
                # lam as a device tensor, not a Python float: on Apple GPUs (MPS) every new float constant compiles and caches a new graph,
                # which leaks memory until the run fails (observed: out of memory after ~30 epochs)
                lam = torch.tensor(float(np.random.beta(a.mixup, a.mixup)), device=dev, dtype=xb.dtype); pj = torch.randperm(len(xb), device=dev)
                xb = lam * xb + (1 - lam) * xb[pj]
                with torch.autocast("cuda", enabled=amp):
                    out = net(xb); loss = lam * F.cross_entropy(out, yb, label_smoothing=a.ls) + (1 - lam) * F.cross_entropy(out, yb[pj], label_smoothing=a.ls)
            else:
                with torch.autocast("cuda", enabled=amp): loss = F.cross_entropy(net(xb), yb, label_smoothing=a.ls)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if sched: sched.step()
        if dev == "mps": torch.mps.empty_cache()
        if e == 0 or (e + 1) % 5 == 0: print(f"epoch {e + 1}/{ep}, {time.time() - t0:.0f}s", flush=True)
    print(f"trained {ep} epochs in {time.time() - t0:.0f}s")

    @torch.no_grad()
    def passes(X, n, train_mode):
        if resnet:
            net.eval()
            for m in net.modules():
                if isinstance(m, nn.Dropout): m.train(train_mode)
        else: net.train(train_mode)
        X = torch.tensor(X); out = []
        for _ in range(n):
            out.append(torch.cat([net(X[i:i + 1000].to(dev)).float().cpu() for i in range(0, len(X), 1000)]))
        return torch.stack(out, 1).numpy().astype(np.float32)        # (X, n, K)

    print("collecting MC-dropout passes ...", flush=True)
    stem = f"{a.dataset}{'-mlp' if a.arch == 'mlp' else ''}{'-resnet18' if a.arch == 'resnet18' else ''}{'-ls%g' % a.ls if a.ls else ''}{'-mix%g' % a.mixup if a.mixup else ''}"
    if a.save_weights: os.makedirs(a.out, exist_ok=True); torch.save(net.state_dict(), f"{a.out}/{stem}_p{a.p}_s{a.seed}_weights.pt")
    if a.noise:                                                # noisy test inputs: the network was trained on clean inputs
        sd = float(np.std(Xtr)); rng = np.random.default_rng(1000 + a.seed)
        nn_ = a.noise_n or len(Xte); Xt_, yt_, Xv_, yv_ = Xte[:nn_], yte[:nn_], Xva[:nn_], yva[:nn_]; npass = a.noise_passes or a.passes
        val_clean = passes(Xv_, a.val_passes, True); val_det = passes(Xv_, 1, False)[:, 0]
        for lv in [float(v) for v in a.noise.split(",")]:
            Xn = (Xt_ + lv * sd * rng.standard_normal(Xt_.shape)).astype(Xt_.dtype); Xvn = (Xv_ + lv * sd * rng.standard_normal(Xv_.shape)).astype(Xv_.dtype)
            base = dict(test_det=passes(Xn, 1, False)[:, 0], test_logits=passes(Xn, npass, True), y_test=yt_, y_val=yv_, noise=lv, input_sd=sd)
            print(f"noise {lv}: deterministic test acc {(base['test_det'].argmax(1) == yt_).mean():.4f}", flush=True)
            for kind in a.noise_kinds.split(","):
                extra = dict(val_logits=val_clean, val_det=val_det) if kind == "clean" else dict(val_logits=passes(Xvn, a.val_passes, True), val_det=passes(Xvn, 1, False)[:, 0])
                os.makedirs(f"{a.out}_{kind}", exist_ok=True); np.savez_compressed(f"{a.out}_{kind}/{stem}-noise{lv:g}_p{a.p}_s{a.seed}.npz", **base, **extra)
        if not a.with_main: return
    res = dict(test_det=passes(Xte, 1, False)[:, 0], val_det=passes(Xva, 1, False)[:, 0],
               test_logits=passes(Xte, a.passes, True), val_logits=passes(Xva, a.val_passes, True),
               y_test=yte, y_val=yva)
    if Xood is not None: res["ood_logits"] = passes(Xood, a.passes, True)
    acc_det = (res["test_det"].argmax(1) == yte).mean()
    print(f"deterministic test acc {acc_det:.4f}")
    os.makedirs(a.out, exist_ok=True)
    f = f"{a.out}/{stem}{'-ho' if a.holdout else ''}_p{a.p}_s{a.seed}.npz"; np.savez_compressed(f, **res); print("saved", f)


if __name__ == "__main__":
    main()
