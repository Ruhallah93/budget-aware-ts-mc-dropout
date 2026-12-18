"""MC-dropout passes on CIFAR-100-C (Hendrycks & Dietterich 2019): natural corruptions as distribution shift.

Loads a network saved by mcd_collect.py --save_weights and, for each corruption and severity, writes a file with the
same keys as the clean file (validation passes are copied from it, so the temperature is fitted on CLEAN data),
which mcd_placement.py and mcd_budget.py read unchanged.

    python mcd_corrupt.py ~/mcdo_runs3/cifar100-resnet18-mix1_p0.5_s0.npz --out ~/mcdo_runs3_corrupt
"""
import argparse, os, tarfile
import numpy as np, torch, torch.nn as nn
from mcd_collect import ResNet18, CIFAR_MEAN, CIFAR_STD, download

URL = "https://zenodo.org/record/3555552/files/CIFAR-100-C.tar"
CORR = ["fog", "contrast", "motion_blur", "jpeg_compression", "snow"]   # none of them Gaussian noise, which the paper already covers


def load_c(root):
    d = os.path.join(root, "CIFAR-100-C")
    if not os.path.isdir(d):
        tar = download(URL, os.path.join(root, "CIFAR-100-C.tar")); print("extracting ...", flush=True)
        with tarfile.open(tar) as t: t.extractall(root)
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clean"); ap.add_argument("--out", required=True)
    ap.add_argument("--severities", default="3,5"); ap.add_argument("--n", type=int, default=2000); ap.add_argument("--passes", type=int, default=100)
    ap.add_argument("--root", default=os.path.expanduser("~/mcdo_data"))
    a = ap.parse_args()
    name = os.path.basename(a.clean)[:-4]; wpath = a.clean[:-4] + "_weights.pt"
    p = float(name.split("_p")[1].split("_s")[0]); dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    net = ResNet18(100, p); net.load_state_dict(torch.load(wpath, map_location="cpu")); net.to(dev).eval()
    for m in net.modules():
        if isinstance(m, nn.Dropout): m.train(True)                 # MC dropout: BatchNorm in eval mode, dropout active
    clean = np.load(a.clean); d = load_c(a.root); labels = np.load(os.path.join(d, "labels.npy"))
    idx = np.random.default_rng(1234).permutation(10000)[:a.n]; os.makedirs(a.out, exist_ok=True)

    @torch.no_grad()
    def passes(X, n):
        X = torch.tensor(X); return torch.stack([torch.cat([net(X[i:i + 1000].to(dev)).float().cpu() for i in range(0, len(X), 1000)]) for _ in range(n)], 1).numpy()

    for c in CORR:
        arr = np.load(os.path.join(d, c + ".npy"), mmap_mode="r")      # (50000, 32, 32, 3): severities 1..5, 10000 images each
        for sev in [int(s) for s in a.severities.split(",")]:
            f = f"{a.out}/{name.replace('_p', f'-C{c}{sev}_p', 1)}.npz"
            if os.path.exists(f): continue
            j = (sev - 1) * 10000 + idx
            X = ((np.asarray(arr[j]).transpose(0, 3, 1, 2).astype(np.float32) / 255.0) - CIFAR_MEAN) / CIFAR_STD
            Z = passes(X, a.passes); y = labels[j].astype(int)
            print(f"{c} severity {sev}: MC acc {((lambda E: (E / E.sum(-1, keepdims=True)).mean(1))(np.exp(Z - Z.max(-1, keepdims=True))).argmax(1) == y).mean():.4f}", flush=True)
            np.savez_compressed(f, test_logits=Z.astype(np.float32), y_test=y, val_logits=clean["val_logits"], y_val=clean["y_val"], val_det=clean["val_det"],
                                test_det=Z[:, 0], corruption=c, severity=sev)


if __name__ == "__main__":
    main()
