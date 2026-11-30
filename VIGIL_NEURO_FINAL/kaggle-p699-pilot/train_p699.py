"""Fine-tune three existing modular utility heads on Kaggle CUDA, keeping risk fixed."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


def batch(path, mean, std):
    with np.load(path, allow_pickle=False) as d:
        seq = (d["X"] - mean) / np.maximum(std, 1e-4)
        targets = np.column_stack((d["y_progress_protected"], d["y_signed_delta_u"]))
        return tuple(torch.as_tensor(a, device="cuda") for a in (seq, d["action"], targets))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot requires Kaggle CUDA")
    root, = [p.parent for p in Path("/kaggle/input").rglob("frozen.npz")]
    spec = importlib.util.spec_from_file_location("p69_trainer", root / "train_p69_gpu.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    output = Path("/kaggle/working")
    with np.load(root / "frozen.npz", allow_pickle=False) as archive:
        weights = dict(archive)
    train, val = [batch(root / f"{split}.npz", weights["feat_mean"], weights["feat_std"])
                  for split in ("train", "val")]
    report = dict(device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  train_rows=len(train[0]), val_rows=len(val[0]), epochs=30, lr=0.0003, seeds={},
                  inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in root.iterdir() if p.is_file()})
    for seed in (7, 17, 27):
        torch.manual_seed(seed)
        prefix = f"Full_Bio_Modular__s{seed}__"
        model = trainer.ModularBioNet(weights[prefix+"adj"], weights[prefix+"sign"], 24, seed=seed).cuda()
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(torch.as_tensor(weights[prefix + name], device="cuda"))
                param.requires_grad_(name.startswith("hu"))
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=report["lr"])
        def validation():
            with torch.no_grad():
                pred = model(val[0], val[1])[0][:, 6:8]
                return (pred - val[2]).abs().mean(dim=0).tolist()

        initial = validation()
        best_score = float("inf")
        for epoch in range(1, 31):
            model.train()
            for indices in torch.randperm(len(train[0]), device="cuda").split(64):
                pred = model(train[0][indices], train[1][indices])[0][:, 6:8]
                loss = (pred - train[2][indices]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            errors = validation()
            score = sum(errors)
            if score < best_score:
                best_score = score
                best = dict(epoch=epoch, val_mae=errors)
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        weights[prefix + name] = param.detach().cpu().numpy().copy()
        report["seeds"][seed] = dict(before_val_mae=initial, best_trained=best)
        print(seed, best, flush=True)
    np.savez_compressed(output / "pilot_weights.npz", **weights)
    (output / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
