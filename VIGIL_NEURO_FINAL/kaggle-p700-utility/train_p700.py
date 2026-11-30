"""P7.0: fine-tune the modular utility heads on closed-loop controller states (Kaggle CUDA), risk heads fixed."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

EPOCHS = 40
LR = 3e-4
FORWARD, BRAKE = 0, 2


def load(path, mean, std):
    with np.load(path, allow_pickle=False) as d:
        seq = (d["X"] - mean) / np.maximum(std, 1e-4)
        targets = np.column_stack((d["y_progress_protected"], d["y_signed_delta_u"]))
        return [torch.as_tensor(a, device="cuda") for a in (seq, d["action"], targets)]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires Kaggle CUDA")
    root, = [p.parent for p in Path("/kaggle/input").rglob("frozen.npz")]
    spec = importlib.util.spec_from_file_location("p69_trainer", root / "train_p69_gpu.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    out = Path("/kaggle/working")
    with np.load(root / "frozen.npz", allow_pickle=False) as archive:
        weights = dict(archive)
    m, s = weights["feat_mean"], weights["feat_std"]
    closed, prior = load(root / "train.npz", m, s), load(root / "prior_train.npz", m, s)
    train = [torch.cat((a, b)) for a, b in zip(closed, prior)]
    val_closed, val_prior = load(root / "val.npz", m, s), load(root / "prior_val.npz", m, s)
    report = dict(device=torch.cuda.get_device_name(), cuda=torch.version.cuda, epochs=EPOCHS, lr=LR,
                  train_rows=dict(closed_loop=len(closed[0]), prior=len(prior[0])),
                  val_rows=dict(closed_loop=len(val_closed[0]), prior=len(val_prior[0])), seeds={},
                  inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.iterdir()) if p.is_file()})

    for seed in (7, 17, 27):
        torch.manual_seed(seed)
        prefix = f"Full_Bio_Modular__s{seed}__"
        model = trainer.ModularBioNet(weights[prefix + "adj"], weights[prefix + "sign"], 24, seed=seed).cuda()
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(torch.as_tensor(weights[prefix + name], device="cuda"))
                param.requires_grad_(name.startswith("hu"))
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)

        def evaluate():
            model.eval()
            res = {}
            with torch.no_grad():
                for tag, (x, a, y) in (("closed_loop", val_closed), ("prior", val_prior)):
                    pred = model(x, a)[0][:, 6:8]
                    res[tag + "_mae"] = (pred - y).abs().mean(dim=0).tolist()
                    if tag == "closed_loop":  # rows are grouped per state in ACTIONS order
                        p5, y5 = pred[:, 0].view(-1, 5), y[:, 0].view(-1, 5)
                        dp, dy = p5[:, FORWARD] - p5[:, BRAKE], y5[:, FORWARD] - y5[:, BRAKE]
                        res["fwd_minus_brake_mae"] = float((dp - dy).abs().mean())
                        res["fwd_vs_brake_sign_agree"] = float(((dp > 0) == (dy > 0)).float().mean())
            return res

        before = evaluate()
        best, best_score = None, float("inf")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for idx in torch.randperm(len(train[0]), device="cuda").split(64):
                pred = model(train[0][idx], train[1][idx])[0][:, 6:8]
                loss = (pred - train[2][idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            r = evaluate()
            score = sum(r["closed_loop_mae"]) + r["fwd_minus_brake_mae"]
            if score < best_score:
                best_score, best = score, dict(epoch=epoch, **r)
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        weights[prefix + name] = param.detach().cpu().numpy().copy()
        report["seeds"][seed] = dict(before=before, best=best)
        print(seed, json.dumps(report["seeds"][seed]), flush=True)
    np.savez_compressed(out / "p700_weights.npz", **weights)
    (out / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
