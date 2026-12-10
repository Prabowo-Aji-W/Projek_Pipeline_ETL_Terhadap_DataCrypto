"""Model: baseline naif, XGBoost, LSTM (PyTorch). Semua memprediksi log-return satu jam berikutnya."""
from __future__ import annotations

import numpy as np

MODELS = ["naive", "xgboost", "lstm", "ridge"]      # ridge: stand-in ringan untuk uji pipeline


def _scale_y(ytr):
    s = float(np.std(ytr)) if len(ytr) > 1 else 1.0
    return s if s > 1e-12 else 1.0


def fit_predict(name, fd, hp, seed, threads=2):
    n_te = len(fd.Xte)
    if name == "naive":
        return np.zeros(n_te)
    if n_te == 0 or len(fd.ytr) < 50:
        return np.full(n_te, np.nan)
    ysd = _scale_y(fd.ytr)
    ytr, yva = fd.ytr / ysd, fd.yva / ysd
    if name == "ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=10.0).fit(fd.Xtr.reshape(len(fd.Xtr), -1), ytr)
        return m.predict(fd.Xte.reshape(n_te, -1)) * ysd
    if name == "xgboost":
        import xgboost as xgb
        p = hp["xgboost"]
        m = xgb.XGBRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                             learning_rate=p["learning_rate"], subsample=p["subsample"],
                             colsample_bytree=p["colsample_bytree"], tree_method="hist",
                             random_state=seed, n_jobs=threads,
                             early_stopping_rounds=20 if len(yva) else None)
        ev = [(fd.Xva.reshape(len(fd.Xva), -1), yva)] if len(yva) else None
        m.fit(fd.Xtr.reshape(len(fd.Xtr), -1), ytr, eval_set=ev, verbose=False)
        return m.predict(fd.Xte.reshape(n_te, -1)) * ysd
    if name == "lstm":
        return _lstm(fd, hp, seed, threads, ytr, yva) * ysd
    raise ValueError(name)


def _lstm(fd, hp, seed, threads, ytr, yva):
    import torch
    from torch import nn
    p = hp["lstm"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    F = fd.Xtr.shape[2]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(F, p["units"], num_layers=p["layers"], batch_first=True,
                               dropout=p["dropout"] if p["layers"] > 1 else 0.0)
            self.fc = nn.Linear(p["units"], 1)

        def forward(self, x):
            return self.fc(self.rnn(x)[0][:, -1]).squeeze(-1)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=p["lr"])
    lossf = nn.MSELoss()
    Xt, yt = torch.from_numpy(fd.Xtr), torch.from_numpy(ytr.astype(np.float32))
    Xv, yv = torch.from_numpy(fd.Xva), torch.from_numpy(yva.astype(np.float32))
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    for _ in range(hp["max_epochs"]):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), p["batch"]):
            b = perm[i:i + p["batch"]]
            opt.zero_grad()
            lossf(net(Xt[b]), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(lossf(net(Xv), yv)) if len(Xv) else 0.0
        if vl < best - 1e-9:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= p["patience"]:
                break
    if best_state:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        Xe = torch.from_numpy(fd.Xte)
        return np.concatenate([net(Xe[i:i + 2048]).numpy() for i in range(0, len(Xe), 2048)])


def metrics(c_true, c_pred, r_true, r_pred) -> dict:
    ep, er = c_pred - c_true, r_pred - r_true
    return {"mae_price": float(np.mean(np.abs(ep))), "rmse_price": float(np.sqrt(np.mean(ep ** 2))),
            "mae_ret": float(np.mean(np.abs(er))), "rmse_ret": float(np.sqrt(np.mean(er ** 2)))}
