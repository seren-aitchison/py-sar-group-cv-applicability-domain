from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

n_series = 12
n_per_series = 15
n_cmpd = n_series * n_per_series
n_desc = 30

series = np.repeat([f"SER_{i:02d}" for i in range(1, n_series + 1)], n_per_series)
series_shift = {f"SER_{i:02d}": rng.normal(0.0, 0.6) for i in range(1, n_series + 1)}
X = rng.normal(0.0, 1.0, size=(n_cmpd, n_desc))
pic50 = 6.2 + np.array([series_shift[s] for s in series]) + 0.45 * X[:, 0] - 0.35 * X[:, 1] + rng.normal(0.0, 0.35, n_cmpd)

# Applicability domain: mean Euclidean distance to other compounds in standardized descriptor space
X_std = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
dist_mat = np.linalg.norm(X_std[:, None, :] - X_std[None, :, :], axis=2)
np.fill_diagonal(dist_mat, np.nan)
mean_dist = np.nanmean(dist_mat, axis=1)
ad_cutoff = float(np.percentile(mean_dist, 95))

# 6-fold series-grouped ridge prediction (closed-form ridge with fold-isolated scaling)
unique_series = rng.permutation(np.unique(series))
series_to_fold = {s: (idx % 6) for idx, s in enumerate(unique_series)}
folds = np.array([series_to_fold[s] for s in series])

oof_pred = np.zeros(n_cmpd)
for f in range(6):
    tr = folds != f
    te = folds == f
    mu = X[tr].mean(axis=0)
    sd = np.where(X[tr].std(axis=0) == 0, 1.0, X[tr].std(axis=0))
    X_tr = (X[tr] - mu) / sd
    X_te = (X[te] - mu) / sd
    y_tr = pic50[tr]

    X_tr_aug = np.column_stack([np.ones(len(y_tr)), X_tr])
    X_te_aug = np.column_stack([np.ones(len(te.nonzero()[0])), X_te])
    pen = np.diag([0.0] + [10.0] * n_desc)
    beta = np.linalg.solve(X_tr_aug.T @ X_tr_aug + pen, X_tr_aug.T @ y_tr)
    oof_pred[te] = X_te_aug @ beta

rmse = float(np.sqrt(np.mean((pic50 - oof_pred) ** 2)))
r2 = float(1.0 - np.sum((pic50 - oof_pred) ** 2) / np.sum((pic50 - pic50.mean()) ** 2))

pd.DataFrame({
    "compound_id": [f"CMPD_{i:03d}" for i in range(1, n_cmpd + 1)],
    "chem_series": series,
    "pic50": np.round(pic50, 3),
    "oof_pred_pic50": np.round(oof_pred, 3),
    "mean_desc_dist": np.round(mean_dist, 3),
    "outside_ad_95": mean_dist >= ad_cutoff,
}).to_csv(results_dir / "sar_group_cv_predictions.csv", index=False)

pd.DataFrame([{
    "n_compounds": n_cmpd,
    "n_series": n_series,
    "group_cv_rmse": round(rmse, 4),
    "group_cv_r2": round(r2, 4),
    "ad_95_cutoff": round(ad_cutoff, 4),
    "n_outside_ad": int(np.sum(mean_dist >= ad_cutoff)),
}]).to_csv(results_dir / "sar_group_cv_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=300)
ax.scatter(pic50, oof_pred, c=np.where(mean_dist >= ad_cutoff, "#d95f02", "#2b5c8f"), alpha=0.8, s=28)
lims = [min(pic50.min(), oof_pred.min()) - 0.2, max(pic50.max(), oof_pred.max()) + 0.2]
ax.plot(lims, lims, "--", color="grey", linewidth=1)
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_title("Group-CV pIC50 Predictions & Applicability Domain Flag")
ax.set_xlabel("Observed pIC50")
ax.set_ylabel("Out-of-Fold Predicted pIC50")
fig.tight_layout()
fig.savefig(results_dir / "sar_group_cv_scatter.png")
plt.close(fig)
