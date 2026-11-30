import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_squared_error

df = pd.read_csv(sys.argv[1])
X_cols = ["flyer_week","extended_hours","event_week","week_num","piedmont","evening_block","midterm_week","spring_break"]
X, y = df[X_cols], df["visits"]
print("Rank of design matrix (with intercept):", np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X])), "of", len(X_cols)+1)
print("extended_hours == midterm_week + spring_break for every row:", (df.extended_hours == df.midterm_week + df.spring_break).all())

lr = LinearRegression().fit(X, y)
df["Y_hat"] = lr.predict(X)
df["Baseline_Residual"] = y - df["Y_hat"]
print(f"\nBaseline OLS: R2={r2_score(y, df.Y_hat):.3f}  RMSE={mean_squared_error(y, df.Y_hat)**0.5:.2f}  intercept={lr.intercept_:.2f}")
for c, b in zip(X_cols, lr.coef_): print(f"  {c:15s} {b:8.3f}")
print("Residual mean / sd:", round(df.Baseline_Residual.mean(), 4), round(df.Baseline_Residual.std(), 3))
print(df.groupby("piedmont").Baseline_Residual.agg(["mean","std","min","max"]).round(2))

df["Context_Injection"] = df["piedmont"]
Z = StandardScaler().fit_transform(df[["Baseline_Residual","Context_Injection"]])
rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(Z)
    rows.append((k, km.inertia_, silhouette_score(Z, km.labels_)))
res = pd.DataFrame(rows, columns=["K","WCSS","Silhouette"])
res["WCSS_drop_%"] = (-res.WCSS.pct_change()*100).round(1)
print("\n", res.round(4).to_string(index=False))
res.to_csv("kmeans_sweep_results.csv", index=False)
df.drop(columns=["Context_Injection"]).to_csv("learning_center_visits_with_residuals.csv", index=False)

fig, ax1 = plt.subplots(figsize=(8,4.8))
ax1.plot(res.K, res.WCSS, "o-", color="#2a5db0", lw=2, label="WCSS (inertia)")
ax1.set_xlabel("Number of clusters K"); ax1.set_ylabel("WCSS", color="#2a5db0")
ax2 = ax1.twinx()
ax2.plot(res.K, res.Silhouette, "s--", color="#d9822b", lw=2, label="Avg silhouette")
ax2.set_ylabel("Average silhouette", color="#d9822b")
for k, w, s in zip(res.K, res.WCSS, res.Silhouette):
    ax2.annotate(f"{s:.3f}", (k, s), textcoords="offset points", xytext=(0,8), ha="center", fontsize=8, color="#d9822b")
ax1.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
ax1.set_title("Elbow (WCSS) and silhouette — K-Means on [Baseline_Residual, piedmont], standardized")
ax1.set_xticks(res.K); ax1.grid(alpha=.25)
fig.tight_layout(); fig.savefig("elbow_silhouette.png", dpi=160)

# describe best clusters for top K choices
for k in [res.loc[res.Silhouette.idxmax(),"K"], 4]:
    lab = KMeans(n_clusters=int(k), n_init=50, random_state=42).fit_predict(Z)
    print(f"\nK={k} cluster profiles:")
    print(df.assign(c=lab).groupby("c").agg(n=("visits","size"), piedmont=("piedmont","mean"), resid_mean=("Baseline_Residual","mean"), resid_min=("Baseline_Residual","min"), resid_max=("Baseline_Residual","max")).round(2))
