import sys, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
df = pd.read_csv(sys.argv[1])
X_cols = ["flyer_week","extended_hours","event_week","week_num","piedmont","evening_block","midterm_week","spring_break"]
lr = LinearRegression().fit(df[X_cols], df.visits)
df["Y_hat"] = lr.predict(df[X_cols]); df["Baseline_Residual"] = df.visits - df.Y_hat
Z = StandardScaler().fit_transform(df[["Baseline_Residual","piedmont"]])
lab = KMeans(n_clusters=3, n_init=50, random_state=42).fit_predict(Z)
# relabel deterministically: 0=Commons, 1=Piedmont over, 2=Piedmont under
m = df.assign(c=lab).groupby("c").agg(p=("piedmont","mean"), r=("Baseline_Residual","mean"))
order = {m[m.p<0.5].index[0]:0, m[(m.p>0.5)&(m.r>0)].index[0]:1, m[(m.p>0.5)&(m.r<0)].index[0]:2}
df["Cluster_ID"] = [order[l] for l in lab]
feats = X_cols + ["snack_week"]
g = df.groupby("Cluster_ID")
t = g[feats + ["Baseline_Residual","visits","Y_hat"]].mean()
t.insert(0,"n",g.size())
pd.set_option("display.width",250)
print(t.round(3).T.to_string())
# t-test-ish: residual SE
print("\nresid mean / sd / se:"); s=g.Baseline_Residual.agg(["mean","std","count"]); s["se"]=s["std"]/s["count"]**.5; s["t"]=s["mean"]/s["se"]; print(s.round(3))
fy = df[(df.piedmont==1)&(df.snack_week==1)]
print("\nFirst-year snack-week rows:", len(fy)); print(fy.Cluster_ID.value_counts().sort_index())
print(fy.groupby("Cluster_ID").agg(n=("visits","size"),resid=("Baseline_Residual","mean"),evening=("evening_block","mean")).round(2))
print("\nPiedmont snack vs non-snack residual:", df[df.piedmont==1].groupby("snack_week").Baseline_Residual.mean().round(2).to_dict())
print("Commons snack vs non-snack residual:", df[df.piedmont==0].groupby("snack_week").Baseline_Residual.mean().round(2).to_dict())
# composition hints for clusters 1/2
print("\nShare by week_num within piedmont clusters:")
print(pd.crosstab(df[df.piedmont==1].week_num, df[df.piedmont==1].Cluster_ID, normalize="index").round(2))
print(pd.crosstab(df[df.piedmont==1].block, df[df.piedmont==1].Cluster_ID))
print(pd.crosstab(df[df.piedmont==1].center, df[df.piedmont==1].Cluster_ID))
df.drop(columns=[]).to_csv("learning_center_visits_k3_clusters.csv", index=False)
t.round(3).to_csv("k3_cluster_profiles.csv")
