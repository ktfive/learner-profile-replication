import pandas as pd, numpy as np, pickle, time, sys
from config import DATA_DIR, out
D = DATA_DIR.rstrip("/") + "/"
t0 = time.time()
info = pd.read_csv(D+"studentInfo.csv", na_values=["?"])
reg = pd.read_csv(D+"studentRegistration.csv", na_values=["?"])
for c in ["date_registration","date_unregistration"]: reg[c]=pd.to_numeric(reg[c], errors="coerce")
vle = pd.read_csv(D+"vle.csv")
courses = pd.read_csv(D+"courses.csv")
sv = pd.read_csv(D+"studentVle.csv", dtype={"code_module":"category","code_presentation":"category",
      "id_student":"int32","id_site":"int32","date":"int16","sum_click":"int32"})
print("loaded", sv.shape, round(time.time()-t0,1), "s", flush=True)
sv = sv.merge(vle[["id_site","activity_type"]], on="id_site", how="left")
types = sorted(vle.activity_type.unique())
print("activity types", len(types), types, flush=True)
FORUM = {"forumng","oucollaborate","ouelluminate","ouwiki"}
QUIZ = {"quiz","externalquiz"}
reg_info = info.merge(reg, on=["code_module","code_presentation","id_student"], how="left")
out_ = {}
for (m,p), g in reg_info.groupby(["code_module","code_presentation"]):
    keep = (g.date_registration <= 0) & (g.date_unregistration.isna() | (g.date_unregistration > 0))
    coh = g[keep].copy()
    ids = coh.id_student.values
    s = sv[(sv.code_module==m)&(sv.code_presentation==p)&(sv.id_student.isin(ids))]
    rec = {"ids": ids, "info": coh.reset_index(drop=True), "n_registered": len(g)}
    for W in (28, 56):
        sw = s[s.date < W]
        idx = pd.Index(ids)
        # activity mix
        A = sw.pivot_table(index="id_student", columns="activity_type", values="sum_click", aggfunc="sum", fill_value=0)
        A = A.reindex(index=idx, columns=types, fill_value=0).fillna(0).values.astype(float)
        XA = np.log1p(A)
        tot = A.sum(1)
        # weekly (days 0..W-1)
        s0 = sw[sw.date >= 0].copy(); s0["wk"] = s0.date // 7
        Wk = s0.pivot_table(index="id_student", columns="wk", values="sum_click", aggfunc="sum", fill_value=0)
        Wk = Wk.reindex(index=idx, columns=range(W//7), fill_value=0).fillna(0).values.astype(float)
        XT = np.log1p(Wk)
        # indicators
        days = s0.groupby(["id_student","date"]).sum_click.sum().reset_index()
        active_days = days.groupby("id_student").date.nunique().reindex(idx, fill_value=0).values
        week_cov = (Wk > 0).mean(1)
        def longest_gap(dl):
            dl = np.sort(np.unique(dl)); pts = np.concatenate(([-1], dl, [W]))
            return int(np.max(np.diff(pts)) - 1)
        gaps = days.groupby("id_student").date.apply(lambda x: longest_gap(x.values)).reindex(idx).fillna(W).values
        breadth = (A > 0).sum(1)
        pre = sw[sw.date < 0].groupby("id_student").sum_click.sum().reindex(idx, fill_value=0).values
        fcols = [types.index(t) for t in types if t in FORUM]; qcols = [types.index(t) for t in types if t in QUIZ]
        with np.errstate(invalid="ignore", divide="ignore"):
            fshare = np.where(tot > 0, A[:, fcols].sum(1) / tot, 0.0)
            qshare = np.where(tot > 0, A[:, qcols].sum(1) / tot, 0.0)
        XE = np.column_stack([np.log1p(tot), active_days, week_cov, gaps, breadth, np.log1p(pre), fshare, qshare]).astype(float)
        # still enrolled on day W: support can only be offered to learners who have not withdrawn yet
        enrolled = (coh.date_unregistration.isna() | (coh.date_unregistration > W)).values
        rec[W] = {"A": XA, "E": XE, "T": XT, "inactive": tot == 0, "total": tot, "enrolled": enrolled}
    out_[(m,p)] = rec
    print(m, p, "registered", len(g), "analysed", len(ids), "inactive28 %.1f%%" % (100*rec[28]["inactive"].mean()), "withdrawn by 28/56: %d/%d" % ((~rec[28]["enrolled"]).sum(), (~rec[56]["enrolled"]).sum()),
          "noncompl %.1f%%" % (100*coh.final_result.isin(["Fail","Withdrawn"]).mean()), round(time.time()-t0,1), "s", flush=True)
pickle.dump({"cohorts": out_, "types": types}, open(out("features.pkl"),"wb"))
print("done", round(time.time()-t0,1))
