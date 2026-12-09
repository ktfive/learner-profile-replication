"""Study 2: build engagement features from the KU Leuven dataset (Tiukhova et al., 2026; Zenodo 10.5281/zenodo.17087849).
Set KUL_DIR to the unzipped 'dataset' folder and OUT_DIR to a separate results folder (e.g. results_kul).
Writes features.pkl with the same structure as prep.py, so stage1-4 run unchanged."""
import os, pickle, time, numpy as np, pandas as pd
from config import out
D = os.environ.get("KUL_DIR", os.path.join(os.path.dirname(__file__), "..", "data_kul", "dataset")).rstrip("/") + "/"
YEARS = {"1819": "2018-19", "1920": "2019-20", "2021": "2020-21"}
COURSES = {"Accountancy": "ACC", "Global economics": "GE", "Global economics 1": "GE", "Global economics 2": "GE"}
TYPES = ["Assessments", "Course Main Page", "Course Material", "Forum", "Grades", "Other"]
t0 = time.time(); out_ = {}
for y, ay in YEARS.items():
    L = pd.read_csv(D + f"{y}_log_activity.csv", usecols=["COURSE_ID", "USER_ID", "CONTENT_ID", "SESSION_ID", "TIMESTAMP"],
                    dtype={"COURSE_ID": "category", "USER_ID": "int32", "CONTENT_ID": "int32", "SESSION_ID": "int64"})
    L["ts"] = pd.to_datetime(L.TIMESTAMP); L = L.drop(columns="TIMESTAMP")
    cc = pd.read_excel(D + f"{y}_course_content.xlsx")[["COURSE_ID", "CONTENT_ID", "CONTENT_TYPE"]]
    L = L.merge(cc, on=["COURSE_ID", "CONTENT_ID"], how="left")
    L["CONTENT_TYPE"] = L.CONTENT_TYPE.where(L.CONTENT_TYPE.isin(TYPES), "Other")
    P = pd.read_excel(D + f"{y}_course_participation.xlsx").drop_duplicates(["COURSE_ID", "USER_ID"])
    P["course"] = P.COURSE_ID.map(COURSES)
    # keep each student's activity on the course page of his or her own study programme
    L = L.merge(P[["COURSE_ID", "USER_ID", "course"]], on=["COURSE_ID", "USER_ID"], how="inner")
    for course, g in P.groupby("course"):
        s = L[L.course == course].copy()
        day0 = s.ts.dt.normalize().min()           # first day of the released log for this course and year
        s["date"] = (s.ts.dt.normalize() - day0).dt.days.astype(int)
        # one action = one distinct second per learner and content type (directory openings log several clicks at once)
        s = s.drop_duplicates(["USER_ID", "ts", "CONTENT_TYPE"])
        ids = g.USER_ID.values; idx = pd.Index(ids)
        info = pd.DataFrame({"id_student": ids, "final_result": np.where(g.PASSED.values == 1, "Pass", "Fail"),
                             "passed_first": g.PASSED_FIRST_ATTEMPT.values})
        rec = {"ids": ids, "info": info, "n_registered": len(g), "day0": str(day0.date())}
        for W in (28, 56):
            sw = s[s.date < W]
            A = sw.groupby(["USER_ID", "CONTENT_TYPE"]).size().unstack(fill_value=0)
            A = A.reindex(index=idx, columns=TYPES, fill_value=0).fillna(0).values.astype(float)
            tot = A.sum(1)
            wk = sw.assign(wk=sw.date // 7).groupby(["USER_ID", "wk"]).size().unstack(fill_value=0)
            Wk = wk.reindex(index=idx, columns=range(W // 7), fill_value=0).fillna(0).values.astype(float)
            days = sw.groupby(["USER_ID", "date"]).size().reset_index()
            active_days = days.groupby("USER_ID").date.nunique().reindex(idx, fill_value=0).values
            week_cov = (Wk > 0).mean(1)
            def longest_gap(dl):
                dl = np.sort(np.unique(dl)); pts = np.concatenate(([-1], dl, [W]))
                return int(np.max(np.diff(pts)) - 1)
            gaps = days.groupby("USER_ID").date.apply(lambda x: longest_gap(x.values)).reindex(idx).fillna(W).values
            breadth = sw.groupby("USER_ID").CONTENT_ID.nunique().reindex(idx, fill_value=0).values
            sessions = sw.groupby("USER_ID").SESSION_ID.nunique().reindex(idx, fill_value=0).values
            with np.errstate(invalid="ignore", divide="ignore"):
                fshare = np.where(tot > 0, A[:, TYPES.index("Forum")] / tot, 0.0)
                qshare = np.where(tot > 0, A[:, TYPES.index("Assessments")] / tot, 0.0)
            XE = np.column_stack([np.log1p(tot), active_days, week_cov, gaps, np.log1p(breadth),
                                  np.log1p(sessions), fshare, qshare]).astype(float)
            # every student in the dataset has an examination record, so none had withdrawn by day W
            rec[W] = {"A": np.log1p(A), "E": XE, "T": np.log1p(Wk), "inactive": tot == 0, "total": tot,
                      "enrolled": np.ones(len(ids), bool)}
        out_[(course, ay)] = rec
        print(course, ay, "day0", rec["day0"], "learners", len(ids), "actions(all) %d" % len(s),
              "inactive28 %.1f%%" % (100 * rec[28]["inactive"].mean()),
              "not passed %.1f%%" % (100 * (info.final_result == "Fail").mean()), round(time.time() - t0, 1), "s", flush=True)
pickle.dump({"cohorts": out_, "types": TYPES}, open(out("features.pkl"), "wb"))
print("done", round(time.time() - t0, 1))
