# ==============================================================================
# CELL 1: ENVIRONMENT SETUP & IMPORTS
# ==============================================================================
import os
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import KBinsDiscretizer

warnings.simplefilter("ignore")

# Verification check to see mapped assets
print("Detected files:")
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# ==============================================================================
# CELL 2: GLOBAL CONFIGURATION (CFG)
# ==============================================================================
class CFG:
    COMP_PATH = "/kaggle/input/competitions/playground-series-s6e5/"
    # Updated to reflect Kaggle's clean dataset mount path structure
    ORIG_PATH = "/kaggle/input/f1-strategy-dataset-v4/"
    TARGET    = "PitNextLap"
    N_SPLITS  = 5
    SEED      = 2026
    
    USE_ORIG       = True
    ORIG_WEIGHT    = 0.65      
    USE_GROUP_CV   = False

    TE_COMBOS = [("Race", "Compound"), ("Race", "Year")]
    TE_SMOOTH = 60.0

    PARAMS = dict(
        objective         = "binary",
        metric            = "auc",
        learning_rate     = 0.025,
        num_leaves        = 63,
        max_depth         = 8,
        min_child_samples = 60,
        subsample         = 0.85,
        subsample_freq    = 1,
        colsample_bytree  = 0.80,
        reg_alpha         = 0.3,
        reg_lambda        = 3.0,
        min_split_gain    = 0.0,
        random_state      = SEED,
        n_estimators      = 8000,
        verbose           = -1,
        n_jobs            = -1,
    )

# ==============================================================================
# CELL 3: DATA LOADING & MERGING
# ==============================================================================
print("\n" + "=" * 60)
print("Loading Datasets")
print("=" * 60)

comp_train = pd.read_csv(CFG.COMP_PATH + "train.csv")
test_raw   = pd.read_csv(CFG.COMP_PATH + "test.csv")
subm       = pd.read_csv(CFG.COMP_PATH + "sample_submission.csv")

comp_train["__is_orig"] = 0
test_raw["__is_orig"]   = 0

try:
    # Pulling from Tien-Thinh's clean historical dataset format
    orig_train = pd.read_csv(CFG.ORIG_PATH + "f1_strategy_dataset_v4.csv")
    orig_train = orig_train.drop(columns=["Normalized_TyreLife"], errors="ignore")
    orig_train = orig_train[[c for c in comp_train.columns if c in orig_train.columns]]
    orig_train["__is_orig"] = 1
    print(f"  Competition train shape : {comp_train.shape}")
    print(f"  Clean Original train shape: {orig_train.shape}")
except FileNotFoundError:
    orig_train = pd.DataFrame(columns=comp_train.columns)
    print("  Original dataset file not found at path! Processing with competition files only.")

print(f"  Test partition shape     : {test_raw.shape}")

# ==============================================================================
# CELL 4: FEATURE ENGINEERING CLASS
# ==============================================================================
print("\n" + "=" * 60)
print("Defining Feature Engineering Pipeline")
print("=" * 60)

class FeatureEngineer:
    IMPORTANT_COMBOS = [("Race", "Compound"), ("Race", "Year")]
    BIN_CONFIG       = {"RaceProgress": 150, "LapTime (s)": 7}

    def __init__(self, cat_cols: list, num_cols: list):
        self.cat_cols    = cat_cols
        self.num_cols    = num_cols
        self._state      = {}
        self.combo_names = []

    def fit_transform(self, df): return self._transform(df, fit=True)
    def transform(self, df):     return self._transform(df, fit=False)

    def _transform(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()

        # Custom domain ratios for tyre degradation and pace analysis
        df["feat_RemainingRace"]              = (1 - df["RaceProgress"]).astype("float32")
        df["feat_WearRate"]                   = (df["TyreLife"] / (df["LapNumber"] + 1)).astype("float32")
        df["feat_TyreLife_per_Stint"]         = (df["TyreLife"] / (df["Stint"] + 1)).astype("float32")
        df["feat_TyreLife_x_RaceProgress"]    = (df["TyreLife"] * df["RaceProgress"]).astype("float32")
        df["feat_LapNumber_div_RaceProgress"] = (df["LapNumber"] / (df["RaceProgress"] + 1e-6)).astype("float32")
        df["feat_TyreLife_div_LapNumber"]     = (df["TyreLife"] / df["LapNumber"].clip(lower=1)).astype("float32")
        df["feat_Degrad_per_TyreLife"]        = (df["Cumulative_Degradation"] / (df["TyreLife"] + 1)).astype("float32")
        df["feat_Position_per_Lap"]           = (df["Position"] / df["LapNumber"].clip(lower=1)).astype("float32")

        extra_num = [
            "feat_LapNumber_div_RaceProgress",
            "feat_TyreLife_div_LapNumber",
            "feat_Degrad_per_TyreLife",
            "feat_Position_per_Lap",
        ]

        # One-Hot Encoding for Compound types
        for c in ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]:
            df[f"ohe_Compound_{c}"] = (df["Compound"].astype(str) == c).astype("int8")

        # Floored feature binning 
        floor_cols = self.num_cols + extra_num
        for col in floor_cols:
            cname = f"floor_{col}"
            floored = np.floor(df[col])
            if fit:
                _, uniques = floored.factorize()
                self._state[f"fc_{col}"] = {v: i for i, v in enumerate(uniques)}
            df[cname] = floored.map(self._state[f"fc_{col}"]).fillna(-1).astype("int32")

        # Frequency/Count encoding
        for col in self.cat_cols:
            cname = f"count_{col}"
            if fit:
                self._state[f"cnt_{col}"] = df[col].value_counts()
            df[cname] = df[col].map(self._state[f"cnt_{col}"]).fillna(0).astype("int32")

        # Quantile binning via KBinsDiscretizer
        for col, n_bins in self.BIN_CONFIG.items():
            bname = f"kbin_{col}_{n_bins}"
            if fit:
                kb = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile", subsample=None)
                self._state[f"kb_{col}"] = kb
                df[bname] = kb.fit_transform(df[[col]]).ravel().astype("int32")
            else:
                df[bname] = self._state[f"kb_{col}"].transform(df[[col]]).ravel().astype("int32")

        # Composite categorical key combinations safely handled
        self.combo_names = []
        for cols in self.IMPORTANT_COMBOS:
            cname = "_x_".join(cols)
            self.combo_names.append(cname)
            df[cname] = df[cols[0]].astype(str).fillna("MISSING") + "_" + df[cols[1]].astype(str).fillna("MISSING")

        df = df.replace([np.inf, -np.inf], np.nan)
        return df

CAT_COLS = test_raw.drop(columns=["id", "__is_orig"], errors="ignore").select_dtypes(include=["object", "category"]).columns.tolist()
NUM_COLS = [c for c in test_raw.columns if c not in ["id"] and c not in CAT_COLS]

print(f"  Base categorical columns detected: {CAT_COLS}")
print(f"  Base numerical columns detected  : {NUM_COLS}")

# ==============================================================================
# CELL 5: TARGET ENCODING MECHANIC & CROSS-VALIDATION LOOP
# ==============================================================================
print("\n" + "=" * 60)
print(f"Running Cross-Validation Loop ({CFG.N_SPLITS}-Fold LightGBM)")
print("=" * 60)

def weighted_smooth_target_encoding(tr_combo, y_tr, w_tr, va_combo, te_combo, cols, n_splits, smooth, seed):
    y_arr = np.asarray(y_tr).astype(float)
    w_arr = np.asarray(w_tr).astype(float)
    global_mean = np.average(y_arr, weights=w_arr)

    enc_tr = pd.DataFrame(index=tr_combo.index)
    enc_va = pd.DataFrame(index=va_combo.index)
    enc_te = pd.DataFrame(index=te_combo.index)

    inner = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for col in cols:
        new_col = f"te_{col}"
        oof = np.zeros(len(tr_combo), dtype="float32")

        tmp_all = pd.DataFrame({
            "key": tr_combo[col].astype(str).values,
            "y": y_arr,
            "w": w_arr,
            "yw": y_arr * w_arr,
        })

        for in_idx, out_idx in inner.split(tr_combo, y_arr):
            tmp = tmp_all.iloc[in_idx]
            stat = tmp.groupby("key").agg(yw=("yw", "sum"), w=("w", "sum"))
            mapping = (stat["yw"] + smooth * global_mean) / (stat["w"] + smooth)
            oof[out_idx] = tr_combo.iloc[out_idx][col].astype(str).map(mapping).fillna(global_mean).astype("float32").values

        stat = tmp_all.groupby("key").agg(yw=("yw", "sum"), w=("w", "sum"))
        mapping = (stat["yw"] + smooth * global_mean) / (stat["w"] + smooth)

        enc_tr[new_col] = oof
        enc_va[new_col] = va_combo[col].astype(str).map(mapping).fillna(global_mean).astype("float32").values
        enc_te[new_col] = te_combo[col].astype(str).map(mapping).fillna(global_mean).astype("float32").values

    return enc_tr, enc_va, enc_te

y = comp_train[CFG.TARGET].copy()
oof_preds  = np.zeros(len(comp_train))
test_preds = np.zeros(len(test_raw))
fold_aucs  = []
best_iters = []

if CFG.USE_GROUP_CV:
    groups = comp_train["Race"].astype(str) + "_" + comp_train["Year"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=CFG.N_SPLITS, shuffle=True, random_state=CFG.SEED)
    split_iter = splitter.split(comp_train, y, groups)
    print("  CV configuration selected: StratifiedGroupKFold grouped by Race_Year")
else:
    splitter = StratifiedKFold(n_splits=CFG.N_SPLITS, shuffle=True, random_state=CFG.SEED)
    split_iter = splitter.split(comp_train, y)
    print("  CV configuration selected: StratifiedKFold on competition dataset")

print(f"  USE_ORIG={CFG.USE_ORIG} | DATASET_WEIGHT={CFG.ORIG_WEIGHT} | TARGET_SMOOTHING={CFG.TE_SMOOTH}")

for fold, (tr_idx, va_idx) in enumerate(split_iter, start=1):
    print(f"\n  ── Processing Split Fold {fold}/{CFG.N_SPLITS} ──")

    tr_raw = comp_train.iloc[tr_idx].copy()
    va_raw = comp_train.iloc[va_idx].copy()

    if CFG.USE_ORIG and len(orig_train) > 0:
        tr_all_raw = pd.concat([tr_raw, orig_train], ignore_index=True)
    else:
        tr_all_raw = tr_raw.copy()

    y_tr_all = tr_all_raw[CFG.TARGET].copy()
    y_va     = va_raw[CFG.TARGET].copy()
    w_tr_all = np.where(tr_all_raw["__is_orig"].values == 1, CFG.ORIG_WEIGHT, 1.0)

    fe = FeatureEngineer(CAT_COLS, NUM_COLS)
    tr_all_fe = fe.fit_transform(tr_all_raw)
    va_fe     = fe.transform(va_raw)
    te_fe     = fe.transform(test_raw)
    combo_names = fe.combo_names

    for col in CAT_COLS:
        known = pd.concat([tr_all_fe[col].astype(str), te_fe[col].astype(str)], ignore_index=True).unique()
        mp = {v: i for i, v in enumerate(known)}
        tr_all_fe[col] = tr_all_fe[col].astype(str).map(mp).fillna(-1).astype("int32")
        va_fe[col]     = va_fe[col].astype(str).map(mp).fillna(-1).astype("int32")
        te_fe[col]     = te_fe[col].astype(str).map(mp).fillna(-1).astype("int32")

    DROP = {"id", CFG.TARGET} | set(combo_names)
    FEAT = [c for c in tr_all_fe.columns if c not in DROP]

    X_tr = tr_all_fe[FEAT].copy()
    X_va = va_fe[FEAT].copy()
    X_te = te_fe[FEAT].copy()

    enc_tr, enc_va, enc_te = weighted_smooth_target_encoding(
        tr_combo=tr_all_fe[combo_names],
        y_tr=y_tr_all,
        w_tr=w_tr_all,
        va_combo=va_fe[combo_names],
        te_combo=te_fe[combo_names],
        cols=combo_names,
        n_splits=CFG.N_SPLITS,
        smooth=CFG.TE_SMOOTH,
        seed=CFG.SEED + fold,
    )
    X_tr = pd.concat([X_tr, enc_tr], axis=1)
    X_va = pd.concat([X_va, enc_va], axis=1)
    X_te = pd.concat([X_te, enc_te], axis=1)

    model = lgb.LGBMClassifier(**CFG.PARAMS)
    model.fit(
        X_tr, y_tr_all,
        sample_weight=w_tr_all,
        eval_set=[(X_va, y_va)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(300, verbose=False),
            lgb.log_evaluation(500)
        ],
    )

    va_prob = model.predict_proba(X_va)[:, 1]
    oof_preds[va_idx] = va_prob
    test_preds += model.predict_proba(X_te)[:, 1] / CFG.N_SPLITS

    auc = roc_auc_score(y_va, va_prob)
    fold_aucs.append(auc)
    best_iters.append(model.best_iteration_)

    print(f"  Valid positive distribution rate: {y_va.mean():.5f}")
    print(f"  Active features processed       : {len(X_tr.columns)}")
    print(f"  Train row shape: {len(X_tr):,} | Validation row shape: {len(X_va):,}")
    print(f"  Convergence Iteration: {model.best_iteration_:>5} | Validation Split AUC: {auc:.5f}")

# ==============================================================================
# CELL 6: EVALUATION METRICS SUMMARY
# ==============================================================================
oof_auc = roc_auc_score(y, oof_preds)
print("\n" + "=" * 60)
print("Out-Of-Fold Validation Performance Results")
print("=" * 60)
print(f"  Isolated Fold Metrics : {[f'{s:.5f}' for s in fold_aucs]}")
print(f"  Aggregated Mean ± Std : {np.mean(fold_aucs):.5f} ± {np.std(fold_aucs):.5f}")
print(f"  Definitive Local OOF AUC Score: {oof_auc:.5f}")
print(f"  Trees Grown Per Model : {best_iters}")
print(f"  Average Iterations    : {np.mean(best_iters):.1f}")

# ==============================================================================
# CELL 7: SUBMISSION & ENSEMBLE EXPORT
# ==============================================================================
print("\n" + "=" * 60)
print("Writing Output Data Files to Disk")
print("=" * 60)

# Save Out-Of-Fold metrics for alignment tracking or future blending models
pd.DataFrame({"id": comp_train["id"], CFG.TARGET: oof_preds}).to_csv("oof_lgbm.csv", index=False)
print("  Successfully compiled local cross-validation data into 'oof_lgbm.csv'")

# Generate primary leaderboard target file
subm[CFG.TARGET] = test_preds
subm.to_csv("submission.csv", index=False)
print("  Successfully generated ensemble predictions inside 'submission.csv'!")
print("\nExecution complete. Your submission file is ready for submission.")
