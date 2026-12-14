"""Simple, transparent manual model for Kepler classification - iteratively tuned."""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, classification_report

ROOT = Path("/Users/sriramvanga/Documents/cosmothon")

# ============================================================
# SIMPLE THRESHOLD-BASED RULES - EASY TO TUNE BY HAND
# ============================================================

def classify_quarter(row):
    """Classify a single quarter using simple if-elif rules."""
    bls_snr = row['bls_snr']
    bls_duty = row['bls_duty_cycle']
    bls_depth = row['bls_log_depth']
    ingress = row['ingress_frac']
    ls_pow = row['ls_power']
    ls_pmode = row['ls_power_pmode']
    ls_gmode = row['ls_power_gmode']
    smooth = row['smoothness']
    harm = row['bls_harmonic_dll']
    odd_even = row['odd_even']
    sec = row['secondary']
    kurt = row['kurtosis']
    skew = row['skew']
    ls_period = row['ls_log_period']
    log_rms = row['log_rms']
    
    # --- GAMMA DOR: check FIRST - strong g-mode, high harmonic ---
    if (ls_gmode > 0.15 and harm > 4.0 and bls_duty > 0.15):
        return "gamma_dor"
    
    # --- DELTA SCUTI: strong p-mode, high duty cycle, very smooth ---
    if (ls_pmode > 0.05 and smooth > 0.55 and bls_duty > 0.15 and bls_depth < -2.5):
        return "delta_scuti"
    
    # --- PLANET: distinct transit signature ---
    # Add discriminators vs rotation (low smooth, high odd_even) and EB (high secondary, low smooth)
    if (bls_depth < -2.0 and bls_snr > 8 and ingress > 0.05 and ls_pow < 0.6):
        if bls_duty < 0.08 or (bls_snr > 30 and bls_duty < 0.15):
            # Planet: smoother, lower odd_even/secondary
            if smooth > 0.15 and sec < 0.3 and odd_even < 1.5:
                # Reject if BLS period is near LS period/2 (rotation harmonic)
                bls_per = row['bls_log_period']
                if abs(bls_per - ls_period/2) > 0.1:
                    return "planet"
    
    # --- ECLIPSING BINARY: high S/N, not too shallow ---
    if (bls_snr > 15 and bls_depth > -3.0):
        if harm < 3.0 and not (smooth > 0.55 and bls_duty > 0.15):
            if bls_duty > 0.015 or bls_snr > 50:
                return "eclipsing_binary"
    
    # --- ROTATION: periodogram signal, low BLS S/N ---
    # Catch rotation with moderate BLS S/N too
    if (ls_pow > 0.25 and bls_snr < 15 and smooth < 0.6 and 
        ls_period > 0.3 and ls_period < 1.5):
        return "rotation"
    
    # --- QUIET: no signal anywhere ---
    return "quiet"


def star_vote(quarter_preds):
    """Majority vote across quarters."""
    return quarter_preds.mode()[0] if len(quarter_preds) > 0 else "quiet"


def evaluate(verbose=False):
    df = pd.read_csv(ROOT / "data" / "features_q_863b6950.csv")
    lab = pd.read_csv(ROOT / "data" / "labels.csv")
    df = df.merge(lab[["kic","label"]], on="kic")
    
    # Same split as train.py
    stars = df.drop_duplicates("kic")[["kic","label"]]
    stars = stars[stars.label != "candidate"]
    tr, te = train_test_split(stars, test_size=0.25, stratify=stars.label, random_state=42)
    
    test_df = df[df.kic.isin(te.kic)].copy()
    
    # Quarter-level predictions
    test_df["pred"] = test_df.apply(classify_quarter, axis=1)
    
    # Star-level by voting
    star_pred = test_df.groupby("kic")["pred"].apply(star_vote).reset_index()
    star_true = test_df.groupby("kic")["label"].first().reset_index()
    merged = star_pred.merge(star_true, on="kic")
    merged.columns = ["kic", "pred", "label"]
    
    acc = accuracy_score(merged.label, merged.pred)
    bal = balanced_accuracy_score(merged.label, merged.pred)
    
    if verbose:
        print(f"Accuracy: {acc:.4f}")
        print(f"Balanced Accuracy: {bal:.4f}")
        print("\nConfusion Matrix:")
        CLASSES = ["planet", "eclipsing_binary", "delta_scuti", "gamma_dor", "rotation", "quiet"]
        cm = confusion_matrix(merged.label, merged.pred, labels=CLASSES)
        print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))
        print("\nClassification Report:")
        print(classification_report(merged.label, merged.pred, labels=CLASSES, digits=3))
        
        # Per-class quarter accuracy
        q_acc = test_df.groupby("label")["pred"].apply(lambda x: (x == x.name).mean())
        print("\nQuarter-level per-class accuracy:")
        print(q_acc)
    
    return merged, acc, bal


if __name__ == "__main__":
    merged, acc, bal = evaluate(verbose=True)