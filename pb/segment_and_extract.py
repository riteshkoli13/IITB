# segment_and_extract.py
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.signal import welch, find_peaks
import math
import pickle

BASE = Path(r"D:\IIT internship\STData\STData")
OUT_FEATURES = Path("trial_features.csv")   # final features
participants = range(1,39)

# EEG band list
BANDS = {"delta": (1,4), "theta":(4,8), "alpha":(8,13), "beta":(13,30), "gamma":(30,50)}

def compute_basic_stats(arr):
    return {
        "mean": np.nanmean(arr),
        "std": np.nanstd(arr),
        "min": np.nanmin(arr),
        "max": np.nanmax(arr),
        "median": np.nanmedian(arr),
        "skew": float(pd.Series(arr).skew()),
        "kurt": float(pd.Series(arr).kurt())
    }

def estimate_fs_from_timestamp_series(ts_series):
    # ts_series: pandas datetime or numeric seconds
    # return fs in Hz or None
    try:
        diffs = np.diff(pd.to_datetime(ts_series).astype('int64')/1e9)
        med = np.median(diffs)
        if med>0:
            return round(1.0/med)
    except Exception:
        pass
    # fallback None
    return None

def bandpower_from_signal(x, fs):
    # x 1D numpy, fs sampling rate
    f, Pxx = welch(x, fs=fs, nperseg=min(len(x), int(fs*2)))
    band_powers = {}
    for name,(lo,hi) in BANDS.items():
        idx = np.logical_and(f>=lo, f<=hi)
        band_powers[f"{name}_band"] = np.trapz(Pxx[idx], f[idx]) if idx.any() else np.nan
    return band_powers

def extract_features_for_trial(eeg_df, eye_df, gsr_df, tiva_df, trial_start, trial_end, eeg_fs_guess=250):
    # trial_start,trial_end are pandas.Timestamp (absolute)
    feat = {}
    # --- TIVA (facial) features ---
    if tiva_df is not None:
        # ensure Timestamp parsed
        if 'Timestamp' in tiva_df.columns:
            tiva_df['abs_time'] = pd.to_datetime(tiva_df['Timestamp'], errors='coerce')
            seg = tiva_df[(tiva_df['abs_time'] >= trial_start) & (tiva_df['abs_time'] <= trial_end)]
        elif 'UnixTime' in tiva_df.columns:
            tiva_df['abs_time'] = pd.to_datetime(tiva_df['UnixTime'], unit='s', errors='coerce')
            seg = tiva_df[(tiva_df['abs_time'] >= trial_start) & (tiva_df['abs_time'] <= trial_end)]
        else:
            seg = tiva_df  # fallback
        # emotion columns known list
        emotion_cols = [c for c in seg.columns if c.strip().lower() in 
                        ['anger','contempt','disgust','fear','joy','sadness','surprise','engagement','valence','neutral','attention','confusion']]
        for c in emotion_cols:
            s = seg[c].astype(float).dropna().values
            if len(s)>0:
                st = compute_basic_stats(s)
                feat[f"tiva_{c}_mean"] = st['mean']
                feat[f"tiva_{c}_std"] = st['std']
            else:
                feat[f"tiva_{c}_mean"] = np.nan
                feat[f"tiva_{c}_std"] = np.nan
        # head pose stats
        for c in ['Pitch','Yaw','Roll']:
            if c in seg.columns:
                s=seg[c].dropna().values
                feat[f"tiva_{c}_mean"] = np.nanmean(s) if len(s)>0 else np.nan
    else:
        # fill nan keys if needed
        pass

    # --- EYE features ---
    if eye_df is not None:
        # try to find timestamp column
        tscol = None
        for cand in ['Timestamp', 'timestamp','Time','time','SampleTime','SampleNumber']:
            if cand in eye_df.columns:
                tscol=cand; break
        if tscol:
            eye_df['abs_time'] = pd.to_datetime(eye_df[tscol], errors='coerce')
            seg = eye_df[(eye_df['abs_time']>=trial_start) & (eye_df['abs_time']<=trial_end)]
        else:
            seg = eye_df
        # possible columns: Pupil, PupilLeft / PupilRight, FixationDuration, Saccade
        # generic stats for numeric columns
        numcols = seg.select_dtypes(include=[float,int]).columns.tolist()
        numcols = [c for c in numcols if c.lower() not in ['row','sample','unix','timestamp']]
        for c in numcols:
            arr = seg[c].dropna().values
            if len(arr)>0:
                st = compute_basic_stats(arr)
                feat[f"eye_{c}_mean"] = st['mean']
                feat[f"eye_{c}_std"] = st['std']

    # --- GSR features ---
    if gsr_df is not None:
        tscol=None
        for cand in ['Timestamp','timestamp','Time','time','SampleNumber']:
            if cand in gsr_df.columns:
                tscol=cand; break
        if tscol:
            gsr_df['abs_time'] = pd.to_datetime(gsr_df[tscol], errors='coerce')
            seg = gsr_df[(gsr_df['abs_time']>=trial_start) & (gsr_df['abs_time']<=trial_end)]
        else:
            seg = gsr_df
        # choose numeric columns (conductance)
        numcols = seg.select_dtypes(include=[float,int]).columns.tolist()
        numcols = [c for c in numcols if c.lower() not in ['row','sample','unix','timestamp']]
        for c in numcols:
            arr = seg[c].dropna().values
            if len(arr)>0:
                st=compute_basic_stats(arr)
                feat[f"gsr_{c}_mean"]=st['mean']
                feat[f"gsr_{c}_std"]=st['std']
                # peaks
                try:
                    peaks,_ = find_peaks(arr, height=None, distance=10)
                    feat[f"gsr_{c}_peaks_count"] = len(peaks)
                except Exception:
                    feat[f"gsr_{c}_peaks_count"] = np.nan

    # --- EEG features (per channel if many columns) ---
    if eeg_df is not None:
        # try timestamps
        tscol=None
        for cand in ['Timestamp','timestamp','Time','time','SampleNumber','Sample']:
            if cand in eeg_df.columns:
                tscol=cand; break
        if tscol and eeg_df[tscol].dtype == object:
            eeg_df['abs_time'] = pd.to_datetime(eeg_df[tscol], errors='coerce')
        elif tscol:
            # numeric times, assume ms since start, convert later using baseline
            eeg_df['abs_time'] = pd.to_datetime(eeg_df[tscol], unit='ms', errors='coerce')
        # find columns that look like channels (exclude timestamps and meta)
        exclude = set([tscol,'abs_time','Row','UnixTime','SampleNumber','Timestamp'])
        chan_cols = [c for c in eeg_df.columns if c not in exclude and np.issubdtype(eeg_df[c].dtype, np.number)]
        if 'abs_time' in eeg_df.columns and eeg_df['abs_time'].notna().sum()>10:
            seg = eeg_df[(eeg_df['abs_time']>=trial_start) & (eeg_df['abs_time']<=trial_end)]
            # estimate fs from abs_time if possible
            fs = estimate_fs_from_timestamp_series(seg['abs_time']) or eeg_fs_guess
        else:
            # fallback: use all rows and assume fs guess
            seg = eeg_df
            fs = eeg_fs_guess
        for ch in chan_cols:
            arr = seg[ch].dropna().values
            if len(arr)>5:
                st = compute_basic_stats(arr)
                feat[f"eeg_{ch}_mean"] = st['mean']
                feat[f"eeg_{ch}_std"] = st['std']
                # bandpower
                try:
                    bp = bandpower_from_signal(arr, fs)
                    for k,v in bp.items():
                        feat[f"eeg_{ch}_{k}"] = v
                except Exception:
                    # skip PSD if too short
                    pass
            else:
                feat[f"eeg_{ch}_mean"] = np.nan
                feat[f"eeg_{ch}_std"] = np.nan

    return feat

# ---- main loop ----
all_rows = []
for pid in participants:
    folder = BASE / str(pid)
    print("Participant", pid)
    # load dataframes
    def load_csv(name):
        p = folder / f"{pid}_{name}.csv"
        return pd.read_csv(p) if p.exists() else None
    def load_xlsx(name):
        p = folder / f"{pid}_{name}.xlsx"
        return pd.read_excel(p, engine="openpyxl") if p.exists() else None

    events = load_csv("externalEvents")
    eeg = load_csv("EEG")
    eye = load_csv("EYE")
    gsr = load_csv("GSR")
    tiva = load_csv("TIVA")
    if tiva is None:
     tiva = load_xlsx("DLOT")


    # determine absolute experiment start time: prefer TIVA Timestamp or UnixTime
    start_time = None
    if tiva is not None:
        if 'Timestamp' in tiva.columns:
            try:
                start_time = pd.to_datetime(tiva['Timestamp'].dropna().iloc[0])
            except Exception:
                pass
        if start_time is None and 'UnixTime' in tiva.columns:
            start_time = pd.to_datetime(tiva['UnixTime'].dropna().iloc[0], unit='s', errors='coerce')
    # fallback: try eeg/eye timestamps
    for src in (eeg, eye, gsr):
        if start_time is not None:
            break
        if src is None: continue
        for candcol in ['Timestamp','timestamp','Time','time','SampleNumber']:
            if candcol in src.columns:
                try:
                    start_time = pd.to_datetime(src[candcol].dropna().iloc[0])
                    break
                except Exception:
                    continue

    if start_time is None:
        # fall back to epoch 1970 (NOT ideal)
        start_time = pd.to_datetime(0, unit='s')

    # prepare events intervals
    if events is None:
        print("  no externalEvents for participant", pid, " — skipping segmentation")
        continue

    # events timestamp is in ms from start (assumption)
    events['evt_abs'] = start_time + pd.to_timedelta(events['Timestamp'].astype(float), unit='ms')

    # find pairs of StartSlide -> EndSlide
    starts = events[events['SlideEvent']=='StartSlide'].copy()
    ends   = events[events['SlideEvent']=='EndSlide'].copy()
    # align starts and ends by order (simple heuristic)
    minlen = min(len(starts), len(ends))
    starts = starts.iloc[:minlen]
    ends   = ends.iloc[:minlen]

    for idx in range(minlen):
        srow = starts.iloc[idx]
        erow = ends.iloc[idx]
        tstart = srow['evt_abs']
        tend = erow['evt_abs']
        # optionally read stimulus name or index
        stim_name = srow.get('SourceStimuliName', f"slide_{idx}")
        # extract features for this trial
        feat = extract_features_for_trial(eeg, eye, gsr, tiva, tstart, tend)
        feat['participant'] = pid
        feat['trial_index'] = idx
        feat['trial_start'] = tstart
        feat['trial_end'] = tend
        # try to attach label if available in events row (or elsewhere)
        # look into srow['Data'] or events rows between start and end for response
        response_vals = events[(events['evt_abs']>=tstart) & (events['evt_abs']<=tend)]['Data'].dropna().unique()
        feat['event_data_values'] = ";".join([str(x) for x in response_vals[:10]])
        # placeholder label (we'll map if we find label col later)
        feat['label'] = np.nan
        all_rows.append(feat)

# save features to CSV
df_out = pd.DataFrame(all_rows)
df_out.to_csv(OUT_FEATURES, index=False)
print("Saved trial features to", OUT_FEATURES)




import pandas as pd

df = pd.read_csv("trial_features.csv")
print("Shape:", df.shape)
print(df.head())
print(df.isna().sum())
