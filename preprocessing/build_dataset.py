# preprocessing/build_dataset.py

import os
import glob
import json
import pickle
import random
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import wfdb

from tqdm import tqdm


# =========================================================
# CONFIG
# =========================================================

DIABETES_SNOMED = {
    "44054006",   # Type 2 diabetes mellitus
    "73211009",   # Diabetes mellitus
    "46635009",   # Type 1 diabetes mellitus
}

SITE_NAME = "KANGNAM CENTER"


# =========================================================
# UTILS
# =========================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def random_date(start_year=2010, end_year=2020):
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)

    delta = end - start
    random_days = random.randint(0, delta.days)

    return start + timedelta(days=random_days)


def generate_glucose(diabetes_flag: int):
    if diabetes_flag == 1:
        value = np.random.normal(150, 30)
    else:
        value = np.random.normal(90, 10)

    return float(np.clip(value, 50, 400))


def generate_hba1c(diabetes_flag: int):
    if diabetes_flag == 1:
        value = np.random.normal(7.5, 1.0)
    else:
        value = np.random.normal(5.2, 0.3)

    return float(np.clip(value, 3.5, 15))


def extract_age(comments):
    for c in comments:
        c = c.lower()

        if "age" in c:
            try:
                age = int(c.split(":")[-1].strip())

                if 0 <= age <= 120:
                    return age

            except:
                return -1

    return -1


def extract_gender(comments):
    for c in comments:
        c = c.lower()

        if "sex" in c or "gender" in c:

            if "male" in c:
                return "MALE"

            elif "female" in c:
                return "FEMALE"

    return "UNKNOWN"


def extract_dx_codes(comments):
    for c in comments:
        if "dx" in c.lower():

            dx_part = c.split(":")[-1]
            dx_codes = [x.strip() for x in dx_part.split(",")]

            return dx_codes

    return []


def has_diabetes(dx_codes):
    return int(any(code in DIABETES_SNOMED for code in dx_codes))


def validate_waveform(waveform):

    if waveform.shape != (12, 5000):
        return False

    if np.isnan(waveform).any():
        return False

    if np.isinf(waveform).any():
        return False

    return True


# =========================================================
# MAIN
# =========================================================

def build_dataset(args):

    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "metadata"), exist_ok=True)

    # =====================================================
    # FIND ALL RECORDS
    # =====================================================

    hea_files = glob.glob(
        os.path.join(args.root_dir, "**", "*.hea"),
        recursive=True
    )

    hea_files = sorted(hea_files)

    if args.subset > 0:
        hea_files = hea_files[:args.subset]

    print(f"Found {len(hea_files)} records")

    # =====================================================
    # STORAGE
    # =====================================================

    dataset_rows = []
    cci_rows = []
    log_rows = []

    skipped = 0

    # =====================================================
    # PROCESS
    # =====================================================

    for hea_path in tqdm(hea_files):

        try:

            record_path = hea_path[:-4]

            pt_no = os.path.basename(record_path)

            # =============================================
            # READ WFDB
            # =============================================

            record = wfdb.rdrecord(record_path)

            waveform = record.p_signal.T.astype(np.float32)

            # =============================================
            # VALIDATE
            # =============================================

            if not validate_waveform(waveform):

                skipped += 1

                log_rows.append({
                    "PT_NO": pt_no,
                    "status": "invalid_waveform"
                })

                continue

            # =============================================
            # METADATA
            # =============================================

            comments = record.comments

            age = extract_age(comments)
            gender = extract_gender(comments)
            dx_codes = extract_dx_codes(comments)

            diabetes_flag = int(np.random.rand() < 0.15)

            glucose = generate_glucose(diabetes_flag)
            hba1c = generate_hba1c(diabetes_flag)

            ecg_date = random_date()

            if diabetes_flag == 1:
                diag_date = ecg_date + timedelta(
                    days=random.randint(0, 365)
                )

                icd10 = "E11"

            else:
                diag_date = None
                icd10 = ""

            # =============================================
            # DATASET ROW
            # =============================================

            dataset_rows.append({
                "PT_NO": pt_no,
                "waveform": waveform,
                "age": age,
                "gender": gender,
                "glucose": glucose,
                "hba1c": hba1c,
                "date": ecg_date.strftime("%Y-%m-%d"),
                "site": SITE_NAME,
                "diabetes_flag": diabetes_flag
            })

            # =============================================
            # CCI ROW
            # =============================================

            cci_rows.append({

                "PT_NO": pt_no,
                "ICD10코드": icd10,
                "첫 진단일자":
                    diag_date.strftime("%Y-%m-%d")
                    if diag_date is not None
                    else ""
            })

            # =============================================
            # LOG
            # =============================================

            log_rows.append({
                "PT_NO": pt_no,
                "status": "success"
            })

        except Exception as e:

            skipped += 1

            log_rows.append({
                "PT_NO": os.path.basename(hea_path),
                "status": str(e)
            })

    # =====================================================
    # SAVE DATASET
    # =====================================================

    dataset_df = pd.DataFrame(dataset_rows)

    diabetes_pkl_path = os.path.join(
        args.output_dir,
        "diabetes.pkl"
    )

    with open(diabetes_pkl_path, "wb") as f:
        pickle.dump(dataset_df, f)

    # =====================================================
    # SAVE CCI
    # =====================================================

    cci_df = pd.DataFrame(cci_rows)

    cci_csv_path = os.path.join(
        args.output_dir,
        "cci.csv"
    )

    cci_df.to_csv(
        cci_csv_path,
        index=False
    )

    # =====================================================
    # SAVE LOG
    # =====================================================

    log_df = pd.DataFrame(log_rows)

    log_path = os.path.join(
        args.output_dir,
        "metadata",
        "preprocessing_log.csv"
    )

    log_df.to_csv(log_path, index=False)

    # =====================================================
    # SAVE STATS
    # =====================================================

    stats = {
        "total_records": len(hea_files),
        "processed_records": len(dataset_rows),
        "skipped_records": skipped,
        "diabetes_positive": int(dataset_df["diabetes_flag"].sum()),
        "diabetes_negative": int(
            len(dataset_df) - dataset_df["diabetes_flag"].sum()
        ),
    }

    stats_path = os.path.join(
        args.output_dir,
        "metadata",
        "dataset_statistics.json"
    )

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=4)

    # =====================================================
    # SAVE DIABETES CODES
    # =====================================================

    diabetes_codes_path = os.path.join(
        args.output_dir,
        "metadata",
        "diabetes_snomed_codes.json"
    )

    with open(diabetes_codes_path, "w") as f:
        json.dump(list(DIABETES_SNOMED), f, indent=4)

    # =====================================================
    # DONE
    # =====================================================

    print("\n==============================")
    print("DONE")
    print("==============================")
    print(f"Processed: {len(dataset_rows)}")
    print(f"Skipped:   {skipped}")
    print(f"Saved:     {diabetes_pkl_path}")
    print(f"Saved:     {cci_csv_path}")


# =========================================================
# ENTRY
# =========================================================

if __name__ == "__main__":

    class Args:
        pass

    args = Args()

    # =====================================================
    # DEFAULT CONFIG
    # =====================================================

    args.root_dir = (
        "data/"
        "a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0/"
        "WFDBRecords"
    )

    args.output_dir = "data"

    # set -1 to use full dataset
    args.subset = 1000

    args.seed = 54

    # =====================================================
    # RUN
    # =====================================================

    build_dataset(args)