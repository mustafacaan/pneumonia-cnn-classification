"""Builds the limited, balanced subset used in the notebook.

Takes the Kaggle "Chest X-ray Pneumonia" dataset, keeps one image per patient, picks 150 Normal and
150 Pneumonia patients and splits them 70/15/15 into train/val/test. Because every patient has only one
image, no patient can appear in two splits. The images are copied to data_subset/ and the list is saved
to data_subset/subset.csv.

Usage:  python prepare_subset.py [path_to_folder_with_chest_xray]
(without a path the dataset is downloaded with kagglehub)
"""
import os
import re
import sys
import shutil
import pandas as pd

SEED = 42
N_PER_CLASS = 150
OUT_DIR = "data_subset"


def patient_id(fname):
    # person1_bacteria_1.jpeg -> person1, IM-0115-0001.jpeg -> IM-0115, NORMAL2-IM-1427-0001.jpeg -> NORMAL2-IM-1427
    if fname.startswith("person"):
        return fname.split("_")[0]
    return re.sub(r"-\d+\.(jpeg|jpg|png)$", "", fname, flags=re.I)


def list_images(root):
    rows = []
    for split in ["train", "val", "test"]:
        for cls in ["NORMAL", "PNEUMONIA"]:
            folder = os.path.join(root, "chest_xray", split, cls)
            for f in sorted(os.listdir(folder)):  # sorted, so the result is the same on every OS
                if f.lower().endswith((".jpeg", ".jpg", ".png")):
                    rows.append({"orig_path": f"chest_xray/{split}/{cls}/{f}", "file": f,
                                 "label": int(cls == "PNEUMONIA")})
    return pd.DataFrame(rows)


def select_subset(df_all):
    df_all = df_all.copy()
    df_all["patient"] = df_all["file"].apply(patient_id)
    one_per_patient = df_all.groupby("patient", group_keys=False).sample(n=1, random_state=SEED)
    subset = (one_per_patient.groupby("label", group_keys=False)
              .sample(n=N_PER_CLASS, random_state=SEED)
              .reset_index(drop=True))

    parts = []
    for label, d in subset.groupby("label"):
        d = d.sample(frac=1, random_state=SEED).copy()
        n = len(d)
        n_train, n_val = round(0.70 * n), round(0.15 * n)
        d["split"] = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
        parts.append(d)
    subset = pd.concat(parts).reset_index(drop=True)
    subset["class"] = subset["label"].map({0: "NORMAL", 1: "PNEUMONIA"})
    subset["path"] = subset.apply(lambda r: f"{r['split']}/{r['class']}/{r['file']}", axis=1)
    assert subset.groupby("patient")["split"].nunique().max() == 1
    return subset


if __name__ == "__main__":
    if len(sys.argv) > 1:
        root = sys.argv[1]
    else:
        import kagglehub
        root = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")

    df_all = list_images(root)
    print("All images in the dataset:", len(df_all))
    subset = select_subset(df_all)
    for _, r in subset.iterrows():
        dst = os.path.join(OUT_DIR, r["path"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(os.path.join(root, r["orig_path"]), dst)
    subset[["path", "file", "patient", "label", "class", "split", "orig_path"]].to_csv(
        os.path.join(OUT_DIR, "subset.csv"), index=False)
    print(pd.crosstab(subset["split"], subset["class"], margins=True))
