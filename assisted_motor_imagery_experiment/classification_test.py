import csv
import os
import threading
import time
from collections import deque

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from modules.band_extractor import TrialExtractor
from modules.bp_trainer import BPTrainer
from modules.config import *
from modules.csv_stream_writer import CSVStreamWriter


DO_EXTRACTION = False
DO_TRAIN = False
DO_EVAL = True
DO_RANDOM_UNDERSAMPLING = False
UNDERSAMPLING_TARGET = None  # None uses the smallest training-class count

CSV_FILE = os.path.join(RAW_DATA_DIR, "sorted_Sara5and6_2_11_22_26.csv")
OUTPUT_DATA = os.path.join(PROCESSED_DATA_DIR, "extracted_sorted_Sara5&6actual1_11_22_26.csv")
MODEL_PATH = os.path.join(PROCESSED_DATA_DIR, "bp_model5and6.joblib")

def build_header(channel_idxs=None):
    columns = ["timestamp"]
    for channel_idx in (channel_idxs or BAND_CHANNELS):
        channel_name = f"CH{channel_idx + 1}"
        columns.extend([f"{channel_name}_mu", f"{channel_name}_beta"])
    columns.append("label")
    return columns


CSV_COLUMNS = build_header(BAND_CHANNELS)
INPUT_BUFFER_CAPACITY = 4096


def preview_csv(path, max_rows=10):
    if not os.path.exists(path):
        print(f"CSV preview unavailable: {path} does not exist")
        return
    with open(path, newline='') as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            print(f"CSV is empty: {path}")
            return
        print(f"Header: {header}")
        for idx, row in enumerate(reader, start=1):
            print(f"Row {idx}: {row[:10]}")
            if idx >= max_rows:
                break


def build_trial_row(row):
    """CSV rows are timestamp, ch1..ch8, marker; TrialExtractor expects the marker last."""
    try:
        ts = float(row[0])
    except (TypeError, ValueError, IndexError):
        return None

    channels = []
    for idx in range(1, 1 + NUM_CHANNELS):
        try:
            channels.append(float(row[idx]))
        except (TypeError, ValueError, IndexError):
            channels.append(0.0)

    marker = row[1 + NUM_CHANNELS] if len(row) > 1 + NUM_CHANNELS else ""
    return [ts] + channels + [marker]


def _drain_extractor_output(extractor, output_queue):
    while True:
        try:
            output_queue.append(extractor.extracted_bands.popleft())
        except IndexError:
            return


def read_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    if 'label' not in df.columns:
        raise ValueError(f"Dataset {path} is missing the 'label' column")
    return df


def prepare_dataset():
    if DO_EXTRACTION:
        if not os.path.exists(CSV_FILE):
            raise FileNotFoundError(
                f"Input CSV not found: {CSV_FILE}. Put the CSV in the raw data folder or set CSV_FILE to the correct file."
            )

        preview_csv(CSV_FILE)

        inp = deque()
        stop_event = threading.Event()
        extractor = TrialExtractor(inp, stop_event, channel_idxs=BAND_CHANNELS)
        extractor.start()

        output_queue = deque()
        writer = CSVStreamWriter(output_queue, OUTPUT_DATA, header=CSV_COLUMNS, stop_event=stop_event)
        writer.start()

        try:
            with open(CSV_FILE, newline='') as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    trial_row = build_trial_row(row)
                    if trial_row is not None:
                        while len(inp) >= INPUT_BUFFER_CAPACITY:
                            if not extractor.is_alive():
                                raise RuntimeError(
                                    "TrialExtractor stopped before all input rows were queued"
                                )
                            _drain_extractor_output(extractor, output_queue)
                            time.sleep(0.01)
                        inp.append(trial_row)
                        _drain_extractor_output(extractor, output_queue)

            while inp:
                if not extractor.is_alive():
                    raise RuntimeError(
                        "TrialExtractor stopped before all input rows were processed"
                    )
                _drain_extractor_output(extractor, output_queue)
                time.sleep(0.01)

            # Signal end-of-input before waiting. The extractor will drain complete
            # windows already in its buffer, then stop.
            stop_event.set()

            while extractor.is_alive() or extractor.extracted_bands:
                _drain_extractor_output(extractor, output_queue)
                if not extractor.is_alive() and not extractor.extracted_bands:
                    break
                time.sleep(0.01)

            extractor.join(timeout=5.0)
            while output_queue:
                time.sleep(0.01)
            writer.join(timeout=5.0)

        finally:
            stop_event.set()
            extractor.join(timeout=5.0)
            writer.join(timeout=5.0)

        if not os.path.exists(OUTPUT_DATA):
            raise ValueError(
                "TrialExtractor produced no rows. This usually means the CSV is missing, empty, header-only, or the marker/row format does not match the expected [timestamp, ch1..ch8, marker] layout."
            )

        df = pd.read_csv(OUTPUT_DATA)
        if df.empty:
            raise ValueError(f"Dataset {OUTPUT_DATA} is empty")
        print(f"Wrote dataset to {OUTPUT_DATA}")
        return df

    df = read_dataset(OUTPUT_DATA)
    if df.empty:
        raise ValueError(f"Dataset {OUTPUT_DATA} is empty")
    print(f"Loaded dataset from {OUTPUT_DATA}")
    return df


def main():
    df = prepare_dataset()

    if DO_EVAL and not DO_TRAIN:
        #Evaluate on the entire OUTPUT_DATA file with the trained model
        label_col = 'label'
        feature_cols = [col for col in df.columns if col not in {'timestamp', label_col}]
        X_test = df[feature_cols]
        y_test = df[label_col].astype(int).to_numpy().reshape(-1)
        allowed = {0, 1, 2, 3}
        bad = sorted({int(v) for v in np.unique(y_test) if int(v) not in allowed})
        if bad:
            raise ValueError(f"Training labels must be one integer label per trial in {{0,1,2,3}}; found invalid labels {bad}")

    if DO_TRAIN:
        label_col = 'label'
        feature_cols = [col for col in df.columns if col not in {'timestamp', label_col}]
        X = df[feature_cols]
        y = df[label_col].astype(int).to_numpy().reshape(-1)
        if y.ndim != 1:
            y = y.ravel()
        allowed = {0, 1, 2, 3}
        bad = sorted({int(v) for v in np.unique(y) if int(v) not in allowed})
        if bad:
            raise ValueError(f"Training labels must be one integer label per trial in {{0,1,2,3}}; found invalid labels {bad}")

        if not DO_EVAL:
            X_train = X.to_numpy()
            y_train = y
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X.to_numpy(),
                y,
                test_size=0.2,
                random_state=42,
                stratify=y,
            )

        trainer = BPTrainer(MODEL_PATH)
        for features, label in zip(X_train.tolist(), y_train.tolist()):
            trainer.add_data(features, int(label))

        trainer.train(
            test_size=0,
            random_state=42,
            undersample=DO_RANDOM_UNDERSAMPLING,
            undersample_target=UNDERSAMPLING_TARGET,
        )
        trainer.save_model()
        print(f"Trained model saved to {MODEL_PATH}")

    if DO_EVAL:
        try:
            model = trainer.model
        except:
            trainer = BPTrainer(MODEL_PATH)
            trainer.load_model()
            #Print trainer.modelpath and type of trainer.model
            print(f"Loaded model from {trainer.model_path}, type: {type(trainer.model)}")
            model = trainer.model
        y_pred = model.predict(X_test)
        accuracy = trainer.evaluate(X_test, y_test)
        print(f"\nTest Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        labels = sorted(allowed)
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        print(cm)

        log_cm = np.log1p(cm)

        plt.figure(figsize=(8, 6))
        plt.imshow(log_cm, interpolation='nearest', cmap=plt.colormaps.get_cmap('Blues'))
        plt.colorbar()
        tick_marks = np.arange(len(labels))
        plt.xticks(tick_marks, [str(label) for label in labels])
        plt.yticks(tick_marks, [str(label) for label in labels])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300)
        plt.close()
        print("\nConfusion matrix saved as 'confusion_matrix.png'")


if __name__ == "__main__":
    main()