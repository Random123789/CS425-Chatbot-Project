#!/usr/bin/env python3
import re
import unicodedata
import numpy as np
from datasets import load_dataset, concatenate_datasets, Audio

# -----------------------------
# Text cleaning
# -----------------------------
PII_RE = re.compile(r"[\w\.-]+@[\w\.-]+|\+?\d[\d\s\-]{7,}\d")

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = PII_RE.sub("[REDACTED]", text)
    return text.lower()

# -----------------------------
# Audio quality check
# -----------------------------
def check_audio_quality(audio_array, sr, min_dur=0.5, max_dur=30):
    duration = len(audio_array) / sr
    if duration < min_dur or duration > max_dur:
        return False
    energy = np.mean(audio_array ** 2)
    if energy < 1e-6:
        return False
    return True

# -----------------------------
# Preprocess
# -----------------------------
def preprocess(example, text_field="transcript", audio_field="path"):
    text = clean_text(example.get(text_field, ""))
    if not text.split():
        return {"text": None, "audio": None}

    # audio is already decoded by TorchCodec
    audio = example[audio_field]
    arr, sr = audio["array"], audio["sampling_rate"]

    if not check_audio_quality(arr, sr):
        return {"text": None, "audio": None}

    return {"text": text, "audio": audio}

# -----------------------------
# Clean dataset
# -----------------------------
def clean_dataset(dataset_name, split, text_field, audio_field, output_dir):
    print(f"Loading {dataset_name} [{split}]...")
    ds = load_dataset(dataset_name, split=split)

    # Decode audio immediately
    ds = ds.cast_column(audio_field, Audio(sampling_rate=16000))
    ds = ds.with_format("numpy")

    # Clean rows
    ds = ds.map(lambda ex: preprocess(ex, text_field, audio_field))
    ds = ds.filter(lambda x: x["text"] is not None and x["audio"] is not None)

    # Flatten into plain columns
    ds = ds.map(
        lambda ex: {
            "text": ex["text"],
            "array": ex[audio_field]["array"],
            "sampling_rate": ex[audio_field]["sampling_rate"],
        },
        remove_columns=[audio_field],
    )

    save_path = f"{output_dir}/{dataset_name.replace('/', '_')}_{split}"
    ds.save_to_disk(save_path)
    print(f"Saved cleaned dataset to {save_path}, size = {len(ds)}")
    return ds

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    output_dir = "./cleaned"

    ds1 = clean_dataset(
        "meoconxinhxan/trump-speech-dataset-tts",
        split="train",
        text_field="transcript",
        audio_field="path",
        output_dir=output_dir
    )

    ds2 = clean_dataset(
        "jazza234234/trump-dataset",
        split="train",
        text_field="text",
        audio_field="audio",
        output_dir=output_dir
    )

    merged = concatenate_datasets([ds1, ds2])
    merged.save_to_disk(f"{output_dir}/merged_train")
    print(f"Merged dataset saved to {output_dir}/merged_train, size = {len(merged)}")
