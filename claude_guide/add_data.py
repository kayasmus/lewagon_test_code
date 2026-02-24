"""
Add New Training Data
======================
Extracts angles from new videos and appends them to the existing angles.csv.
Run this whenever you have new training videos to add.

Usage:
    python add_data.py --video_dir /path/to/your/videos --csv angles.csv

The video_dir should contain subfolders named after exercises:
    video_dir/
    ├── squat/
    │   ├── video1.mp4
    │   └── video2.mp4
    └── lateral raise/
        ├── video1.mp4
        └── video2.mp4

Author: You (guided by Claude)
"""

import pandas as pd
from pathlib import Path
from extract_landmarks import process_directory

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — edit these before running
# ══════════════════════════════════════════════════════════════════════════════

VIDEO_DIR  = "/Users/mauriceengel/code/saintlouisleetokyowest-bot/ai_form/test_models/Processed_rep_videas _Ideal"
EXISTING_CSV = "angles.csv"
TEMP_CSV     = "new_angles_temp.csv"
FRAME_SKIP   = 3  # Process every Nth frame — lower = more data but slower

# ══════════════════════════════════════════════════════════════════════════════
# EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

print("="*60)
print("STEP 1: Extracting angles from new videos...")
print("="*60)

new_df = process_directory(
    video_dir=VIDEO_DIR,
    output_csv=TEMP_CSV,
    frame_skip=FRAME_SKIP
)

if new_df is None or len(new_df) == 0:
    print("\n[ERROR] No data extracted. Check your VIDEO_DIR path and folder structure.")
    exit(1)

# ══════════════════════════════════════════════════════════════════════════════
# APPEND TO EXISTING CSV
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("STEP 2: Appending to existing dataset...")
print("="*60)

existing_path = Path(EXISTING_CSV)

if existing_path.exists():
    old_df   = pd.read_csv(EXISTING_CSV)
    combined = pd.concat([old_df, new_df], ignore_index=True)
    print(f"\n  Existing rows : {len(old_df)}")
    print(f"  New rows      : {len(new_df)}")
    print(f"  Combined total: {len(combined)}")
else:
    combined = new_df
    print(f"\n  No existing CSV found — creating new one with {len(new_df)} rows")

combined.to_csv(EXISTING_CSV, index=False)
print(f"\n  Saved to: {EXISTING_CSV}")

# ══════════════════════════════════════════════════════════════════════════════
# CLEANUP
# ══════════════════════════════════════════════════════════════════════════════

Path(TEMP_CSV).unlink(missing_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("SUMMARY BY EXERCISE")
print("="*60)
for ex in combined["exercise"].unique():
    sub = combined[combined["exercise"] == ex]
    print(f"\n  {ex}:")
    print(f"    Total frames: {len(sub)}")
    print(f"    Videos      : {sub['video'].nunique()}")

print("\n✅ Done! Now retrain your models by running: python train_autoencoder.py")
