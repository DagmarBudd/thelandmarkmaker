# Logs of the final run (set `expert_n30`, 10–12 Nov 2026)

Small text records of the final run. The landmark files (`.tps`), the per-valve outline files and the crops are in the Zenodo data. Paths inside the files refer to the original Google Drive layout (`/content/drive/MyDrive/thelandmarkmaker_project/`).

## Set and run

| File | Written by | Content |
|---|---|---|
| `run_meta.json` | every step | origin of the set (`source_dir` = expert selection of part 1, 30 valves per sample, crop model `r5_v3`), SHA1 of `selection.csv` and of the frozen `input_manifest.csv`, blinding seeds, and for every step its time, parameters, code version (hash of `code/`) and software (Python, torch, Ultralytics, SAM checkpoint and its SHA1, GPU) |
| `_main/blind_codes.csv` | 00 | blinding code (V001–V240) ↔ valve id, sample and crop |
| `_main/valves_master.csv` | MAIN | state of every valve in every step, maximal CW–CCW distance of the internal points, exclusions |

## Steps

| File | Written by | Content |
|---|---|---|
| `steps/01_outline_auto_manifest.csv` | 01 | automatic outline of every valve: method (SAM), QC flags, deviation of the automatic apex from the apex click (px), solidity, aspect, area fraction, EFD deviation, parameter hash |
| `steps/02_outline_manifest.csv` | 02 | result of the manual outline check: automatic status (`ok` / `review`) and flags, final status (`accepted` / `corrected` / `excluded`) |
| `_main/outline_log.csv` | 02 | every decision of the outline check: time, id, status, reason, apex deviation (px) |
| `steps/03_internal_cw_manifest.csv`, `steps/03_internal_ccw_manifest.csv` | 03 | status of every valve in the CW and CCW session and the time of saving (`saved_at`); the points themselves are in the Zenodo data |
| `_main/internal_log.csv` | 03, 04 | every save of the internal points: time, id, orientation, action, number of scheme problems, `forced` (override) |
| `steps/04_verified_cw_manifest.csv`, `steps/04_verified_ccw_manifest.csv` | 04 | every valve after the Fixator: maximal CW–CCW deviation (px), zone (green ≤ 6 px, orange ≤ 15 px, red), number of changed points |
| `_main/fixator_log.csv` | 04 | every point of every Fixator save: old and new position, shift (px), `unchanged` / `fixed` |

## Measurement error and export

| File | Written by | Content |
|---|---|---|
| `me/me_summary.csv` | 05 | measurement error (ME %, ICC, mean CW–CCW distance) of the raw, `gross_only` and `verified` data |
| `me/me_by_locality.csv`, `me/me_by_landmark.csv` | 05 | the same per sample and per internal landmark |
| `me/corrections.csv`, `me/corrections_by_valve.csv` | 05 | Fixator corrections used in `gross_only` (> 6 px) |
| `export/specimens.csv` | 06 | one row per valve in the order of `mean.tps` (id, sample, crop, raphe side, selection type, centroid size, maximal CW–CCW distance, length and width in px and µm) |
| `export/README.txt`, `export/load_in_R.R` | 06 | description of the export and the R snippet that loads it |
| `scheme/scheme.json`, `scheme/pairs.csv`, `scheme/sliders.csv`, `scheme/sliders_tpsrelw.nts` | 06 | point scheme, symmetry pairs, outline curve (also in tpsRelw format) |

## Outline replicate (input of R step 6)

| File | Written by | Content |
|---|---|---|
| `outline_replicate/run_meta.json` | R1–R3 | parameters, code version and software of the replicate steps R1–R3 |
| `outline_replicate/01_outline_auto_manifest.csv`, `02_outline_manifest.csv` | R1, R2 | automatic and checked replicate outline of every valve |
| `outline_replicate/outline_log.csv` | R2 | every decision of the replicate outline check |
| `outline_replicate/outline_replicate_qc.csv` | R3 | distance of the replicate outline from the original one (mean and max in px and µm, apices) |
