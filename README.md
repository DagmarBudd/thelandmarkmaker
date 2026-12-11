# The Landmark Maker: outlines and landmarks of *Pinnularia ferrophila* valves

Part 2 of the workflow of the Master's thesis **Phenotypic Plasticity of the Diatom *Pinnularia ferrophila* in Iron-Rich Mineral Springs** (Dagmar Marguerite Budd, Faculty of Science, Charles University, Prague, 2026).

| Part | Repository |
|---|---|
| 1 detection, crops, verification | [pinnularia-ferrophila-detection](https://github.com/DagmarBudd/pinnularia-ferrophila-detection) |
| 2 The Landmark Maker | **this repository** |
| 3 analyses (R, Python, PAST) and the full documentation | [pinnularia-ferrophila-analyses](https://github.com/DagmarBudd/pinnularia-ferrophila-analyses) |

Data (crops, landmark export, measurement error): Zenodo, [10.5281/zenodo.25075548](https://doi.org/10.5281/zenodo.25075548). Logs of the final run: `logs/`.

Landmarks for *Pinnularia ferrophila* valves: 68 points per valve (6 internal + 62 outline),
two click replicates (CW and CCW) for the measurement error, export for R (geomorph) and tpsRelw.
Its only input is a selection folder from part 1, [pinnularia-ferrophila-detection](https://github.com/DagmarBudd/pinnularia-ferrophila-detection) (crops + `selection.csv`).
The analyses of the export are in [pinnularia-ferrophila-analyses](https://github.com/DagmarBudd/pinnularia-ferrophila-analyses).

Files in this repository:

```
code/               lm_config, blind, checks, scheme, tps_io, manifest, outline, win_*, me, export_r, tpsrelw_sliders
notebooks/          LM_00 ... LM_06 and the two MAIN overviews, with the outputs of the final run of the set expert_n30
replicate_outline/  R1-R3 notebooks + rep.py: second outline of every valve for R step 6 (section "Outline replicate")
checks/             check_tps_export.ipynb: independent check of the exported TPS files
docs/               landmark_scheme.md
logs/               logs of the final run of the set expert_n30 (see logs/README.md)
environment/        requirements.txt
```

## Setup on Drive

```
MyDrive/thelandmarkmaker_project/
    code/          the .py modules of this folder
    notebooks/     the notebooks of this folder (open them in Colab)
    replicate_outline/   only for the outline replicate
    models/        SAM checkpoint (downloaded by notebook 01)
    input/<SET_NAME>/    made by notebook 00
    output/<SET_NAME>/   made by the notebooks
```

`SET_NAME` is set at the top of every notebook. One set = one selection (e.g. the expert
selection or one random selection). Sets never mix; a frozen set is never changed.

## Order of work

| Notebook | What | Output in `output/<SET_NAME>/` |
|---|---|---|
| `LM_00_import_input` | copy + check + freeze the set (SHA1), blind codes, `run_meta.json` | `input/<SET_NAME>/input_manifest.csv`, `_main/blind_codes.csv` |
| `LM_01_outline_auto_expert` | SAM mask -> outline -> 62 points; prompts and check from the apex clicks of the crop project | `01_outline_auto/` |
| `LM_02_outline_check_expert` | window: accept / Cut / Add / Exclude | `02_outline/` |
| `LM_03_internal_points_expert_CCW` | window: 6 internal points, `ORIENT='CW'` session, later a separate `'CCW'` session | `03_internal_cw/`, `03_internal_ccw/` |
| `LM_04_fixator_expert` | window: CW vs CCW, re-click only gross errors | `04_verified_cw/`, `04_verified_ccw/` |
| `LM_05_measurement_error_expert` | Procrustes ANOVA from the raw 03 clicks; gross-only data | `05_me/` |
| `LM_06_export_r_export` | CW order, mean of replicates, pairs, sliders, R snippet; ALL + one folder per locality, same file names | `06_export_r/<SOURCE>/ALL/`, `06_export_r/<SOURCE>/<locality>/` |
| `LM_04_CHECK_MAIN_overview_expert`, `LM_06_CHECK_MAIN_overview_expert` | state of every valve, parameters of every step, sanity check (before 05 and 06) | `_main/valves_master.csv` |

The repository contains one copy of each notebook as it was last run for the set `expert_n30`.
`LM_03` was run twice, first with `ORIENT = 'CW'` and then, in a separate session on the next day, with
`ORIENT = 'CCW'`; the stored copy shows the CCW session. The two stored runs of the MAIN overview were made after
step 04 (`LM_04_CHECK_…`) and after step 06 (`LM_06_CHECK_…`), as their names say. `LM_00` has no stored outputs; its parameters are those of the run, and its
results are `logs/run_meta.json` (`source_dir`, `selection_sha1`, `input_manifest_sha1`, blinding seeds) and
`logs/_main/blind_codes.csv`.

Sets: `expert_n30` (from `crops/verified_expert`) first, `random_seed2026_n30` (from
`crops/verified_random_seed2026_n30`) later. Each set is imported and frozen by 00 on its own.

## Outline method (notebook 01, `outline.py`)

1. **Mask:** SAM (`sam_l.pt` via ultralytics) with positive prompts at 30, 50 and 70 % of the line between
   the two apex clicks of part 1 (`USE_PRIOR = True`). If SAM fails, a classical fallback (local texture +
   Otsu) is used (`METHOD = 'auto'`). Then Gaussian smoothing and hole filling.
2. **Outline:** largest external contour, smoothed by elliptic Fourier descriptors (20 harmonics).
3. **Points:** apices = intersections of the apical (PCA) axis with the outline (no symmetrisation of the
   mask); 2 × 30 semilandmarks equally spaced by arc length on each side.
4. **QC** (sends a valve to `review`, never drops it): solidity < 0.90, bounding-box height/width outside
   1.8–13, area fraction outside 0.02–0.6, automatic apex > 15 px from the apex click (`APEX_TOL_PX`).
   The EFD deviation (`efd_maxdev`) is recorded in the manifest but is not a flag.

The outline is then checked by hand in 02 (accept / Cut / Add / Exclude), blinded and in random order.
An outline was corrected when it did not follow the edge of the valve exactly, for example when it included
the halo or debris at the edge or was jagged. There was no numeric threshold; the decision
was made by eye by one operator, for every valve regardless of the automatic QC status. In the final set
62 of 240 outlines were corrected: 37 of the 212 marked `ok` by the automatic QC and 25 of the 28 marked `review`
(`logs/steps/02_outline_manifest.csv`).
A correction is made directly in the window: *Cut* removes a part of the mask along a drawn line, *Add* adds a drawn
area, and the outline, the apices and the 62 points are then recomputed from the edited mask at once by the same
code as in 01 (`outline.mask_to_result`: smoothing, EFD with 20 harmonics, no symmetrisation). This is quick; the whole check of the
240 outlines took about one hour (first and last entry of `logs/_main/outline_log.csv`: 19:12 and 20:16 on 10 Nov 2026).

## Blinding and random order (`BLIND = True` in 02, 03, 04)

* The window shows the valves in a random order and only a code (`V137`) instead of the locality and
  the crop name; the locality filter and the `deformed` mark are hidden.
* The order is fixed by a seed derived from `SET_NAME` and the stage (02, 03 CW, 03 CCW, 04 each
  have their own order), so it is the same after a restart; seeds are in `run_meta.json`.
* `_main/blind_codes.csv` (code, id, locality, name) is made once by 00 and never changed.
* Nothing changes on disk: every save writes `<step>/<locality>/<crop name>.tps` with
  `ID=<locality>__<crop name>` at once (no saving at the end).
* 03 stores the time of every save (`saved_at`) and warns when CW and CCW are clicked on the same day.

## Checks

* 03 and 04 refuse to save internal points that break the scheme: HP/DP must be right of the apical
  axis, HL/DL left of it, HP above DP, HL above DL, raphe_top above raphe_bot, all inside the outline
  (typical cause: CW order clicked in the CCW session). *override* saves anyway; it is logged in
  `_main/internal_log.csv` and the valve is marked `forced`.
* The arrows warn once before unsaved points are discarded; an excluded valve is saved again only with
  *override* (it would be included in all steps again).
* 01 stores a hash of its parameters with every valve and stops an incremental run when they changed.
* MAIN: `checks.sanity` (read-only) before 05 and 06.

## Point order (68 points, `ORDER=internal_first`)

* CW: 1-6 = HP, raphe_top, raphe_bot, DP, DL, HL; 7 = apex_top; 8-37 = R1..R30 (right side, top to bottom);
  38 = apex_bot; 39-68 = L1..L30 (left side, bottom to top).
* CCW: 1-6 = HL, raphe_top, raphe_bot, DL, DP, HP; 7 = apex_top; 8-37 = L1..L30; 38 = apex_bot; 39-68 = R1..R30.
* TPS y = (image height - 1) - image y. `ID=<locality>__<crop name>`.
* Sliders: the outline as one closed curve, apices fixed. Pairs: HP-HL, DP-DL, R_k-L_(31-k).
* Notebook 06 reorders CCW to CW (`scheme.ccw_to_cw`); coordinates are never changed.

## Rules that keep the data honest

* CW and CCW are clicked in separate sessions; neither window shows the other replicate.
* The measurement error comes from the raw files of 03, never from the Fixator output.
* The Fixator fixes only gross errors: the fix panel starts from the current points and you drag only the wrong one; every point of a save is logged as unchanged / fixed. `gross_only` (05, 06) = raw + Fixator fixes > 6 px (smaller moves = accidental, raw click kept).
* Exclusions need a reason, are shared by all steps and are logged; files are kept.
* Every step writes its parameters and the code version (hash of `code/`) to `run_meta.json`.
* Deformed valves stay in the sets (`deformed` and `deform_types` come from `selection.csv`
  and end in `06_export_r/.../specimens.csv`).

## Calibration

`UM_PER_PX = 0.0642` (notebooks 05 and 06): stage micrometer photographed at 100x with the same camera,
155.7 px per 10 um division over 21 divisions (centre of the field 0.0645, edges ~0.063, lens distortion
about +-1.3 %). `None` keeps the data in pixels (`SCALE=1`).

## Code

`lm_config` paths, `blind` random order and codes, `checks` point check and sanity check, `scheme` point order, `tps_io` TPS files, `manifest` set bookkeeping and logs,
`outline` segmentation and outline points, `win_common` / `win_outline` / `win_internal` /
`win_fixator` the three windows, `me` measurement error, `export_r` export.

## tpsRelw
`code/tpsrelw_sliders.py` writes `sliders_tpsrelw.nts` (the same sliders as `sliders.csv`, NTSYS format as
made by tpsUtil) into the export folder; the last cell of notebook 06 runs it.

## Outline replicate (`replicate_outline/`, for R step 6)

A second, independent outline of every valve of the final export, made with **the same code** as 01 and 02.
It is compared with the original outline in the same Procrustes ANOVA as R step 5; the "error" term is then
the outline error instead of the CW/CCW error.

Differences from the original run (all in `rep.py`):

* SAM prompts at 35/50/65 % of the apical axis, shifted 6 px sideways (−, +, −); originally 30/50/70 % on the axis;
* only the 240 valves of `output/expert_n30/06_export_r/gross_only/ALL/mean.tps`;
* own blind codes, own random order (another seed), own `_main`, logs and `run_meta.json`;
* everything goes to `output/expert_n30/R_outline_replicate/`; the original outputs are not touched.

| Step | Notebook | Where | Output |
|---|---|---|---|
| 1 | `R1_outline_auto_replicate` | Colab, T4 | `R_outline_replicate/01_outline_auto/` |
| 2 | `R2_outline_check_replicate` | Colab | `R_outline_replicate/02_outline/` (check all valves; do **not** look at the original outlines, do **not** exclude) |
| 3 | `R3_prepare_R_input` | Colab | `R_outline_replicate/R_input/` (ALL + 8 samples; `cw.tps` = original outline, `ccw_as_cw.tps` = replicate, internal points identical) |
| 4 | `outline_replicate.R` | R, see [`R/README.md`](https://github.com/DagmarBudd/pinnularia-ferrophila-analyses/blob/main/R/README.md) of pinnularia-ferrophila-analyses, step 6 | `outline_error_summary.csv`, `outline_error_landmarks.csv`, `outline_error_log.txt` |

Set `ROOT`, `SET_NAME = 'expert_n30'`, `SOURCE = 'gross_only'` at the top of each notebook.

**Limitation:** SAM is very stable to shifted prompts (on 3 test valves the automatic replicate outline was
0.2 px = 0.01 µm from the final one). The replicate therefore measures mainly the variability of the manual
check and corrections (same operator, same photo), not the error of the photo itself (focus, halo).

## State of the final set `expert_n30` (export of 11–12 Nov 2026)

* 240 / 240 outlines, 0 excluded; 178 accepted without change, 62 corrected in 02.
* Fixator: 49 points in 28 valves moved > 6 px; 9 moves ≤ 6 px ignored (raw click kept).
* Digitization error (6 internal points, raw clicks of 03): ME 21.5 %, ICC 0.785, mean CW–CCW distance
  3.99 px (0.26 µm); `gross_only`: ME 11.5 %, ICC 0.885.
* Export used by R: `06_export_r/gross_only/` (ALL + 8 samples). It was checked valve by valve in tpsDig2 2.32
  (16 Nov 2026): 240 valves, 8 × 30, 68 points, `SCALE = 0.0642`, unique IDs in the same order in all files,
  outline and apices identical in CW and CCW, deflected raphe on the right in all 480 configurations.
* `deformed = 0` for all valves: only gross teratologies were flagged in part 1 and none were found; subtle
  shape deviations are what the morphometric analysis measures.
* The random set `random_seed2026_n30` is imported and frozen but **not landmarked**.

## Check of the export (`checks/check_tps_export.ipynb`)

A stand-alone notebook (only `numpy` and `pandas`, the point scheme is defined inside) that checks the exported
`cw.tps`, `ccw.tps`, `ccw_as_cw.tps`, `mean.tps` and `replicates.tps`: 68 points and one `SCALE` per valve,
unique IDs in the same order in all files, CCW → CW reordering, the mean of the replicates, the geometry of every
configuration (apex order, paired points on the correct side, raphe order, no mirrored outline), the CW–CCW distance
of the internal points, Procrustes distances to the mean shape, and that the 8 sample folders together equal `ALL`.
Result for the final export (`gross_only`, stored in the notebook): 240 valves, 29 PASS, 0 FAIL, 4 INFO.

## Export files (every `ALL/` and `<sample>/` folder of `06_export_r/<SOURCE>/`)

| File | Content |
|---|---|
| `cw.tps` | CW replicate |
| `ccw.tps` | CCW replicate in its own click order |
| `ccw_as_cw.tps` | CCW replicate reordered to the CW order (input of R step 5 together with `cw.tps`) |
| `mean.tps` | mean of CW and CCW per valve (input of R steps 3 and 7) |
| `replicates.tps`, `replicates.csv` | both replicates in one file, with `__CW` / `__CCW` IDs |
| `specimens.csv` | one row per valve in the order of `mean.tps`: `id`, `locality` (= sample), `name`, `image`, `deformed`, `deform_types`, `raphe_side`, `selection_type`, `centroid_size_px/_um`, `internal_cw_ccw_max_px`, `length_px/_um`, `width_px/_um` (length and width from the clicks of part 1) |
| `pairs.csv`, `sliders.csv`, `sliders_tpsrelw.nts` | landmark pairs; outline curve for sliding checks and tpsRelw |
| `scheme.json`, `load_in_R.R`, `README.txt` | point scheme, R snippet, description |
| `img/` | the crops |

## Licence

MIT (`LICENSE`).
