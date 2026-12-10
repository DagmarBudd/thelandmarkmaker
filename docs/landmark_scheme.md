# Landmark scheme (68 points)

Valve orientation in every crop and TPS file: apical axis **vertical**, raphe on the **right** (valves were rotated by 180°, never mirrored). TPS y = (image height − 1) − image y. `SCALE=0.0642` µm/px.

## Order (`internal_first`)

| Index (CW) | Point | Type |
|---|---|---|
| 1 | HP – first stria of the upper right quadrant | II |
| 2 | raphe_top – proximal end of the upper raphe branch | I |
| 3 | raphe_bot – proximal end of the lower raphe branch | I |
| 4 | DP – first stria of the lower right quadrant | II |
| 5 | DL – first stria of the lower left quadrant | II |
| 6 | HL – first stria of the upper left quadrant | II |
| 7 | apex_top | fixed outline point |
| 8–37 | R1…R30, right side from top to bottom | semilandmarks |
| 38 | apex_bot | fixed outline point |
| 39–68 | L1…L30, left side from bottom to top | semilandmarks |

The CCW session was clicked in mirrored order (1–6 = HL, raphe_top, raphe_bot, DL, DP, HP; 8–37 = L1…L30; 39–68 = R1…R30); `ccw_as_cw.tps` is the CCW replicate re-ordered to CW.

Apices = intersection of the apical (PCA) axis with the outline, no symmetrisation. Semilandmarks are equidistant along each side between the apices and are **not slid**.

## Symmetry pairs

- side ↔ side (apical axis, `LM_pairs_left_right.txt` in [pinnularia-ferrophila-analyses](https://github.com/DagmarBudd/pinnularia-ferrophila-analyses)): HP–HL, DP–DL, R_k–L_(31−k); apices and raphe ends lie on the axis.
- pole ↔ pole (transapical axis, `LM_pairs_top_bottom.txt` in the same repository): HP–DP, HL–DL, raphe_top–raphe_bot, apex_top–apex_bot and the corresponding outline points of the upper and lower half.

The same scheme in machine-readable form: `logs/scheme/scheme.json`, `pairs.csv`, `sliders.csv`, `sliders_tpsrelw.nts`. Figure of the numbered landmarks: notebook A3 in pinnularia-ferrophila-analyses (thesis figure).
