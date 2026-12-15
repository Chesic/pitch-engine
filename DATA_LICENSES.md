# Data & model license ledger

Rule: anything used by a **paid** feature must allow commercial use. Check each source's current terms yourself and record the date. Entries marked *to verify* have not been checked.

| Source | Type | Intended use | License / terms | Commercial OK? | Checked |
|---|---|---|---|---|---|
| Pitch control (Spearman 2018) | Published method | Engine core | Method from a paper, implemented from scratch | Yes (own code) | — |
| Heuristic value surface (`value.ts`) | Hand-tuned formula | Engine placeholder | Own work | Yes | — |
| Metrica Sports sample tracking data | Tracking | Research and tests | *to verify* | *to verify* | |
| PFF FC 2022 World Cup tracking release | Tracking + events | Research and backtests | *to verify* | *to verify* | |
| SkillCorner open data | Broadcast tracking | Research and vision tests | *to verify* | *to verify* | |
| StatsBomb open data (incl. 360) | Events + freeze frames | Research, value grid fitting | *to verify* (attribution required) | *to verify* | |
| YOLOX-tiny / YOLOX-nano ONNX weights (Megvii, release 0.1.1rc0) | Model | Live detect (`packages/board/public/models/`) | Apache-2.0 (repository license, covers the released weights) | Yes, keep the license notice | 2026-12-15 |
| COCO 2017 (training data of the YOLOX weights) | Images + labels | Not shipped; only via the weights above | Annotations CC BY 4.0; images under Flickr terms | Weights: generally treated as OK; *to verify* with a lawyer before charging | |
| ONNX Runtime Web (Microsoft) | Library | Runs the detector in the browser | MIT | Yes | 2026-12-15 |
| Ultralytics YOLO (v5/v8/v11) | Model | **Not used** | AGPL-3.0 | No (would force the whole app open under AGPL) | 2026-12-15 |
