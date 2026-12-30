# Cardiac Deformable Registration Challenge

This repository is a hands-on challenge for cardiac MRI registration. Each task starts with the background you need, then walks you through a reproducible baseline, and ends with open directions for you to improve on.

| Task | Problem | Data | Start here |
| --- | --- | --- | --- |
| **Task 1** | Unsupervised deformable registration between the end-diastolic (ED) and end-systolic (ES) frames of cardiac cine MRI | ACDC (public), M&Ms for zero-shot testing | [Task 1 guide](task1/README.md) |
| **Task 2** | Multimodal registration of cine MRI to cardiac diffusion tensor imaging (DTI) | In-house cine + DTI cohort (restricted access) | [Task 2 guide](task2/README.md) |

## Task 1 in one paragraph

Cine MRI records the heart over one cardiac cycle. Registering the ED and ES frames (in both directions) gives a dense displacement field that describes how the myocardium moves, which is the basis for regional motion and strain analysis. You will learn how unsupervised registration networks work, reproduce a VoxelMorph baseline on ACDC under a fixed protocol, and then try to beat it.

## Task 2 in one paragraph

Cardiac DTI measures the orientation of myocardial fibres, but its myocardium masks are drawn by hand. Cine MRI masks can be produced automatically. If cine MRI can be registered to DTI, the cine mask can be transferred to DTI and the two modalities can be compared at the same location. The two images have different contrast, geometry and breath-hold positions, so standard similarity losses fail. The Task 2 guide explains the DTI data in detail, why multimodal registration is hard, which losses are used, and practical tips for this data.

## Recommended order

1. Read the [Task 1 guide](task1/README.md) from the top. Its background (registration, losses, metrics) is reused in Task 2.
2. Reproduce the VoxelMorph baseline in Task 1 before changing anything.
3. Move to the [Task 2 guide](task2/README.md).

## Common rules

**Use of labels**

| | Allowed | Not allowed |
| --- | --- | --- |
| **Task 1** | ED/ES ground-truth labels for checkpoint selection on the validation set and for evaluation | ED/ES ground-truth labels in the training loss or as network input |
| **Task 2** | Automatically predicted cine masks (no manual effort) as input or inside the loss; manual DTI masks for checkpoint selection on the validation set and for evaluation | Manual DTI masks or contours in the training loss, as network input, or for tuning losses and weights. Weak supervision with DTI masks is therefore not allowed |

**Evaluation**

- The test set is evaluated **once**, after all settings are fixed on the validation or development set.
- All scores are computed with the official evaluation script of each task. Results computed with a different metric definition cannot be compared on the leaderboard.
- Methods are compared per subject with a two-sided paired Wilcoxon signed-rank test. When several comparisons are made, report Holm-corrected p-values as well.

## Repository layout

```
.
├── README.md            # this page
├── task1/
│   ├── README.md        # Task 1 guide: background, baseline, directions
│   └── figures/         # figures for the Task 1 guide
└── task2/
    ├── README.md        # Task 2 guide: DTI background, multimodal losses, tips
    └── figures/         # figures for the Task 2 guide
```

<!-- TODO: add code/, data download instructions, timeline, team rules, and contact. -->
