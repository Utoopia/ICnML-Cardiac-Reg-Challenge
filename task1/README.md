# Task 1. ED–ES Registration of Cardiac Cine MRI

[← Back to the challenge home](../README.md)

**Goal.** Train an unsupervised network that registers the end-diastolic (ED) and end-systolic (ES) frames of the same subject, reproduce the VoxelMorph baseline on ACDC, and then improve on it.

**Contents**

1. [Cardiac cine MRI](#1-cardiac-cine-mri)
2. [What registration is](#2-what-registration-is)
3. [Why we register ED and ES](#3-why-we-register-ed-and-es)
4. [VoxelMorph](#4-voxelmorph)
5. [Required preprocessing](#5-required-preprocessing)
6. [Training losses and how they work](#6-training-losses-and-how-they-work)
7. [Evaluation protocol and metrics](#7-evaluation-protocol-and-metrics)
8. [Dataset: ACDC (and M&Ms)](#8-dataset-acdc-and-mms)
9. [Baseline: VoxelMorph reproduction](#9-baseline-voxelmorph-reproduction)
10. [Directions for improvement](#10-directions-for-improvement)

---

## 1. Cardiac cine MRI

Cine MRI is a movie of the beating heart. It is acquired with a balanced steady-state free precession (bSSFP) sequence, gated to the ECG, and reconstructed into 25–40 frames that cover one cardiac cycle. Each slice is usually acquired in its own breath-hold.

**Short-axis stack.** The standard volume is a stack of 2D short-axis slices, cut perpendicular to the long axis of the left ventricle (LV), from the base to the apex. In a short-axis slice the LV cavity appears as a round blood pool, the myocardium (MYO) as a ring around it, and the right ventricle (RV) as a crescent beside it.

> **[Figure to add]** `figures/cine_short_axis.png` — basal, mid and apical short-axis slices of one subject with LV, MYO and RV labels overlaid.

**Frame vs. cardiac phase.** A *cardiac phase* is a physiological state of the heart cycle (for example end-diastole, when the ventricle is fullest). A *frame* is the image reconstructed at one time point of the cine series. ED and ES are phases; in a given series they correspond to particular frame indices, which differ between subjects.

**Temporal resolution.** Frames are typically 30–50 ms apart. Because ED and ES are defined by ventricular volume, the chosen frames may be up to half a frame away from the true phase, and fast motion between frames is not observed. For ED–ES registration this matters little, but it matters when frames are matched across sequences (Task 2).

What you need to know about the images before registering them:

| Property | What it means for registration |
| --- | --- |
| **Frames** | A cine series is 4D (x, y, slice, time). This task uses two frames: ED (largest ventricular volume) and ES (smallest). Their indices are given per subject; they are not the first and middle frames. |
| **Intensity** | Blood is bright and myocardium is dark in bSSFP. Intensities have no physical unit and their scale differs between scanners and subjects, so they must be normalized. ED and ES of the same subject share the same contrast, so intensity-based losses work. |
| **Homogeneous regions** | The blood pool is almost uniform. Inside it the image gives no information about motion, so the network relies on the boundaries and on regularization. |
| **Anisotropy** | Slice spacing (5–10 mm) is several times the in-plane spacing (1.4–2.0 mm), and a volume has only 10–16 slices. Treating the three axes alike treats a neighbour 10 mm away like one 2 mm away. |
| **Through-plane motion** | During contraction the base moves towards the apex, so the same slice index does not show the same tissue at ED and ES. |
| **Slice misalignment** | Different breath-hold positions can shift slices relative to each other. |

---

## 2. What registration is

Registration finds the spatial transformation that maps corresponding anatomical points of two images onto each other. One image is the **fixed** image $I_f$ (the reference), the other is the **moving** image $I_m$. We look for a transformation $\phi$ such that the warped moving image $I_m \circ \phi$ matches $I_f$.

A deformable transformation is written as the identity plus a displacement field $u$, which gives every voxel its own displacement vector:

$$
\phi(x) = x + u(x)
$$

Almost every method minimizes the same kind of energy:

$$
\hat{\phi} = \arg\min_{\phi} \; \mathcal{L}_{\mathrm{sim}}\big(I_f,\, I_m \circ \phi\big) + \lambda\, \mathcal{L}_{\mathrm{reg}}(\phi)
$$

| Component | Decides | Typical choices |
| --- | --- | --- |
| Transformation model | Which motions $\phi$ can represent | rigid, affine, B-spline, dense displacement, velocity field (diffeomorphic) |
| Similarity $\mathcal{L}_{\mathrm{sim}}$ | What "aligned" means | MSE, NCC, local NCC (same modality); MI, MIND (different modalities) |
| Regularization $\mathcal{L}_{\mathrm{reg}}$ | Which deformations are plausible | gradient (smoothness) penalty, Jacobian penalty, inverse consistency |
| Optimizer | How $\phi$ is found | iterative optimization per image pair, or a network that predicts $\phi$ in one pass |

**Rigid → affine → deformable.** A rigid transformation only moves and rotates the image (6 parameters in 3D). An affine transformation also scales and shears it (12 parameters). A deformable transformation gives every voxel its own displacement. Registration pipelines usually go in this order: global alignment first, local deformation last.

> **[Figure to add]** `figures/transform_types.png` — the same image under rigid, affine and deformable transformations, with the deformed grid.

The loss has two roles: the **similarity term** measures how well the two images are aligned, and the **regularization term** controls how smooth and physically plausible the deformation is.

Two facts matter throughout this challenge:

- **The similarity decides the direction.** Whatever the optimizer or network, $\phi$ moves towards what the similarity scores as better. If the similarity does not score the anatomically correct alignment as best, no method can reach it. This becomes the central problem in Task 2.
- **Regularization makes the problem solvable.** In homogeneous regions the similarity cannot determine the displacement (the problem is ill-posed). Regularization assumes neighbouring voxels move similarly. $\lambda$ trades accuracy against smoothness.

**Folding.** The Jacobian determinant $\det J$ of $\phi$ (with $J = I + \nabla u$) is the local volume change. $\det J > 1$ is expansion, $0 < \det J < 1$ is compression, and $\det J \le 0$ means space has been folded, which is physically impossible. To reduce folding, many methods predict a stationary velocity field $v$ and integrate it by *scaling and squaring*:

$$
\phi^{(1/2^T)} = \mathrm{id} + \frac{v}{2^T}, \qquad \phi^{(1/2^{t-1})} = \phi^{(1/2^{t})} \circ \phi^{(1/2^{t})}, \quad t = T, \dots, 1
$$

Composing a small deformation with itself $T$ times (usually 7) gives a smooth, invertible (diffeomorphic) deformation in theory. On a discrete grid a few folded voxels can remain.

> **[Figure to add]** `figures/registration_concept.png` — fixed image, moving image, warped moving image and the deformation grid side by side.

---

## 3. Why we register ED and ES

- **Regional function.** Global indices such as ejection fraction are computed from ED and ES volumes, but they do not show *where* the myocardium moves abnormally. A dense displacement field does.
- **Strain without extra scans.** Myocardial strain (the percentage length change of the myocardium from ED to ES) quantifies regional contraction and can be abnormal even when ejection fraction is preserved. Tagging MRI needs a separate acquisition, and feature tracking mainly follows the borders. Registration estimates motion inside the myocardium from routine cine images.
- **Scale.** A trained network registers a pair in milliseconds, so it can be applied to large cohorts and all frames.
- **Why it must be physically plausible.** Strain is a spatial derivative of the displacement field, so folding directly corrupts it.

---

## 4. VoxelMorph

VoxelMorph (Balakrishnan et al., IEEE TMI 2019) replaced per-pair optimization with a network that predicts the deformation in one forward pass. It is the standard baseline of learning-based registration.

### 4.1 U-Net in one minute

VoxelMorph is built on a U-Net, a network that outputs one value (or vector) per voxel.

1. **Encoder (contracting path).** Convolutions extract features, and stride-2 convolutions halve the resolution at each level. As resolution drops, each feature sees a larger region (receptive field), so deep layers carry wide context.
2. **Decoder (expanding path).** Upsampling restores the resolution step by step.
3. **Skip connections.** Encoder features of the same resolution are concatenated into the decoder, so fine spatial detail lost by downsampling (boundaries) is recovered.

For registration, the last layer outputs three channels per voxel: the displacement (or velocity) in x, y and z. Large deformations need distant correspondences, so the receptive field of the encoder matters.

> **[Figure to add]** `figures/unet.png` — U-Net diagram with encoder, decoder, skip connections and the resolution at each level.

### 4.2 VoxelMorph pipeline

1. **Input.** The moving and fixed volumes are concatenated along the channel axis (2 channels) — *early fusion*.
2. **Network.** A U-Net outputs a displacement field $u$, or a velocity field $v$ in the diffeomorphic version, which is integrated by scaling and squaring.
3. **Spatial transformer.** A spatial transformer network (STN) warps the moving image with $\phi$ by trilinear interpolation. Because warping is differentiable, the loss gradient flows back into the network, so no ground-truth deformation is needed.
4. **Loss.**

$$
\mathcal{L} = \mathcal{L}_{\mathrm{sim}}\big(I_f,\, I_m \circ \phi\big) + \lambda \, \frac{1}{|\Omega|}\sum_{x} \lVert \nabla u(x) \rVert^2
$$

The similarity term is MSE or local NCC (Section 6). The second term penalizes spatial gradients of the displacement, which encourages smooth deformations. If labels are available, a Dice term can be added as auxiliary supervision, but in this challenge labels are not used for training.

### 4.3 Two versions of VoxelMorph

| Version | Network output | How the deformation is obtained | Regularized quantity |
| --- | --- | --- | --- |
| VoxelMorph (Balakrishnan et al., CVPR 2018; IEEE TMI 2019) | displacement field $u$ | $\phi = \mathrm{id} + u$ directly | gradient of $u$ |
| Diffeomorphic VoxelMorph (Dalca et al., MICCAI 2018; MedIA 2019) | stationary velocity field $v$ | scaling and squaring of $v$ (Section 2) | gradient of the predicted field |

The direct version is simpler; the diffeomorphic version produces far fewer folded voxels. The baseline of this challenge uses the **velocity-field version**, integrated at half resolution with 7 scaling-and-squaring steps (Section 9).

> **[Figure to add]** `figures/voxelmorph.png` — input concatenation → U-Net → deformation field → STN → similarity + smoothness loss.

**Strengths and limits.** VoxelMorph is small (0.33 M parameters in our configuration) and fast. Its 3 × 3 × 3 convolutions grow the receptive field slowly, which limits large deformations, and it treats all three axes the same, which ignores anisotropy.

---

## 5. Required preprocessing

All methods in the challenge use the same preprocessing so that results are comparable.

1. **Select frames.** Read the ED and ES frame indices of each subject from `Info.cfg` (ACDC) or from the metadata CSV file (M&Ms).
2. **Resample** every volume to **1.8 × 1.8 × 10 mm** (in-plane × in-plane × slice). Images use linear interpolation; labels use nearest-neighbour interpolation.
   - *Why this spacing:* 1.8 mm is just coarser than the ACDC in-plane range (1.37–1.68 mm), and 10 mm is its widest slice spacing, so no volume is upsampled through-plane beyond what was acquired and all volumes share one grid.
   - *Trade-off:* for exams with 5 mm spacing, resampling to 10 mm discards through-plane detail. A spacing-preserving pipeline is a valid alternative but changes the protocol, so results would no longer be comparable on the leaderboard.
3. **Crop or pad** to **128 × 128 × 16** voxels around the volume centre (zero padding). The heart is usually near the centre of short-axis acquisitions; check visually that no part of the heart is cut, because a fixed centre crop can clip hearts that are far off-centre.
4. **Normalize intensity** of each 3D frame (ED and ES separately) to [0, 1] by min–max scaling.
5. **Check slice order and orientation.** All volumes must follow the same slice order (base → apex) and in-plane orientation. In M&Ms, 135 of the 150 labelled cases are stored in the opposite slice order to ACDC; flip them using the sign of the through-plane component in the header.
6. **Use the labels only for evaluation.** Keep labels aligned with their images through every step (same resampling grid, same crop).

> **[Figure to add]** `figures/preprocessing.png` — one volume before and after resampling and cropping, with the 1.8 × 1.8 × 10 mm voxel grid.

---

## 6. Training losses and how they work

A loss defines what information is compared and what is considered aligned.

### 6.1 Similarity losses

**MSE (mean squared error)**

$$
\mathcal{L}_{\mathrm{MSE}} = \frac{1}{|\Omega|}\sum_{x} \big(I_f(x) - I_m(\phi(x))\big)^2
$$

- *Information used:* the intensity value at each voxel. It assumes the same tissue has the same intensity in both images.
- *How it aligns:* it pushes voxels where intensities differ most (mostly boundaries) in the direction that reduces the difference.
- *Weakness:* sensitive to intensity changes between acquisitions; a few large errors can dominate.

**NCC (normalized cross-correlation)**

$$
\mathrm{NCC} = \frac{\sum_x (I_f - \bar{I}_f)(I_m\circ\phi - \overline{I_m\circ\phi})}{\sqrt{\sum_x (I_f - \bar{I}_f)^2 \sum_x (I_m\circ\phi - \overline{I_m\circ\phi})^2}}
$$

- *Information used:* the relative intensity pattern. It equals 1 if the two images are linearly related ($I_m \approx a I_f + b$).
- *How it aligns:* it ignores gain and offset differences and matches where bright and dark structures are.
- *Weakness:* fails if the intensity relation is not linear or is inverted.
- *As a loss:* NCC is a similarity (higher is better), so it is minimized as $\mathcal{L}_{\mathrm{NCC}} = -\mathrm{NCC}$ (or $1 - \mathrm{NCC}$).

**Local NCC (LNCC)**

- *Information used:* NCC computed in a small window around every voxel (for example 9 × 9 × 9), then averaged. VoxelMorph uses the squared correlation coefficient $cc(x)^2$ and minimizes $\mathcal{L}_{\mathrm{LNCC}} = -\frac{1}{|\Omega|}\sum_x cc(x)^2$.
- *How it aligns:* each neighbourhood gets its own linear intensity relation, so slow intensity changes across the image (coil sensitivity) do not matter and local structures are matched. It is the default loss of learning-based monomodal registration.
- *Window size:* large windows are stable but miss fine structures; small windows are precise but noisy. With 10 mm slices a 9-voxel window spans 90 mm through-plane, which is worth keeping in mind.

**Multi-scale similarity.** The similarity is computed at several resolutions and summed. Coarse levels drive global motion and fine levels drive local motion. It pairs naturally with pyramid networks that predict the deformation coarse to fine.

### 6.2 Regularization losses

| Loss | Formula (idea) | Effect |
| --- | --- | --- |
| Gradient (diffusion) | mean of $\lVert \nabla u \rVert^2$ | neighbouring voxels move alike; the most common choice |
| Bending energy | penalty on second derivatives | allows translations and linear deformations, penalizes bending |
| Jacobian penalty | mean of $\max(0, -\det J)^2$ | directly suppresses folding |
| Inverse consistency | forward and backward deformations should be inverses (for velocity fields: $v_{m\to f} \approx -v_{f\to m}$) | removes the bias of choosing which image is fixed |

### 6.3 Summary

| Loss | Compares | Assumption | Typical use |
| --- | --- | --- | --- |
| MSE | intensity values | same tissue = same intensity | same scanner and protocol |
| NCC | global linear intensity pattern | linear intensity relation | same modality with gain differences |
| Local NCC | local linear intensity pattern | linear relation per neighbourhood | default for monomodal learning-based registration |
| MI, MIND | statistical dependence, local structure | intensity relation may differ | different modalities (Task 2) |

> **[Figure to add]** `figures/loss_curves.png` — MSE, NCC and local NCC as a function of a known shift for one image pair.

---

## 7. Evaluation protocol and metrics

There is no ground-truth deformation for real images, so registration is evaluated in two ways: how well the warped segmentation overlaps the fixed segmentation (**accuracy**), and whether the deformation field is physically plausible (**regularity**).

| Metric | Definition | Better | Measures |
| --- | --- | --- | --- |
| Dice (%) | 2 × (overlap of A and B) ÷ (size of A + size of B), between the warped moving label and the fixed label; mean of LV, RV, MYO and of both directions | higher | region overlap |
| HD95 (mm) | 95th percentile of the surface distances between the two labels, computed with the voxel spacing; mean of three structures and both directions | lower | large boundary errors |
| NJD (%) | percentage of voxels with $\det J \le 0$ | lower | folding |
| SDlogJ | standard deviation of $\log \det J$ | lower | smoothness of the deformation |

**Implementation details (fixed for the leaderboard)**

- *Dice averaging:* for each registered pair, compute Dice for LV, RV and MYO and take their mean; average the two directions of a subject; then average over subjects.
- *HD95:* computed in 3D. Surfaces are mask minus its binary erosion; distances use the physical voxel spacing (mm). Averaged like Dice.
- *NJD:* gradients with the kernel [−½, 0, ½]; a 2-voxel border is excluded (124 × 124 × 12); the number of voxels with $\det J \le 0$ is divided by the full volume size (128 × 128 × 16).
- *SDlogJ:* standard deviation of $\log(\mathrm{clip}(\det J + 3,\ 10^{-8},\ 10^{8}))$. The **+3 shift is intentional**: it follows the convention of the Learn2Reg evaluation code, so values are smaller (about one quarter) than $\mathrm{std}(\log \det J)$. Use the official script to compare with the leaderboard.
- *Voxel vs. physical units:* $\det J$ is computed with displacements and derivatives in voxel units. Even with anisotropic spacing this equals the determinant in physical units, because the two Jacobians differ only by the same scaling matrix on both sides.

The official evaluation script will be released in this repository.

<!-- TODO: add evaluation/evaluate.py; confirm the SDlogJ shift and the NJD border against it. -->


**Protocol**

- Both directions (ED→ES and ES→ED) are registered and averaged.
- *Single model:* mean ± sample standard deviation over the five fold models. *Ensemble:* the five displacement fields are averaged voxel-wise.
- *Statistics:* per test subject (the value of a subject is the mean of the five fold models), two-sided paired Wilcoxon signed-rank test.

**Interpreting the numbers**

- Dice only sees labelled structures and is higher for large, thick structures (LV) than for thin ones (MYO).
- Accuracy and regularity trade off: weaker regularization raises Dice but also NJD and SDlogJ. Always report both.
- Each model is trained once per fold, so differences of 0.1–0.3 percentage points can be within training-seed variation.

> **[Figure to add]** `figures/metrics.png` — warped and fixed contours overlaid (Dice), and a $\det J$ map with folded voxels marked.

---

## 8. Dataset: ACDC (and M&Ms)

### 8.1 ACDC

The Automated Cardiac Diagnosis Challenge dataset (Bernard et al., IEEE TMI 2018) contains short-axis cine MRI of 150 subjects acquired at the University Hospital of Dijon.

| Item | Value |
| --- | --- |
| Scanners | 1.5 T (Siemens Aera) and 3.0 T (Siemens Trio Tim), bSSFP, breath-hold |
| Slice thickness / spacing | 5 mm (sometimes 8 mm); spacing 5 or 10 mm because some exams have a 5 mm gap |
| In-plane resolution | 1.37–1.68 mm |
| Frames per cycle | 28–40 |
| Groups (30 subjects each) | NOR (normal), MINF (previous myocardial infarction), DCM (dilated cardiomyopathy), HCM (hypertrophic cardiomyopathy), RV (abnormal right ventricle) |
| Labels | expert segmentations of LV cavity, MYO and RV at ED and ES only. Label values: 1 = RV, 2 = MYO, 3 = LV |
| Metadata (`Info.cfg`) | ED and ES frame indices, group, height, weight |

**Challenge split**

| Split | Subjects | Use |
| --- | --- | --- |
| Development | 001–100 (20 per group) | 5-fold cross-validation: 80 for training, 20 for validation per fold |
| Test | 101–150 (10 per group) | fixed; never used for training or model selection. Two directions → 100 pairs |

The ground-truth labels of subjects 101–150 are taken from the official ACDC release. Before registration the test set has a Dice of **58.14%** and an HD95 of **11.82 mm**. The test protocol matches that of MemWarp (Zhang et al., MICCAI 2024).

### 8.2 M&Ms (zero-shot generalization)

The Multi-Centre, Multi-Vendor & Multi-Disease dataset (Campello et al., IEEE TMI 2021) is used only to test generalization. Models trained on ACDC are applied **without retraining or adaptation**. We use the 150 labelled cases of the training partition: 75 from one centre on Siemens and 75 from two centres on Philips. Before registration the Dice is **53.50%**. M&Ms is never used for model selection.

- **Label values differ from ACDC:** M&Ms uses 1 = LV, 2 = MYO, 3 = RV, whereas ACDC uses 1 = RV, 2 = MYO, 3 = LV. Remap before computing per-structure Dice or plotting.
- **ED/ES frames** are given in the metadata CSV file, not in `Info.cfg`.
- **Slice order** is reversed in 135 of the 150 cases (Section 5).

> **[Figure to add]** `figures/acdc_groups.png` — one ED/ES pair from each ACDC group.

---

## 9. Baseline: VoxelMorph reproduction

Reproduce this baseline first. If your numbers differ, check preprocessing and metrics before changing the model.

### 9.1 Training protocol (shared by every method)

| Setting | Value |
| --- | --- |
| Optimizer | Adam with AMSGrad, initial learning rate 1e-4, polynomial decay (power 0.9) |
| Epochs / batch | 500 epochs, batch size 1 |
| Training pairs per epoch | 160 (80 subjects × 2 directions) |
| Augmentation | flip moving and fixed together along one in-plane axis (H or W) with probability 0.5; never flip the slice axis |
| Checkpoint | after every epoch, evaluate the 20 validation subjects in both directions; keep the checkpoint with the highest mean Dice. Validation labels are used only for this |
| VoxelMorph specifics | velocity field integrated at half resolution with 7 scaling-and-squaring steps; loss of the official implementation (similarity + λ × gradient penalty) |
| Similarity / window / λ | *to be added* |
| Regularized field | *to be added* (velocity or displacement) |
| Random seed | *to be added* |

<!-- TODO: add the exact similarity, window size, λ, regularized field, seed, config file and command lines. -->

### 9.2 Expected results

**ACDC test set (50 subjects, 100 pairs)**

| Method | Dice (%) single | Dice (%) ensemble | HD95 (mm) single | NJD (%) single | SDlogJ single |
| --- | --- | --- | --- | --- | --- |
| Before registration | 58.14 | – | 11.82 | – | – |
| VoxelMorph | 74.56 ± 0.13 | 74.92 | 9.37 | 0.000 | 0.0385 |

"Single" is the mean over the five fold models; "ensemble" averages their displacement fields.

**By direction (single model, 5-fold mean)**

| Direction | Dice (%) | HD95 (mm) |
| --- | --- | --- |
| ES → ED | 76.92 | 8.98 |
| ED → ES | 72.20 | 9.75 |

**Other reference values**

- M&Ms zero-shot Dice: 67.07% (53.50% before registration).
- Cost: 0.33 M parameters, 19.5 G MACs per registration, 4.0 ms inference on an NVIDIA H100 (batch 1, 128 × 128 × 16).

ES → ED is easier than ED → ES for every method we tested, so always report both directions.

> **[Figure to add]** `figures/voxelmorph_result.png` — one test subject: moving, fixed, warped labels and $\det J$ map from VoxelMorph.

---

## 10. Directions for improvement

The baseline leaves room in each of the properties from Section 1.

| Direction | Idea | What to check |
| --- | --- | --- |
| **Anisotropy** | patch embedding, pooling or kernels that do not downsample the slice axis; spacing-aware windows for the loss and the smoothness term (in mm, not voxels) | Dice and HD95 at the base and apex |
| **Large deformation** | coarse-to-fine pyramid decoders, cascades, multi-scale similarity that supervises every level | ED → ES direction, LV and MYO Dice |
| **Long-range context** | transformer encoders (TransMorph), large kernels (LKU-Net), state space models (MambaMorph). For token-based encoders, the order in which a 3D volume is flattened decides which tokens are neighbours | parameters, MACs, memory |
| **Plausibility** | combine pyramid levels by composition instead of addition; Jacobian and inverse-consistency penalties | NJD and SDlogJ together with Dice |
| **Two-stream encoders** | encode the two frames separately with shared weights instead of early fusion | ablation against concatenation |
| **Label-free model selection** | choose checkpoints without validation labels | gap between selected and last-epoch results |
| **Downstream use** | compute circumferential and radial strain from the displacement field and compare with segmentation-based references and ejection fraction | correlation, bias, per-group behaviour |

Report every change against the baseline with the same protocol, both directions, and the paired test from Section 7.
