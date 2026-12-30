# Task 2. Multimodal Registration of Cine MRI to Cardiac DTI

[← Back to the challenge home](../README.md)

**Goal.** Register cine MRI (moving) to cardiac diffusion tensor imaging (fixed) of the same subject without using DTI labels, so that the automatically obtained cine myocardium mask can replace the hand-drawn DTI mask, and so that cine motion and DTI microstructure can be compared at the same location.

Read the [Task 1 guide](../task1/README.md) first: the registration basics, losses and metrics are reused here.

**Contents**

1. [Cardiac DTI data](#1-cardiac-dti-data)
2. [Image modalities produced by a DTI scan](#2-image-modalities-produced-by-a-dti-scan)
3. [Why multimodal registration is hard](#3-why-multimodal-registration-is-hard)
4. [Losses for multimodal registration](#4-losses-for-multimodal-registration)
5. [Practical tips for cine–DTI registration](#5-practical-tips-for-cinedti-registration)

<!-- TODO: baseline results and the challenge protocol for Task 2 will be added later. -->

---

## 1. Cardiac DTI data

### 1.1 What diffusion MRI measures

Water molecules move randomly (diffuse). In myocardium, cell membranes restrict this motion, so water diffuses more easily along the long axis of the cardiomyocytes than across them. Diffusion MRI applies strong magnetic field gradients that make the signal sensitive to this motion along a chosen direction **g**. The more the water moves along **g**, the more signal is lost.

$$
S(\mathbf{g}) = S_0 \exp\!\left(-b\, \mathbf{g}^{\top} D\, \mathbf{g}\right)
$$

| Symbol | Meaning |
| --- | --- |
| $S_0$ | signal without diffusion weighting (the **b0** image) |
| $b$ (s/mm²) | strength of diffusion weighting. Brain DTI uses about 1000; cardiac DTI uses lower values because of motion. **This dataset uses b = 350.** |
| $\mathbf{g}$ | unit vector of the diffusion-encoding direction |
| $D$ | the **diffusion tensor**, a 3 × 3 symmetric matrix |

### 1.2 Why several directions are needed

One diffusion-weighted image (DWI) only tells how much water moves along one direction. Myocardial diffusion is anisotropic, so the amount depends on the direction. The tensor $D$ describes diffusion in all directions at once; it is symmetric and has **6 unknowns**. Taking the logarithm of the signal equation gives one linear equation per direction:

$$
\ln\frac{S(\mathbf{g}_k)}{S_0} = -b\,\mathbf{g}_k^{\top} D\,\mathbf{g}_k, \qquad k = 1,\dots,N
$$

With a b0 image and at least **6 non-collinear directions**, $D$ can be fitted in every voxel (more directions or repetitions make the fit more robust to noise). This dataset has **b0 + b350 in 6 directions**.

```
b0 + DWI(g1) + … + DWI(g6)  →  tensor fit per voxel  →  eigenvalues / eigenvectors  →  MD, FA, HA, E2A
```

> **[Figure to add]** `figures/tensor_fitting.png` — b0 and six DWIs → tensor fit → eigenvalues and eigenvectors → MD, FA and angle maps.

### 1.3 Eigenvalues and eigenvectors

The eigendecomposition of $D$ gives eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$ and eigenvectors $E_1, E_2, E_3$.

| Vector | Anatomical meaning |
| --- | --- |
| $E_1$ (primary) | **cardiomyocyte (fibre) direction** — the direction of fastest diffusion |
| $E_2$ (secondary) | direction within the plane of the myocardial **sheetlets** (layers of cardiomyocytes) |
| $E_3$ (tertiary) | **sheetlet normal** — slowest diffusion, across the layers |

Eigenvectors have **no sign**: $E_1$ and $-E_1$ describe the same direction. Anything computed from them (angles, similarities) must be sign-invariant, for example by using $|\cos\theta|$ instead of $\cos\theta$.

> **[Figure to add]** `figures/tensor_ellipsoid.png` — a diffusion ellipsoid with $\lambda_{1,2,3}$ and $E_{1,2,3}$, next to a sketch of fibres and sheetlets in the myocardial wall.

### 1.4 Scalar and angular maps

$$
\mathrm{MD} = \frac{\lambda_1+\lambda_2+\lambda_3}{3}, \qquad
\mathrm{FA} = \sqrt{\tfrac{3}{2}}\,\frac{\sqrt{\sum_i(\lambda_i-\mathrm{MD})^2}}{\sqrt{\sum_i \lambda_i^2}}
$$

- **MD (mean diffusivity)** — the mean of the three tensor eigenvalues. **ADC** (apparent diffusion coefficient) is estimated directly from the signal attenuation of the DWIs (for example from the trace image). Under standard acquisition and fitting assumptions the two are closely related, but they are not always identical.
- **FA (fractional anisotropy)** — 0 for isotropic diffusion, close to 1 when one direction dominates. At low SNR, noise alone makes FA look high.
- **HA (helix angle)** — describes **fibre orientation** through the wall. In a local wall coordinate system (circumferential, radial, longitudinal), it is the angle between $E_1$ projected onto the wall tangent plane and the circumferential direction. In a healthy LV it changes almost linearly from about **+60° at the endocardium** to **−60° at the epicardium**. HA needs the endocardial and epicardial contours, because they define the wall coordinate system, so a wrong mask changes the HA values.
- **E2A (secondary eigenvector angle)** — describes **sheetlet orientation**. It changes strongly between contraction and relaxation, so it depends on the cardiac phase.
- **TRA (transverse angle)** — the out-of-tangent-plane component of $E_1$.

> **[Figure to add]** `figures/ha_vs_e2a.png` — HA map (fibre helix, positive at the endocardium, negative at the epicardium) and E2A map (sheetlet orientation) of the same slice, with a sketch of what each angle measures.

### 1.5 Why cardiac DTI is difficult to acquire

- **Motion.** Diffusion displacements are micrometres, so even slight cardiac or respiratory motion during encoding destroys the signal. Cardiac DTI uses motion-compensated spin-echo (for example second-order, M2) or stimulated-echo (STEAM) sequences, gated to a fixed point of the cardiac cycle.
- **Low SNR.** A single DWI is noisy, so each direction is repeated and averaged. Acquisition takes minutes, so it is done over several breath-holds or in free breathing.
- **Few slices.** Because of scan time, only a few slices are acquired.
- **One cardiac phase.** All images are acquired at one trigger delay.
- **EPI distortion.** DWIs are usually read out with echo-planar imaging (EPI), which can stretch or shift the image along the phase-encoding direction near field inhomogeneities.

### 1.6 This dataset

| Item | Cine | DTI |
| --- | --- | --- |
| Sequence | bSSFP, 25 frames | b0 + b350 in 6 directions |
| Slices | 9–14, 10 mm thickness and spacing | 5, 5 mm thickness, 7.5 mm spacing (2.5 mm gap), about 30 mm coverage |
| In-plane | 1.64–2.02 mm | 2.34 mm, 128 × 128 (256 × 256 after reconstruction) |
| Cardiac phase | whole cycle, ~32 ms per frame | one trigger delay (225 or 227.5 ms), close to end-systole |
| Labels | automatic segmentation (1 = LV, 2 = MYO, 3 = RV) | **manual** myocardium mask and endocardial/epicardial contours; no RV |

| Cohort | Subjects | Use |
| --- | --- | --- |
| Main cohort (DICOM verified) | 61 | development 20, test 41 (fixed split) |
| Legacy cohort | 68 usable (18 + 50) | training only (images and automatic cine labels; no DTI labels) |

<!-- TODO: data access procedure. The data are clinical and must stay on the lab servers. -->

### 1.7 Reconstruction pipeline

DTI was reconstructed with [DiffusionRecon-v2](https://github.com/KMoulin/DiffusionRecon-v2) (MATLAB, `Script_Recon/script_batch_cDTI_KM.m`).

1. **Sort** the DICOMs by slice, b-value, direction and repetition (`AnalyseDataSet_KM.m`; slices are sorted by ascending SliceLocation).
2. **Register the DWIs** of each slice (affine to the image with the highest signal, usually b0; optional demons non-rigid). The output stays at the b0 position.
3. **Denoise and select** (PCA denoising, rejection of corrupted images), then **average** repetitions.
4. **Interpolate** in-plane by k-space zero filling, 128 → 256.
5. **Trace and ADC.**
6. **ROI** — the myocardium is drawn **by hand** on the b350 trace on the 256 grid (mask, endocardial and epicardial contours, AHA segments).
7. **Tensor fit** — tensor, eigenvalues and eigenvectors, MD, FA.
8. **Angles** — HA, E2A and TRA from the ROI contours.

**Output files** (per subject, `.mat`)

```
Maps/
├── Trace.mat   # Trace (per b-value), enum (dataset geometry information)
├── ADC.mat     # ADC
├── ROI.mat     # LV_Mask (myocardium), P_Endo, P_Epi (contours), Mask_AHA, Mask_Depth
├── DTI.mat     # Tensor, EigValue, EigVector, MD, FA, Trace_DTI
└── HA.mat      # helix angle (HA), E2A, TRA
```

<!-- TODO: confirm field names and add the converted NIfTI layout provided to participants. -->

> **[Figure to add]** `figures/recon_pipeline.png` — DICOM → DWI registration → averaging → interpolation → ROI → tensor → HA.

---

## 2. Image modalities produced by a DTI scan

One DTI scan produces several images and maps. Their contrast follows from the physics in Section 1.

| Image / map | What it shows | Blood | Myocardium |
| --- | --- | --- | --- |
| **b0** | T2-weighted image without diffusion weighting | variable (depends on flow and timing) | intermediate |
| **DWI** (per direction) | diffusion-weighted image for one direction | dark (flowing spins lose signal) | brighter; depends on fibre direction relative to **g** |
| **Trace** | geometric mean of the DWIs over directions | dark | bright, direction-independent |
| **ADC / MD** | amount of diffusion | **bright** (free, fast diffusion) | **dark** (restricted diffusion) |
| **FA** | anisotropy | can be high because of noise | moderate, organized |
| **Colour FA** | FA coloured by $E_1$ direction | noisy colours | smoothly varying colours around the ring |
| **$E_1$** | fibre direction | random | roughly circumferential, changing smoothly through the wall |
| **HA, E2A, TRA** | angular maps (need contours) | – | structured patterns |

### 2.1 Which DTI image looks most like cine?

| Tissue | Cine (bSSFP) | MD / ADC | Trace (b > 0) | b0 |
| --- | --- | --- | --- | --- |
| LV blood | bright | **bright** | dark | variable |
| Myocardium | dark | **dark** | bright | intermediate |
| Epicardial fat | bright | (suppressed, often noisy) | suppressed | suppressed with fat saturation |

- **MD/ADC has the same polarity as cine** inside the heart: bright blood, dark myocardium. It looks the most "cine-like", but it is noisy, has low resolution, and the intensity relation outside the heart is different.
- **Trace has the inverse polarity** (dark blood, bright myocardium). The myocardial ring is usually the easiest to see on it, which is why manual ROIs are drawn on it.
- **b0** has no consistent blood contrast, but it has the best SNR and shows the surrounding anatomy.
- **FA** is not a reliable way to find the myocardium at low b-values, because noise raises FA in the blood pool.

Similar-looking contrast does not mean a simple loss will work: even with the same polarity, the intensity relation is not linear and differs between tissues.

> **[Figure to add]** `figures/modalities.png` — cine, b0, trace, MD, FA and colour FA of the same slice, with the LV blood pool and myocardium marked.

---

## 3. Why multimodal registration is hard

Cine–DTI registration combines four mismatches at once.

| Mismatch | Cine | DTI | Consequence |
| --- | --- | --- | --- |
| **Contrast** | bright blood, dark myocardium | depends on the map (Section 2.1) | monomodal losses (MSE, NCC) do not score the correct alignment as best |
| **Resolution and geometry** | 10 mm slices covering the whole LV; ~1.8 mm in-plane | a few thin slices with gaps; ~2.3 mm in-plane | partial-volume differences; only a few slices to constrain the through-plane position; the wall is a few DTI pixels thick |
| **Respiratory position** | one breath-hold per slice | several breath-holds or free breathing | the heart can be offset by more than a centimetre even with correct headers, and the offset can differ per slice |
| **Cardiac phase** | whole cycle | one trigger delay | the cine frame must be chosen to match the DTI phase; otherwise the heart shape differs |

On top of these:

- **The loss minimum can be in the wrong place.** Multimodal similarities assume only a loose intensity relation. Large surrounding structures (chest wall, liver, fat) can dominate them, so a state that aligns those structures can score better than the one that aligns the heart.
- **Hard to check.** Overlays of different contrasts look misaligned even when aligned, so evaluation needs labels in both modalities.
- **Learning does not fix a wrong loss.** An unsupervised network only learns what its loss rewards. Optimizing the same loss directly for each subject (instance optimization) gives roughly the best a network trained with that loss can reach.

> **[Figure to add]** `figures/four_mismatches.png` — cine and DTI side by side, annotated with contrast, resolution, respiratory and cardiac-phase mismatches.

**Approaches, by what they compare**

| Approach | Compares | Examples | Assumption |
| --- | --- | --- | --- |
| Statistical dependence | how well one intensity predicts the other | MI, NMI | each tissue maps consistently to an intensity |
| Structural representation | local structure, not intensity | MIND, NGF, entropy images | both images show the same edges |
| Image translation | translate one modality to the other, then use a monomodal loss | CycleGAN, CUT | translation does not move anatomy |
| Learned features | compare in a shared feature space | CoMIR, DINOv2 features (DINO-Reg) | features are spatially precise |
| Segmentation | align segmentations of both images | label-driven or weakly supervised registration | labels exist on both sides |

> **[Figure to add]** `figures/multimodal_pipelines.png` — direct multimodal loss vs translation then monomodal loss vs shared representation.

---

## 4. Losses for multimodal registration

### 4.1 Classic multimodal similarities

**Mutual information (MI)** — Viola & Wells 1997; Maes, Collignon et al. 1997

$$
\mathrm{MI}(A, B) = H(A) + H(B) - H(A, B) = \sum_{a,b} p(a,b)\log\frac{p(a,b)}{p(a)\,p(b)}
$$

- *Information used:* the joint histogram $p(a,b)$ of intensities at the same location.
- *How it aligns:* when aligned, pairs such as "bright in cine, dark in trace" are consistent, so the joint histogram is sharp; misalignment spreads it out. Inverted contrast is fine.
- *Weaknesses:* it ignores spatial structure — shuffling voxel positions consistently in both images leaves MI unchanged. Computed over the whole image, large structures dominate the histogram, so the heart may contribute little. It is unstable with few voxels.
- *NMI* (Studholme 1999), $(H(A)+H(B))/H(A,B)$, is less sensitive to the size of the overlap.
- *For training,* the histogram is estimated with Parzen windows (soft binning) so that the loss is differentiable.

**MIND / MIND-SSC** — Heinrich et al. 2012, 2013

- *Information used:* the self-similarity of each voxel's neighbourhood.
- *How it is computed:* (1) take a small patch around a voxel; (2) compare it with patches at a few neighbouring offsets (patch distance); (3) turn the distances into a normalized descriptor vector. The descriptors of the two images are then compared with SSD or L1.
- *How it aligns:* it assumes "there is an edge here, in this direction" is shared across modalities. MIND-SSC uses six neighbour pairs and is more robust to noise.
- *Weaknesses:* structures present in only one image (artefacts, noise) disturb it; it can lock onto surrounding structures.

> **[Figure to add]** `figures/mind.png` — local patch → self-similarity with neighbouring patches → descriptor → descriptor matching.

**Normalized gradient fields (NGF)** — Haber & Modersitzki 2006

- *Information used:* the direction of the intensity gradient at each voxel, normalized in magnitude.
- *How it aligns:* gradient directions of the two images become parallel or anti-parallel, so only edge position and orientation matter.
- *Weaknesses:* sensitive to noise; edges present in only one image count equally.

| Loss | Compares | Spatial information | Inverted contrast | Watch out for |
| --- | --- | --- | --- | --- |
| MI / NMI | joint intensity distribution | none | works | dominated by large structures, local optima |
| MIND / MIND-SSC | local self-similarity pattern | local | works | structures in only one image |
| NGF | gradient direction | edges | works | noise |

### 4.2 Learning-based multimodal registration

| Method | Idea | Labels | Risk |
| --- | --- | --- | --- |
| MI / MIND as unsupervised loss | train a VoxelMorph-type network with a multimodal similarity | none | a wrong loss trains a wrong network |
| Translation + monomodal loss | CycleGAN (2017) / CUT (2020) translate cine to DTI-like images, then NCC | none (unpaired) | translation can move or invent structures |
| Contrastive shared representation | CoMIR (2020): patches at the same position close, others far | aligned pairs needed | misaligned pairs teach the misalignment |
| Synthetic training | SynthMorph (2022): random-contrast images generated from label maps | label maps only | gap between synthetic and real images |
| General vision features | DINO-Reg (2024): DINOv2 features as similarity, no training | none | low-resolution features |
| Registration foundation models | multiGradICON (2024) applied as is | none | inputs outside the training distribution |
| Weak supervision | Dice between labels of both modalities during training | training labels | **not allowed in this challenge** (manual DTI masks are evaluation-only) |

**Encoder design.** A weight-shared (Siamese) encoder assumes both inputs share an intensity system. For multimodal input, use modality-specific encoders or separate the first layers. A network pre-trained on monomodal data (such as ACDC) tends to read modality differences as misalignment.

### 4.3 Check the loss before training

Because an unsupervised network can only follow its loss, check a new loss before training with it:

1. Prepare a state known to be better aligned (for example label-to-label registration on the development set) and the starting state.
2. Check that the loss scores the better state as better in most subjects, and that the loss value correlates with Dice across subjects.
3. Perturb the better state (shift, rotate) and check that the loss has its minimum near it.
4. Optimize the loss directly per subject (instance optimization) to see the best result it can lead to.

Only losses that pass these checks are worth training a network with. Labels are used here only to analyse the loss, never inside it.

---

## 5. Practical tips for cine–DTI registration

**Geometry**

- Build the DTI geometry from the **original DICOM headers**, not from the toolbox's map DICOMs. `script_batch_DICOM_KM.m` copies the first header to every slice, adds only 1 mm per slice to the position and does not update PixelSpacing for the 256 grid.
- Map the 256-grid `.mat` outputs to the 128 DICOM grid with **u = 2x in 0-based indexing** (Python). In MATLAB's 1-based indexing this is u = 2x − 1. A one-index error shifts the mask by 1.17 mm.
- Match toolbox slices to DICOM slices by **SliceLocation** (the toolbox sorts by it).
- Some legacy cine NIfTIs were converted with the affine of the last file for the whole volume, which reverses the slice direction. Use the corrected copies or the provided conversion script; do not fix it by hand.
- Check one overlay per subject on the **trace** image, where the myocardial ring is easiest to see.

<!-- TODO: provide the corrected-geometry loader / conversion script. -->

**Phase and frame**

- For every slice, take the cine frame nearest to the DTI trigger delay. The per-slice RR interval in the original headers is enough to compute this.
- Do not use the ED frame: the phase difference becomes registration error.

**Direction**

- Keep **DTI as fixed** and warp cine. The tensor is never warped, so no tensor reorientation is needed, and evaluation happens on the original DTI slices.
- If DTI must be moved into cine space later, the tensors must be reoriented (finite strain, or preservation of principal direction).

**A typical pipeline**

| Stage | Purpose | Transformation |
| --- | --- | --- |
| 1 | Global position | 3D rigid, with several starting positions to avoid local optima; a dilated cine heart mask helps focus on the heart |
| 2 | Slice-wise offsets (different breath-holds) | slice-wise 2D rigid |
| 3 | Small size and shape differences (phase, partial volume, EPI distortion) | slice-wise 2D affine, ideally with constrained parameters |
| 4 | Remaining anatomical differences | deformable (B-spline or dense field), strongly regularized |
| 5 | Evaluation | Dice, contour distance, HD95, HA difference |

Go to the next stage only if its loss passes the check in Section 4.3. The more parameters a stage has, the more easily a weak multimodal loss pulls it to a wrong solution.

**Data hygiene**

- Two subject IDs in the main cohort (serial_102 and serial_129) are the same person. They are already on the same side of the fixed development/test split; keep them together in any fold you create.
- Cine labels use 1 = LV, 2 = MYO, 3 = RV (different from ACDC).
- DTI myocardium masks are **manual** and are the evaluation reference. Never use them in the loss, as input or for tuning.

**Evaluation**

- Main metric: myocardial Dice on the 5 original DTI slices against the manual DTI mask.
- Also report endocardial and epicardial contour distance (mm) and HD95.
- Because HA depends on the contours, also compare HA computed with the transferred contours versus the manual ones (within the same slice), and relate the difference to the effect of a one-pixel dilation or erosion of the manual mask.
- Label-to-label registration gives an upper bound for each transformation class; it is a reference, not a method.

<!-- TODO: specify the grid of the one-pixel reference (256 or 128) and how the cine mask is resampled onto the DTI slices (nearest neighbour or interpolated probability with a 0.5 threshold). -->

> **[Figure to add]** `figures/pipeline_overlay.png` — header-only vs stage 1 vs stage 2 cine contours on the trace image.
