> Historical record. Quantitative claims and implementation assumptions are unvalidated; read [the integration erratum](ARCHIVE_STATUS.md) before use. The original wording below is retained for provenance.

# Phase 1 Spectral Score Derivation & Pre-Implementation Gate

Prepared: 17 November 2026 (`codex/endoscopy-pilot`, `@Gemini` open decision)

---

## 1. Why Diff-FVR / PoU-FVR Volume Projection Does Not Transfer Directly

In biplanar X-ray Diff-FVR, detector intensity approximates line-integral CT attenuation:
$$I_{\text{X-ray}}(u,v) = \int_{L(u,v)} \mu(\mathbf{x})\,ds,$$
so by the 3D Fourier Projection-Slice Theorem, an orthographic slice of $\widehat{\mu}(\mathbf{k})$ yields exact superposition of all anterior and posterior structures along the ray.

In monocular laparoscopic liver imaging:
1. **First-surface visibility & self-occlusion:** Opaque parenchyma occludes posterior surfaces, dorsal ridge segments, and overlapping lobes. Central-slice projection sums front and back curves identically, corrupting silhouette and ridge geometry under self-occlusion or $>30\%$ partial visibility.
2. **Extreme wide-angle perspective:** With focal length $f \approx 952\text{ px}$ ($1920\times 1080$ sensor, $\text{HFOV} \approx 90^\circ$) and liver dimensions $\sim 170\text{--}215\text{ mm}$ at working distances $Z \in [120, 280]\text{ mm}$, front-to-back depth magnification spans $1.6\times\text{--}3.0\times$, violating orthographic projection-slice geometry even more strongly than compact C-arms.
3. **Cross-modality gap:** Laparoscopic RGB pixels encode albedo, specular reflections, surgical smoke, blood, and instruments rather than linear X-ray attenuation. Thus, registration targets anatomical cues (`Ligament`, `Ridge`, `Silhouette` curves/masks) rather than grayscale intensity.

**Conclusion 1 (Pre-Implementation Rejection of 3D FVR Slicing):** Raw 3D Fourier central-slice rendering of surface or curve volumes is **rejected** for endoscopic registration.

---

## 2. Candidate Spectral Screening Formulation (What We Actually Test in Phase 3)

Given a rigid pose $(\mathbf{R}_b, \mathbf{t}_b) \in \mathrm{SE}(3)$ and calibrated camera intrinsics $\mathbf{K}$:

- **Visible Curve / Silhouette Semantic Representation:**
  Let $\mathcal{C}_{3D}^{(c)}$ ($c \in \{\text{lig}, \text{ridge}\}$) be 3D anatomical polylines and $\mathcal{S}_{2D}(\mathbf{R}_b, \mathbf{t}_b)$ be the view-dependent occluding silhouette edges derived from front/back-face normals of mesh $M=(V,F)$, **visibility-culled** against a forward triangle depth buffer $Z_{\text{buf}}(u,v)$.

Now compare three candidate scoring strategies for $B$ coarse poses at downsampled resolution $h \times w$ (e.g., $192 \times 108$, $1/10$ scale, or $384 \times 216$, $1/5$ scale):

### Arm A — Reference Differentiable Geometric Refinement (`PyTorch` Soft-Curve Baseline)
Follows the P2ILF Team NCT paradigm (`PyTorch3D` weighted curve MSE, adapted to our CPU PyTorch pinhole + visibility-culled differentiable renderer):
$$\mathcal{L}_{\text{ref}}(\mathbf{R}, \mathbf{t}) = \sum_{c \in \{\text{lig}, \text{ridge}, \text{sil}\}} \alpha_c \, \frac{1}{|V_c(\mathbf{R}, \mathbf{t})|} \sum_{i \in V_c} D_{\sigma}^{(c)}\!\big(\pi(\mathbf{K}, \mathbf{R}\mathbf{p}_i + \mathbf{t})\big) + \alpha_{\text{sil}}\,\mathcal{L}_{\text{sil}}(\mathbf{R}, \mathbf{t}),$$
where $D^{(c)}$ is a smooth 2D Euclidean distance field / blurred curve distance map evaluated differentiably wrt $\mathrm{SE}(3)$ twist parameters $(\boldsymbol{\omega}, \mathbf{t})$ via exact $\mathrm{SO}(3)$ matrix exponential.

### Arm B — Cheap Geometric Screen + Same Refinement
1. Evaluate cheap coarse candidate poses $(\mathbf{R}_b, \mathbf{t}_b)$ via **pure visibility-free or normal-culled landmark projection** against a precomputed multi-scale 2D Euclidean Distance Transform (EDT) $D^{(c)}$ ($\mathcal{O}(B \cdot M_{\text{lm}})$ multiply-adds, **no rasterization, no FFT**), optionally paired with Team NCT's 2D–3D ligament centroid alignment heuristic when ligament is visible.
2. Retain top-$K$ candidates and run the **exact same Arm A refinement**.

### Arm C — Spectral Translation-Marginalized Screening + Same Refinement
Suppose one tries a **2D Fourier representation** specifically to marginalize in-plane camera translation $(t_x, t_y)$ per sampled $(R_b, t_{z,b})$ candidate:

1. For candidate rotation + depth $(\mathbf{R}_b, t_{z,b})$ centered on the optical axis ($\mathbf{t}_0 = (0, 0, t_{z,b})^T$), splat the visibility-culled projected curves onto coarse grids $C_b^{(c)} \in \mathbb{R}^{h \times w}$.
2. Compute the band-limited Parseval cross-correlation map across all $(u, v)$ shifts simultaneously:
   $$S_{\text{FFT}}(b; \Delta u, \Delta v) = \mathcal{F}_{2D}^{-1}\!\left(\sum_{c} \alpha_c \, W_{\sigma}(\mathbf{k})\, \widehat{C_b^{(c)}}(\mathbf{k})\, \overline{\widehat{T^{(c)}}(\mathbf{k})}\right), \qquad W_\sigma(\mathbf{k}) = e^{-2\pi^2 \sigma^2 \|\mathbf{k}\|^2}.$$
3. Recover the optimal in-plane pixel shift $(\Delta u^*, \Delta v^*) = \arg\max S_{\text{FFT}}$, convert back to physical translation offset $\Delta t_x = \Delta u^* \bar{Z} / f'_x,\; \Delta t_y = \Delta v^* \bar{Z} / f'_y$, rank candidates by normalized $S_{\text{FFT}}$ peak, and refine top-$K$ with **the exact same Arm A refinement**.

**Mathematical caveat predicted before running code:**
1. By Parseval's Theorem, evaluating $S_{\text{FFT}}$ at zero shift equals Gaussian-blurred spatial NCC ($\langle G_\sigma * C_b, G_\sigma * T\rangle$) plus **overhead** of 2D splatting + 2D FFT (`O(h w log(h w))`), whereas a **precomputed 2D EDT** scores a pose in `O(M_lm)` with zero grid splatting!
2. Thus, **Arm C can only beat Arm B if searching $(t_x, t_y)$ globally via FFT shift marginalization rescues large translational / occluded basins where Arm B's fixed candidates + centroid heuristic fail** — and even then, that uses standard 2D FFT template cross-correlation (not 3D Fourier slice rendering), so novelty must be judged strictly against Arm B!

---

## 3. Pre-Declared Go / No-Go Decision Rule for Phase 3

- **GO (Retain spectral screen for Phase 4 patient-split simulation):** Only if Arm C achieves **both**:
  1. Higher or non-inferior success rate ($\le 20\text{ px}$ RPE & $\le 5\text{ mm}$ held-out 3D TRE) vs. Arm B across stratified translation/occlusion/partial-visibility initializations; AND
  2. Total wall-clock time (including coarse rasterization + FFTs + refinement) is $\ge 1.5\times$ faster than Arm A and faster than or strictly more accurate than Arm B at matched budget.
- **NO-GO (Reject spectral branch honestly & retain geometric baseline):** If Arm B (direct visibility/normal-culled 3D->2D point projection on precomputed EDT + Arm A refinement) equals or outperforms Arm C in retention, accuracy, or matched wall-time, **terminate the spectral branch** per Phase 3 and record the negative finding clearly.
