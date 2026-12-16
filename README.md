<div align="center">

<img src="docs/images/hero-banner.jpg" alt="RehabRise — On-Device Kinematic Analysis & Gentle Recovery" width="100%" />

<br />

<h3>A privacy-first home exercise guidance, 3D pose coaching &amp; kinematic analysis PWA</h3>
<p><em>Built as <strong>RehabRise</strong> (<code>Joints-and-Giggles</code>) — combining Clerk private movement profiles, symptom-aware Gemini suggestions, an interactive Three.js 3D landing studio, browser-side 23-class ONNX form coaching (<code>RehabFormNet</code>), and Physio-Vision kinematic video analysis.</em></p>

<p>
  <a href="https://joints-and-giggles.vercel.app/">
    <img src="https://img.shields.io/badge/LIVE_WEBSITE-joints--and--giggles.vercel.app-367965?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Website" />
  </a>
  <a href="https://github.com/S-Chiranjeevi/Joints-and-Giggles">
    <img src="https://img.shields.io/badge/GitHub-Joints--and--Giggles-183832?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repository" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Node.js-20%2B-367965?style=flat-square&logo=node.js&logoColor=white" alt="Node.js 20+" />
  <img src="https://img.shields.io/badge/Vite-7.1-235e4c?style=flat-square&logo=vite&logoColor=white" alt="Vite" />
  <img src="https://img.shields.io/badge/Express-5.1-183832?style=flat-square&logo=express&logoColor=white" alt="Express" />
  <img src="https://img.shields.io/badge/MediaPipe-Tasks_Vision-367965?style=flat-square&logo=google&logoColor=white" alt="MediaPipe Tasks Vision" />
  <img src="https://img.shields.io/badge/ONNX_Runtime-Web_WASM-235e4c?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime Web" />
  <img src="https://img.shields.io/badge/Three.js-3D_Kinematics-183832?style=flat-square&logo=threedotjs&logoColor=white" alt="Three.js" />
  <img src="https://img.shields.io/badge/Clerk-Private_Metadata-6C47FF?style=flat-square&logo=clerk&logoColor=white" alt="Clerk" />
  <img src="https://img.shields.io/badge/Gemini-Safety_Filtered-4285F4?style=flat-square&logo=googlegemini&logoColor=white" alt="Google Gemini" />
</p>

<p>
  <a href="#-live-deployment">Live Demo</a> &nbsp;·&nbsp;
  <a href="#-core-capabilities">Features</a> &nbsp;·&nbsp;
  <a href="#-rehabformnet-23-class-onnx-form-coach">RehabFormNet ONNX</a> &nbsp;·&nbsp;
  <a href="#-physio-vision-kinematic-analysis">Kinematic Analysis</a> &nbsp;·&nbsp;
  <a href="#%EF%B8%8F-architecture--privacy-design">Architecture</a> &nbsp;·&nbsp;
  <a href="#-run-locally">Run Locally</a> &nbsp;·&nbsp;
  <a href="#-deploy-to-vercel">Deploy to Vercel</a>
</p>

</div>

<img src="docs/images/pulse-divider.svg" alt="Section divider" width="100%" />

## 🌐 Live Deployment

> [!TIP]
> **Try the live web app now:** [**https://joints-and-giggles.vercel.app/**](https://joints-and-giggles.vercel.app/)
>
> Live camera pose landmarks, 23-class ONNX form inference (`onnxruntime-web`), and uploaded video analysis run **100% locally in your browser** — no camera frames or video files ever leave your device. Also installable as a **Progressive Web App (PWA)**.

---

## ✨ Core Capabilities

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🎥 Live 3D Pose + 23-Class AI Form Coach</h3>
      <p>Real-time <strong>MediaPipe Pose Landmarker</strong> paired with <strong>RehabFormNet</strong> (<code>onnxruntime-web</code> WASM):</p>
      <ul>
        <li><strong>23-Class Auto-Detection:</strong> Recognizes upper-body, lower-body, core &amp; mobility exercises locally</li>
        <li><strong>Live Form Scoring &amp; Fault Cues:</strong> Detects excessive trunk lean, tempo instability, asymmetry, shallow ROM, knee/elbow faults</li>
        <li><strong>Gentle Mobility Cues:</strong> Supports seated shoulder lifts and cervical head turns/tilts</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🩺 Physio-Vision Video Analysis</h3>
      <p>Upload recorded exercise videos (<code>.mp4</code>, <code>.mov</code>, <code>.webm</code>) for instant biomechanical breakdown:</p>
      <ul>
        <li><strong>30-D Feature Extraction:</strong> Knee, hip, spine, shoulder angles, FFT motion tempo, and sway</li>
        <li><strong>Random Forest Classifier:</strong> Browser-ported multi-tree ensemble outputs per-class vote scores</li>
        <li><strong>Estimated Movement Metrics &amp; History:</strong> Reps, primary ROM, left-right range score, smoothness estimate, plus local history</li>
        <li><strong>HTML Movement Report:</strong> One-click download of a standalone <code>kinematic-report-*.html</code> summary</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🦴 Three.js 3D Landing Studio &amp; PWA</h3>
      <p>Interactive 3D biomechanics showcase before sign-in plus installable PWA support:</p>
      <ul>
        <li><strong>Hero 3D Kinematic Rig:</strong> Articulated figure animating Squat, Lunge, Balance &amp; Wall Walk with X-Ray Vectors</li>
        <li><strong>3D Joint Goniometer:</strong> Interactive angle explorer for Knee Flexion, Shoulder Elevation &amp; Cervical Rotation</li>
        <li><strong>Installable PWA:</strong> Offline app shell plus on-demand caching for the ONNX model and WASM after first use (<code>public/sw.js</code>)</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🤖 Consent-Gated Symptom-Aware Gemini</h3>
      <p>Safety-first AI exercise planning via <code>POST /api/recommend</code> &amp; Clerk private metadata:</p>
      <ul>
        <li>Stores goals, affected joints, injury/medical history, surgery status &amp; discomfort in Clerk <strong>private metadata</strong></li>
        <li>Filters affected regions, seated/no-floor constraints, and intensity caps before Gemini sees the catalog</li>
        <li>Triggers a <strong>Clinician Review</strong> guardrail for moderate/severe pain, recent surgery, or red-flag symptoms</li>
      </ul>
    </td>
  </tr>
</table>

<img src="docs/images/pulse-divider.svg" alt="Section divider" width="100%" />

## 🧠 RehabFormNet: 23-Class ONNX Form Coach

Trained across four public 3D exercise &amp; rehabilitation pose datasets mapped into a unified 16-joint 3D anatomical skeleton (`+X = Left`, `+Y = Up`, `+Z = Forward`) matching MediaPipe Pose `worldLandmarks`:

The deployed `RehabFormNet` is a residual temporal convolution network (ResTCN) with a biomechanical feature branch and separate exercise, form-correctness, and fault outputs. It is not an ST-GCN. It consumes 60-frame sequences of 122 pose-derived features.

- **[REHAB24-6](https://zenodo.org/records/13305826)** (`3d_joints.zip`, `Segmentation.csv` — academic/non-commercial research)
- **[IntelliRehabDS](https://zenodo.org/records/4610859)** (`IRDS_SkeletonData.zip` — CC BY 4.0)
- **[UI-PRMD](https://zenodo.org/records/23104965)** (`UI_PRMD_Segmented.zip`, `UI_PRMD_Incorrect_Segmented.zip` — PDDL 1.0)
- **[MM-Fit](https://mmfit.github.io/)** (`w00`–`w20` Human3.6M 3D poses &amp; workout labels)

| Validation Metric (Subject-Disjoint 5-Fold OOF · `12,520` clips) | Score |
| :--- | :--- |
| **Overall Exercise Recognition (23 Classes)** | **`95.7%`** (`98.0%` MM-Fit · `97.9%` REHAB24-6 · `94.7%` UI-PRMD · `89.3%` IntelliRehabDS) |
| **Dataset-labeled Form Correctness (`5,605` labeled reps)** | **`84.8%` acc** · **`83.0%` bal. acc** · **`0.909` ROC-AUC** |
| **Form Fault Attribution (ROC-AUC)** | `excessive_trunk_lean` `0.871` · `tempo_instability` `0.863` · `asymmetry` `0.863` · `shallow_rom` `0.786` |

These are reported subject-disjoint cross-validation results on the listed datasets, not an independent clinical study or a guarantee for every webcam, pose, or lighting setup. The repository does not include the source archives or saved evaluation artifacts, so those figures cannot be reproduced from a fresh checkout alone. Exercise percentages shown by the app are raw model scores or Random Forest vote shares, not calibrated probabilities.

<details>
<summary><strong>📋 Covered 23 Model Classes &amp; Training / ONNX Export Instructions</strong></summary>

**Covered classes:** `squat`, `forward_lunge`, `side_lunge`, `push_up`, `shoulder_abduction`, `shoulder_flexion`, `bilateral_front_raise`, `shoulder_scaption`, `elbow_flexion`, `arm_vw`, `shoulder_extension`, `shoulder_rotation`, `shoulder_press`, `tricep_extensions`, `dumbbell_rows`, `situps`, `jumping_jacks`, `leg_abduction`, `side_tap`, `high_knee_march`, `sit_to_stand`, `straight_leg_raise`, and `resting_idle` (plus landmark tracking for `shoulder-rolls` and `neck-range`).

Place the dataset archives inside `.training-data/` (`3d_joints.zip`, `Segmentation.csv`, `IRDS_SkeletonData.zip`, `UI_PRMD_Segmented.zip`, `UI_PRMD_Incorrect_Segmented.zip`, `mm-fit/w00..w20`) and run:

```powershell
python -m pip install torch scipy scikit-learn onnx onnxscript
python ml/prepare_datasets.py
python ml/train_form_model.py --epochs 26
node ml/verify_onnx.mjs
```

`ml/train_form_model.py` exports `public/models/rehab_form_model.onnx` and `public/models/form_reference.json` for browser-side `onnxruntime-web` WASM inference (while `ml/artifacts/` checkpoints remain excluded from Git).

</details>

<img src="docs/images/pulse-divider.svg" alt="Section divider" width="100%" />

## 📊 Physio-Vision Kinematic Analysis

<div align="center">
  <img src="docs/images/kinematic-analysis-preview.jpg" alt="Physio-Vision Video & Pose Analysis Dashboard Preview" width="92%" />
</div>

<br />

For uploaded video files (`.mp4`, `.mov`, `.webm`), the client-side kinematic engine (`src/kinematics/`) runs the **Physio-Vision** 30-dimensional feature pipeline and Random Forest classifier offline in the browser.

<div align="center">
  <img src="docs/images/exercise-modes-strip.jpg" alt="Supported Kinematic Exercise Modes: Squat, Forward Lunge, Single-Leg Balance, Wall Walk" width="96%" />
</div>

<br />

| Exercise Class | Internal Key | Primary Metric &amp; ROM | Rep Detection Rule | Movement Summary |
| :--- | :--- | :--- | :--- | :--- |
| **Squat** | `squat` | Max L/R knee-angle range (`°`) | Hysteresis (`< 125°` → `> 155°`) | Estimated reps, ROM, left-right range score, smoothness estimate |
| **Forward Lunge** | `forward_lunge` | Max L/R knee-angle range (`°`) | Hysteresis (`< 120°` → `> 155°`) | Estimated reps, ROM, left-right range score, smoothness estimate |
| **Single-Leg Balance** | `single_leg_balance` | No balance score is computed | Static hold (`0` reps) | No primary ROM, symmetry, or balance score is claimed |
| **Wall Walk / Overhead Reach** | `wall_walk` | Max L/R shoulder-angle range (`°`) | Hysteresis (`< 30°` → `> 65°`) | Estimated reps, shoulder ROM, left-right range score |

<details>
<summary><strong>📐 Inspect the 30-Dimensional Feature Vector &amp; Metric Details</strong></summary>

1. **Frame Sampling (`src/main.js`):** Uploaded videos are decoded locally and sampled at `8–15 FPS` (`Math.min(15, Math.max(8, Math.round(180 / duration)))`).
2. **30 Spatio-Temporal Features (`src/kinematics/classifier.js`):**
   - **Joint Angle Stats (`12`):** Mean &amp; standard deviation of left/right knee (`4`), left/right hip (`4`), spine inclination (`2`), and best-side shoulder flexion (`2`)
   - **Range of Motion (`6`):** Left/right knee ROM (`2`), left/right hip ROM (`2`), spine ROM (`1`), and min-knee range (`1`)
   - **Postural Stability &amp; Reach (`7`):** Hip center X/Y sway (`2`), left/right wrist elevation (`2`), wrist asymmetry (`1`), hip vertical bounce (`1`), and arm-raised frame ratio (`1`)
   - **Temporal &amp; Coordination (`5`):** Dominant frequency via DFT (`motion_tempo_hz`), L/R knee correlation, mean trunk lean, knee-to-hip motion ratio, and clip duration (`5`; total `30` indices `0..29`)
3. **Movement Metrics (`src/kinematics/metrics.js`):**
   - **Left-right range score (`0–100%`):** `100 × (1 − |ROM_L − ROM_R| / max(ROM_L, ROM_R))`; omitted when both sides move less than 5°.
   - **Smoothness estimate (`0–100`):** An empirical normalized mapping of RMS angular jerk (`deg/s³`) over time: `round(100 × exp(−rmsJerk / 5000))`; omitted for clips with less than 5° movement.
   - The video pipeline measures angles from 2D image landmarks and corrects horizontal scale using the source video aspect ratio. Values are camera-view estimates, not clinical goniometry. Primary-movement landmark coverage below 50% or a movement range below 5° suppresses the rep count and primary ROM rather than presenting unreliable values.
   - The 2D pipeline leaves rep counts unavailable for jumping jacks, sit-ups, shoulder rotations, and shoulder rolls because their movement cycles are not measured reliably by its current angle rules. Static balance has no ROM or smoothness score.

</details>

<img src="docs/images/pulse-divider.svg" alt="Section divider" width="100%" />

## 🏗️ Architecture &amp; Privacy Design

<div align="center">
  <img src="docs/images/architecture-privacy-flow.jpg" alt="Hybrid Architecture: 100% On-Device Browser Edge & Consent-Gated Cloud API" width="94%" />
</div>

<br />

```mermaid
flowchart LR
    subgraph Browser["🖥️ 100% On-Device (Browser Edge)"]
        direction TB
        V["Webcam Stream / Video (.mp4, .mov, .webm)"] --> MP["MediaPipe PoseLandmarker Lite<br/>(33 Landmarks · GPU/CPU)"]
        MP --> ONNX["RehabFormNet ONNX (23 Classes)<br/>& 30-D Kinematic Extractor"]
        ONNX --> RPT["Live Form Cues, Three.js 3D Studio &<br/>Downloadable HTML Report"]
    end

    subgraph Cloud["☁️ Vercel Functions + Express API (server.js)"]
        direction TB
        CFG["GET /api/config<br/>Clerk Publishable Key"]
        PRF["GET / PUT /api/profile<br/>Clerk Private Metadata"]
        REC["POST /api/recommend<br/>Rate Limit + Symptom Gate"]
        FLT["Region Filter &<br/>Clinician Review Check"]
        GEM["Google Gemini<br/>(Symptom-Safe Exercise Catalog)"]
        REC --> FLT --> GEM
    end

    Browser -- "Consent Checkbox Checked<br/>(No Video Sent)" --> REC
    Browser <--> PRF
    Browser --> CFG

    style Browser fill:#f7f8f4,stroke:#367965,stroke-width:2px,color:#183832
    style Cloud fill:#fffaf2,stroke:#d3a060,stroke-width:2px,color:#183832
    style MP fill:#eaf1dc,stroke:#367965,color:#183832
    style ONNX fill:#eaf1dc,stroke:#367965,color:#183832
    style GEM fill:#eef4e8,stroke:#235e4c,color:#183832
```

<details>
<summary><strong>📁 Project Structure &amp; API Endpoints</strong></summary>

```text
Joints-and-Giggles/
├── api/                           # Vercel Serverless Function wrappers
│   ├── config.js                  # Routes GET /api/config -> server.js
│   ├── profile.js                 # Routes GET/PUT /api/profile -> server.js
│   └── recommend.js               # Routes POST /api/recommend -> server.js
├── docs/images/                   # README visual assets & SVG dividers
├── ml/                            # PyTorch / ONNX training & dataset preparation scripts
├── public/
│   ├── icons/                     # PWA icons (192, 512, maskable, Apple touch)
│   ├── models/                    # rehab_form_model.onnx & form_reference.json
│   ├── manifest.webmanifest       # PWA manifest
│   └── sw.js                      # PWA service worker
├── scripts/
│   ├── copy-ort-wasm.mjs          # Copies onnxruntime-web WASM assets predev/prebuild
│   └── generate-pwa-icons.mjs     # PWA icon generator
├── src/
│   ├── kinematics/
│   │   ├── classifier.js          # 30-D feature extraction & Random Forest inference
│   │   ├── exercise_classifier.js # Exported decision-tree ensemble weights
│   │   └── metrics.js             # Camera ROM estimates, range score, jerk smoothness & rep counters
│   ├── three/
│   │   └── biomechanicsScene.js   # Three.js 3D kinematic rig & interactive joint goniometer
│   ├── formCoach.js               # 23-class form cues & reference percentile checks
│   ├── onnxCoach.js               # onnxruntime-web WASM session runner
│   ├── poseFeatures.js            # 16-joint 3D skeleton normalization & feature builders
│   ├── landing.css                # Landing page & 3D studio styles
│   └── main.js                    # Landing + Clerk UI, live/video MediaPipe + ONNX, PWA & reports
├── index.html                     # Landing page + dashboard markup
├── styles.css                     # Dashboard & PWA banner styles
├── server.js                      # Express API, Clerk metadata sync & Gemini safety guardrails
├── vercel.json                    # Vercel Vite build & PWA headers config
├── vite.config.js                 # Dev /api proxy + WASM/ONNX asset includes
├── package.json                   # Dependencies & dev/build scripts
└── .env.example                   # Environment variable template
```

| Endpoint | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /api/config` | Public | Returns `clerkPublishableKey` for dynamic frontend Clerk initialization |
| `GET /api/profile` | Clerk Bearer | Reads `rehabProfile` from the signed-in user's Clerk `privateMetadata` |
| `PUT /api/profile` | Clerk Bearer | Validates and persists goals, affected joints, injury/surgery history, and pain level |
| `POST /api/recommend` | Clerk Bearer | Enforces consent, rate limiting, symptom/region filtering, clinician-review rules, and Gemini JSON generation |

</details>

<img src="docs/images/pulse-divider.svg" alt="Section divider" width="100%" />

## 🚀 Run Locally

> [!IMPORTANT]
> Requires **Node.js 20+** and development API keys from **Clerk** and **Google AI Studio** (Gemini).

```bash
# 1. Clone the repository
git clone https://github.com/S-Chiranjeevi/Joints-and-Giggles.git
cd Joints-and-Giggles

# 2. Configure environment variables
cp .env.example .env
# Add GEMINI_API_KEY, CLERK_SECRET_KEY, and VITE_CLERK_PUBLISHABLE_KEY

# 3. Install dependencies
npm install

# 4. Copy ONNX WASM assets and start Vite + Express concurrently
npm run dev
```

1. Open the local **Vite URL** printed in your terminal (the Vite dev server proxies `/api/*` requests to Express on port `3000`).
2. In your **Clerk Dashboard**, add that local URL to the development instance's **allowed origins**.

---

## ☁️ Deploy to Vercel

The project builds the Vite frontend into `dist/` and routes `/api/config`, `/api/profile`, and `/api/recommend` through Vercel Functions backed by the Express handlers in `server.js`.

- **Production URL:** [**https://joints-and-giggles.vercel.app/**](https://joints-and-giggles.vercel.app/)
- **Required Vercel Environment Variables:**
  - `VITE_CLERK_PUBLISHABLE_KEY` — Clerk publishable key for the target environment
  - `CLERK_SECRET_KEY` — Matching Clerk secret key from the same instance
  - `GEMINI_API_KEY` — Google AI Studio API key for exercise suggestions

> [!CAUTION]
> **Security Hygiene:** `.env` is ignored by Git. Never commit real API keys to source code, screenshots, or public repositories. Remember to add `https://joints-and-giggles.vercel.app` to your Clerk instance's allowed origins and redeploy after updating environment variables.

---

## ⚠️ Demo Limitations &amp; Safety

> [!WARNING]
> **Student Prototype · Not Medical Advice**
> This application is **not** a medical device or a substitute for assessment, diagnosis, or supervision by a licensed physiotherapist.

- **Use Fictional Data:** All movement profiles, AI form cues, and exercise suggestions are experimental and unvalidated. Use fictional details for class demonstrations, and do not submit real patient records without reviewing security, retention, and consent requirements for Clerk and Google Gemini.
- **Safety Guardrails:** Server-side checks (`server.js`) filter out exercises targeting affected joints, respect seated/no-floor constraints, and escalate to a clinician-review response when moderate/severe discomfort, recent surgery, or red-flag symptoms are detected.
- **2D / Browser Pose Constraints:** Camera and video metrics depend on lighting, framing, clothing, and camera angle. Estimates do not measure internal/external shoulder rotation with clinical precision; head turn and tilt values are approximate.

---

<div align="center">

<sub>Built by <strong>S-Chiranjeevi</strong> &amp; <strong>skandakn</strong> · Deployed at <a href="https://joints-and-giggles.vercel.app/">joints-and-giggles.vercel.app</a></sub>

</div>
