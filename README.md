<div align="center">

<img src="docs/images/hero-banner.jpg" alt="RehabRise — On-Device Kinematic Analysis & Gentle Recovery" width="100%" />

<br />

<h3>A privacy-first home exercise guidance & biomechanical kinematic analysis web app</h3>
<p><em>Built as <strong>RehabRise</strong> (<code>Joints-and-Giggles</code>) — combining Clerk private movement profiles, safety-filtered Gemini suggestions, live MediaPipe 3D pose cues, and browser-side Physio-Vision kinematic video analysis.</em></p>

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
  <img src="https://img.shields.io/badge/Three.js-3D_Kinematics-183832?style=flat-square&logo=threedotjs&logoColor=white" alt="Three.js" />
  <img src="https://img.shields.io/badge/Clerk-Private_Metadata-6C47FF?style=flat-square&logo=clerk&logoColor=white" alt="Clerk" />
  <img src="https://img.shields.io/badge/Gemini-Safety_Filtered-4285F4?style=flat-square&logo=googlegemini&logoColor=white" alt="Google Gemini" />
</p>

<p>
  <a href="#-live-deployment">Live Demo</a> &nbsp;·&nbsp;
  <a href="#-core-capabilities">Features</a> &nbsp;·&nbsp;
  <a href="#-physio-vision-kinematic-analysis">Kinematic Analysis</a> &nbsp;·&nbsp;
  <a href="#%EF%B8%8F-architecture--privacy-design">Architecture</a> &nbsp;·&nbsp;
  <a href="#-run-locally">Run Locally</a> &nbsp;·&nbsp;
  <a href="#-deploy-to-vercel">Deploy to Vercel</a> &nbsp;·&nbsp;
  <a href="#%EF%B8%8F-demo-limitations--safety">Disclaimer</a>
</p>

</div>

<img src="docs/images/pulse-divider.svg" alt="Section divider" width="100%" />

## 🌐 Live Deployment

> [!TIP]
> **Try the live web app now:** [**https://joints-and-giggles.vercel.app/**](https://joints-and-giggles.vercel.app/)
>
> Video and webcam pose processing run **100% locally in your browser** — no camera frames or uploaded videos are transmitted to any server.

---

## ✨ Core Capabilities

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🎥 Live Pose Session (On-Device)</h3>
      <p>Real-time <strong>MediaPipe Pose Landmarker</strong> tracking directly in the browser with GPU acceleration and automatic CPU fallback:</p>
      <ul>
        <li><strong>Auto-Classify Mode:</strong> Detects Squat, Forward Lunge, Single-Leg Balance, or Wall Walk in real time</li>
        <li><strong>Seated Arm Raise:</strong> Tracks 3D shoulder flexion &amp; elbow bend angles with rep counting</li>
        <li><strong>Gentle Shoulder Lifts:</strong> Monitors shoulder elevation &amp; tilt symmetry</li>
        <li><strong>Gentle Head Turns:</strong> Estimates cervical turn &amp; head tilt from facial landmarks</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🩺 Physio-Vision Video Analysis</h3>
      <p>Upload recorded exercise videos (<code>.mp4</code>, <code>.mov</code>, <code>.webm</code>) for instant biomechanical breakdown:</p>
      <ul>
        <li><strong>30-D Feature Extraction:</strong> Knee, hip, spine, shoulder angles, FFT motion tempo, and sway</li>
        <li><strong>Random Forest Classifier:</strong> Browser-ported multi-tree ensemble outputs per-class confidence</li>
        <li><strong>Clinical Metrics:</strong> Repetitions, Primary ROM, Bilateral Symmetry, and Smoothness (0–100)</li>
        <li><strong>HTML Clinical Report:</strong> One-click download of a standalone <code>kinematic-report-*.html</code> summary</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🔒 Private Profile &amp; Mood Check-In</h3>
      <p>User-controlled onboarding powered by <strong>Clerk Authentication</strong>:</p>
      <ul>
        <li>Stores goals, affected joints, injury/medical history, surgery status, and pain level in Clerk <strong>private metadata</strong></li>
        <li>Quick daily movement check-in (<code>Tight</code>, <code>Okay</code>, <code>Good</code>, <code>Great</code>) with gentle pacing nudges</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🤖 Consent-Gated Gemini Suggestions</h3>
      <p>Safety-first AI movement suggestions via <code>POST /api/recommend</code>:</p>
      <ul>
        <li>Requires an explicit consent checkbox before any profile fields are sent to Google Gemini</li>
        <li>Automatically removes exercises touching affected regions before Gemini sees the catalog</li>
        <li>Triggers a <strong>Clinician Review</strong> guardrail for moderate/severe pain or recent surgery</li>
      </ul>
    </td>
  </tr>
</table>

<img src="docs/images/pulse-divider.svg" alt="Section divider" width="100%" />

## 📊 Physio-Vision Kinematic Analysis

<div align="center">
  <img src="docs/images/kinematic-analysis-preview.jpg" alt="Physio-Vision Video & Pose Analysis Dashboard Preview" width="92%" />
</div>

<br />

The client-side kinematic engine (`src/kinematics/`) ports the **Physio-Vision** feature pipeline and Random Forest classifier directly into JavaScript so uploaded videos and live webcam windows can be analyzed offline in the browser.

<div align="center">
  <img src="docs/images/exercise-modes-strip.jpg" alt="Supported Kinematic Exercise Modes: Squat, Forward Lunge, Single-Leg Balance, Wall Walk" width="96%" />
</div>

<br />

| Exercise Class | Internal Key | Primary Metric &amp; ROM | Rep Detection Rule | Clinical Output |
| :--- | :--- | :--- | :--- | :--- |
| **Squat** | `squat` | Max L/R Knee ROM (`°`) | Hysteresis (`< 125°` → `> 155°`) | Reps, Knee/Hip ROM, Symmetry, Smoothness |
| **Forward Lunge** | `forward_lunge` | Max L/R Knee ROM (`°`) | Hysteresis (`< 120°` → `> 155°`) | Reps, Knee/Hip ROM, Symmetry, Smoothness |
| **Single-Leg Balance** | `single_leg_balance` | Max L/R Hip ROM (`°`) | Static balance hold (`0` reps) | Hip ROM, L/R Symmetry, Sway &amp; Smoothness |
| **Wall Walk / Overhead Reach** | `wall_walk` | Max L/R Shoulder ROM (`°`) | Inverted hysteresis (`> 120°` → `< 60°`) | Reps, Shoulder ROM, Symmetry, Smoothness |

<details>
<summary><strong>📐 Inspect the 30-Dimensional Feature Vector &amp; Clinical Scoring Details</strong></summary>

1. **Frame Sampling (`src/main.js`):** Uploaded videos are decoded locally and sampled at `8–15 FPS` (`Math.min(15, Math.max(8, Math.round(180 / duration)))`). Live camera auto-classification evaluates rolling buffers once `≥ 30` frames are collected.
2. **30 Spatio-Temporal Features (`src/kinematics/classifier.js`):**
   - **Joint Angle Stats (`12`):** Mean &amp; standard deviation of left/right knee (`4`), left/right hip (`4`), spine inclination (`2`), and best-side shoulder flexion (`2`)
   - **Range of Motion (`6`):** Left/right knee ROM (`2`), left/right hip ROM (`2`), spine ROM (`1`), and min-knee range (`1`)
   - **Postural Stability &amp; Reach (`7`):** Hip center X/Y sway (`2`), left/right wrist elevation (`2`), wrist asymmetry (`1`), hip vertical bounce (`1`), and arm-raised frame ratio (`1`)
   - **Temporal &amp; Coordination (`5`):** Dominant frequency via DFT (`motion_tempo_hz`), L/R knee correlation, mean trunk lean, knee-to-hip motion ratio, and clip duration (`5`; total `30` indices `0..29`)
3. **Clinical Scoring (`src/kinematics/metrics.js`):**
   - **Bilateral Symmetry (`0–100%`):** `100 × (1 − |ROM_L − ROM_R| / max(ROM_L, ROM_R))`
   - **Smoothness (`0–100`):** Normalized exponential mapping of RMS angular jerk (`deg/s³`) over time: `round(100 × exp(−rmsJerk / 5000))`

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
        MP --> KF["30-D Feature Extractor<br/>& Joint Angle Math"]
        KF --> RF["Random Forest Ensemble<br/>(src/kinematics/exercise_classifier.js)"]
        RF --> RPT["Live Cues, Metrics &<br/>Downloadable HTML Report"]
    end

    subgraph Cloud["☁️ Vercel Functions + Express API (server.js)"]
        direction TB
        CFG["GET /api/config<br/>Clerk Publishable Key"]
        PRF["GET / PUT /api/profile<br/>Clerk Private Metadata"]
        REC["POST /api/recommend<br/>Rate Limit + Safety Gate"]
        FLT["Region Filter &<br/>Clinician Review Check"]
        GEM["Google Gemini<br/>(6 Allow-Listed Movements)"]
        REC --> FLT --> GEM
    end

    Browser -- "Consent Checkbox Checked<br/>(No Video Sent)" --> REC
    Browser <--> PRF
    Browser --> CFG

    style Browser fill:#f7f8f4,stroke:#367965,stroke-width:2px,color:#183832
    style Cloud fill:#fffaf2,stroke:#d3a060,stroke-width:2px,color:#183832
    style MP fill:#eaf1dc,stroke:#367965,color:#183832
    style RF fill:#eaf1dc,stroke:#367965,color:#183832
    style GEM fill:#eef4e8,stroke:#235e4c,color:#183832
```

<details>
<summary><strong>📁 Project Structure &amp; API Endpoints</strong></summary>

```text
Joints-and-Giggles/
├── api/                         # Vercel Serverless Function wrappers
│   ├── config.js                # Routes GET /api/config -> server.js
│   ├── profile.js               # Routes GET/PUT /api/profile -> server.js
│   └── recommend.js             # Routes POST /api/recommend -> server.js
├── docs/images/                 # README visual assets & SVG dividers
├── src/
│   ├── kinematics/
│   │   ├── classifier.js        # 30-D feature extraction & Random Forest inference
│   │   ├── exercise_classifier.js # Exported decision-tree ensemble weights
│   │   └── metrics.js           # ROM, bilateral symmetry, jerk smoothness & rep counters
│   ├── three/
│   │   └── biomechanicsScene.js # Interactive Three.js 3D kinematic figure & joint goniometer
│   ├── landing.css              # Landing page & 3D studio styles
│   └── main.js                  # Landing + Clerk UI, webcam/video MediaPipe pipeline & report export
├── index.html                   # Landing page + single-page dashboard markup
├── styles.css                   # Responsive sage-emerald design system
├── server.js                    # Express API, Clerk metadata sync & Gemini safety guardrails
├── vercel.json                  # Vercel Vite build & output config
├── vite.config.js               # Local /api dev proxy to localhost:3000
├── package.json                 # Dependencies & dev/build scripts
└── .env.example                 # Environment variable template
```

| Endpoint | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /api/config` | Public | Returns `clerkPublishableKey` for dynamic frontend Clerk initialization |
| `GET /api/profile` | Clerk Bearer | Reads `rehabProfile` from the signed-in user's Clerk `privateMetadata` |
| `PUT /api/profile` | Clerk Bearer | Validates and persists goals, affected joints, injury/surgery history, and pain level |
| `POST /api/recommend` | Clerk Bearer | Enforces consent, rate limiting (`8/min`), region filtering, clinician-review rules, and Gemini JSON generation |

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

# 4. Start Vite frontend + Express API concurrently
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
  - `GEMINI_API_KEY` — Google AI Studio API key for exercise suggestions *(optional `GEMINI_MODEL`, defaults to `gemini-3.8-flash`)*

> [!CAUTION]
> **Security Hygiene:** `.env` is ignored by Git. Never commit real API keys to source code, screenshots, or public repositories. Remember to add `https://joints-and-giggles.vercel.app` to your Clerk instance's allowed origins and redeploy after updating environment variables.

---

## ⚠️ Demo Limitations &amp; Safety

> [!WARNING]
> **Student Prototype · Not Medical Advice**
> This application is **not** a medical device or a substitute for assessment, diagnosis, or supervision by a licensed physiotherapist.

- **Use Fictional Data:** All movement profiles and suggestions are experimental and unvalidated. Use fictional details for class demonstrations, and do not submit real patient information without reviewing security, retention, and consent terms for Clerk and Google Gemini.
- **Safety Guardrails:** Server-side checks (`server.js`) filter out exercises targeting affected joints and escalate to a clinician-review response when `moderate`/`severe` discomfort, `recent` surgery, or unspecified ligament injuries are reported.
- **2D / Browser Pose Constraints:** Camera and video metrics depend on lighting, framing, clothing, and camera angle. Estimates do not measure internal/external shoulder rotation; head turn and tilt values are approximate.
- **Model Scope:** The earlier presentation's LSTM temporal model is not trained or connected; exercise auto-classification uses the exported Random Forest classifier (`src/kinematics/exercise_classifier.js`).

---

## 📲 Install RehabRise as an App

RehabRise is a Progressive Web App. On a supported browser, open the production site over HTTPS and select **Install app**; on iPhone or iPad, use Safari's **Share → Add to Home Screen** option. The app opens in a standalone window after installation.

On phone-sized screens, workspace navigation moves to a thumb-friendly bottom bar, the dashboard becomes a single column, and form controls and session actions use larger tap targets. The install action stays available from the landing page and workspace header.

The service worker precaches the built app shell and icons, then caches same-origin app assets as they are used. This lets the interface reopen offline after its first successful load. Authentication, profile sync, Gemini suggestions, and first-time downloads of the MediaPipe model still require a network connection. API responses, profile data, and video files are never placed in the service-worker cache.

App metadata and icons live in `public/manifest.webmanifest` and `public/icons/`. Regenerate the PNG icon sizes with `node scripts/generate-pwa-icons.mjs`.

---

<div align="center">

<sub>Built by <strong>S-Chiranjeevi</strong> &amp; <strong>skandakn</strong> · Deployed at <a href="https://joints-and-giggles.vercel.app/">joints-and-giggles.vercel.app</a></sub>

</div>
