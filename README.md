# RehabRise

A student prototype for accessible home exercise guidance. It combines a user-controlled movement profile, Gemini suggestions from a small allow-listed exercise catalog, and browser-side pose landmarks for simple live camera cues.

## Run locally

1. Install Node.js 20 or newer.
2. Copy `.env.example` to `.env` (already created locally with `GEMINI_API_KEY=paste_your_gemini_api_key_here`) and add your keys:
   - `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey)
   - `CLERK_SECRET_KEY` and `VITE_CLERK_PUBLISHABLE_KEY` from a Clerk development instance (optional: leave blank or placeholder to run in local demo mode)
3. Install dependencies with `npm install`.
4. Start the app with `npm run dev` and open the Vite URL shown in the terminal.
5. In Clerk, add that local URL to the development instance's allowed origins.

## Deploy to Vercel

The repository builds the Vite frontend as static files and routes `/api/config`, `/api/profile`, and `/api/recommend` through Vercel Functions backed by the Express handlers. Add these environment variables in the Vercel project for the environments you deploy:

- `VITE_CLERK_PUBLISHABLE_KEY` and `CLERK_SECRET_KEY` from the same Clerk instance.
- `GEMINI_API_KEY` if you want exercise recommendations to work.

Use the keys for the Clerk instance intended for that deployment, add the deployed domain to that instance's allowed origins, and redeploy after changing environment variables.

The `.env` file is ignored by Git. Never add real keys to source code, screenshots, commits, or a public repository.

## What works in the demo

- Clerk sign-up/sign-in and account profile controls.
- Movement goals, affected joints, injury history, surgery timing, and current discomfort saved to the signed-in user's Clerk **private metadata**.
- A consent checkbox before that profile and the current request are sent to Gemini.
- Gemini chooses up to 3 movements only from a safety-filtered catalog (`26` total safe options covering seated mobility, upper-body strength/rehab, core, cardio, and lower-body patterns). The server scans both your profile (`affectedJoints`, `injuries`, `medicalHistory`, `painLevel`, `surgeryStatus`) and today's request/daily check-in for affected joint regions, seated/no-floor constraints, intensity caps, and red-flag symptoms (triggering clinician review automatically).
- MediaPipe Pose Landmarker runs in the browser. Video is not sent to the backend; live cues estimate shoulder and elbow angles from 3D pose landmarks, plus head turn/tilt from visible facial/ear landmarks.

## Demo limitations

This is not a medical device or a substitute for assessment or supervision by a licensed physiotherapist. The suggestions and camera cues are experimental and have not been clinically validated. Use fictional profiles for a class demo. Do not use this project with real patient information until you have reviewed the privacy, security, data retention, and consent requirements for every provider you use. Gemini requests include the profile details the user approved; review Google's current API terms and data handling before use.

The camera estimates are experimental and depend on framing, lighting, clothing, and camera angle. They do not measure internal/external shoulder rotation with clinical precision or replace a physiotherapist's assessment; head turn and tilt are approximate.

## Multi-dataset 3D Exercise Recognition & Form Correction (`RehabFormNet`)

The project includes a multi-dataset 3D deep learning model (`EnsembleRehabFormNet`: 5-fold Dilated Residual TCN + Squeeze-and-Excitation + 4-head Temporal Attention Pooling + Biomechanical Summary Branch) trained across four public exercise & rehabilitation pose datasets mapped into a common 16-joint 3D anatomical skeleton (`+X = Left`, `+Y = Up`, `+Z = Forward`) matching MediaPipe Pose `worldLandmarks`:

- **[REHAB24-6](https://zenodo.org/records/13305826)** (`3d_joints.zip`, `Segmentation.csv` — academic/non-commercial research only)
- **[IntelliRehabDS](https://zenodo.org/records/4610859)** (`IRDS_SkeletonData.zip` — CC BY 4.0)
- **[UI-PRMD](https://zenodo.org/records/23104965)** (`UI_PRMD_Segmented.zip`, `UI_PRMD_Incorrect_Segmented.zip` Vicon 3D — PDDL 1.0)
- **[MM-Fit](https://mmfit.github.io/)** (`w00`–`w20` Human3.6M 3D poses & workout repetition labels — academic fitness/exercise dataset)

### Covered exercises & states (23 model classes + gentle shoulder/neck cues)
`squat`, `forward_lunge`, `side_lunge`, `push_up` (wall/table/floor), `shoulder_abduction` (unilateral & bilateral lateral raises), `shoulder_flexion`, `bilateral_front_raise`, `shoulder_scaption`, `elbow_flexion` (unilateral & bilateral bicep curls), `arm_vw`, `shoulder_extension`, `shoulder_rotation`, `shoulder_press`, `tricep_extensions`, `dumbbell_rows`, `situps`, `jumping_jacks`, `leg_abduction`, `side_tap`, `high_knee_march`, `sit_to_stand`, `straight_leg_raise`, and `resting_idle` (plus landmark tracking for `shoulder-rolls` and `neck-range`).

### Reproducing dataset preparation, training, and ONNX export

Download the dataset archives into `.training-data/`:

```text
3d_joints.zip
Segmentation.csv
IRDS_SkeletonData.zip
UI_PRMD_Segmented.zip
UI_PRMD_Incorrect_Segmented.zip
mm-fit/w00..w20 (*_pose_3d.npy, *_labels.csv)
```

Install Python dependencies and run:

```powershell
python -m pip install torch scipy scikit-learn onnx onnxscript
python ml/prepare_datasets.py
python ml/train_form_model.py --epochs 26
node ml/verify_onnx.mjs
```

`ml/train_form_model.py` exports:
- `public/models/rehab_form_model.onnx` and `public/models/form_reference.json` (served statically to the browser and executed locally via `onnxruntime-web` WASM so video never leaves the device)
- `ml/artifacts/rehab_form_model.pt` and `ml/artifacts/form_model_metrics.json` (excluded from Git)

### Subject-disjoint 5-fold out-of-fold validation (`12,520` clips)
- **Overall exercise recognition accuracy (all 23 classes):** `95.7%` (`98.0%` MM-Fit, `97.9%` REHAB24-6, `94.7%` UI-PRMD, `89.3%` IntelliRehabDS)
- **Clinical form correctness (`5,605` clinically labeled reps):** `84.8%` accuracy, `83.0%` balanced accuracy, `0.909` ROC-AUC
  - **UI-PRMD:** `87.5%` balanced accuracy (`0.946` ROC-AUC)
  - **IntelliRehabDS:** `78.4%` balanced accuracy (`0.903` ROC-AUC; `71.3%` balanced accuracy on patient-only `2xx` subgroup)
  - **REHAB24-6:** `75.0%` balanced accuracy (`0.808` ROC-AUC)
- **Form fault attribution (on clinically labeled incorrect reps, ROC-AUC):** `excessive_trunk_lean` `0.871`, `tempo_instability` `0.863`, `asymmetry` `0.863`, `shallow_rom` `0.786`, `knee_error` `0.667`, `elbow_error` `0.642` (supplemented at runtime by per-exercise reference percentile checks in `src/formCoach.js`).

These cues are experimental and intended for educational prototype guidance rather than clinical diagnosis or unsupervised medical rehabilitation.
