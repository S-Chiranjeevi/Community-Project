import express from 'express';
import { pathToFileURL } from 'url';
import { clerkMiddleware, clerkClient, getAuth } from '@clerk/express';
import { GoogleGenAI } from '@google/genai';
import dotenv from 'dotenv';

dotenv.config();
const app = express();
const port = Number(process.env.PORT || 3000);
const recommendationRequests = new Map();
const localDemoProfiles = new Map();

export function isPlaceholderValue(value) {
  if (typeof value !== 'string') return true;
  const trimmed = value.trim();
  if (trimmed.length < 8) return true;
  return /^(your_|paste_|example|changeme|<)/i.test(trimmed);
}

const clerkPublishableKey = isPlaceholderValue(process.env.VITE_CLERK_PUBLISHABLE_KEY)
  ? ''
  : process.env.VITE_CLERK_PUBLISHABLE_KEY.trim();
const clerkSecretKey = isPlaceholderValue(process.env.CLERK_SECRET_KEY)
  ? ''
  : process.env.CLERK_SECRET_KEY.trim();
export const clerkEnabled = Boolean(clerkPublishableKey && clerkSecretKey);

function getGeminiClient() {
  const key = process.env.GEMINI_API_KEY;
  return isPlaceholderValue(key) ? null : new GoogleGenAI({ apiKey: key.trim() });
}

function getSarvamApiKey() {
  const key = process.env.SARVAM_API_KEY;
  return isPlaceholderValue(key) ? '' : key.trim();
}

export const SARVAM_TTS_CODES = new Set([
  'en-IN', 'kn-IN', 'hi-IN', 'ta-IN', 'te-IN', 'ml-IN', 'mr-IN', 'bn-IN', 'gu-IN', 'pa-IN', 'od-IN',
]);

export const SUPPORTED_LANGUAGES = {
  'en-IN': 'English',
  'kn-IN': 'Kannada',
  'hi-IN': 'Hindi',
  'ta-IN': 'Tamil',
  'te-IN': 'Telugu',
  'ml-IN': 'Malayalam',
  'mr-IN': 'Marathi',
  'bn-IN': 'Bengali',
  'gu-IN': 'Gujarati',
  'pa-IN': 'Punjabi',
  'od-IN': 'Odia',
  'es-ES': 'Spanish',
  'fr-FR': 'French',
  'de-DE': 'German',
  'ar-SA': 'Arabic',
  'ja-JP': 'Japanese',
};

export function normalizeLanguageCode(code) {
  return typeof code === 'string' && Object.hasOwn(SUPPORTED_LANGUAGES, code) ? code : 'en-IN';
}

app.use((req, res, next) => {
  const limit = req.path === '/api/sarvam-stt' ? '6mb' : '64kb';
  express.json({ limit })(req, res, next);
});
if (clerkEnabled) {
  app.use(clerkMiddleware({ publishableKey: clerkPublishableKey, secretKey: clerkSecretKey }));
}
app.use(express.static('dist'));

app.get('/api/config', (_req, res) => {
  res.json({
    clerkPublishableKey,
    clerkEnabled,
    geminiConfigured: !isPlaceholderValue(process.env.GEMINI_API_KEY),
    sarvamConfigured: Boolean(getSarvamApiKey()),
    languages: SUPPORTED_LANGUAGES,
  });
});

function signedIn(req, res, next) {
  if (!clerkEnabled) {
    req.userId = 'local-demo-user';
    next();
    return;
  }
  const { userId } = getAuth(req);
  if (!userId) return res.status(401).json({ error: 'Sign in to continue.' });
  req.userId = userId;
  next();
}

export const allowedExercises = [
  { id: 'shoulder-rolls', liveMode: 'shoulder-rolls', name: 'Gentle shoulder rolls', region: 'shoulder', regions: ['shoulder', 'neck'], level: 'gentle', seatedOk: true, description: 'Small, slow shoulder lifts and rolls while seated.' },
  { id: 'seated-arm-raise', liveMode: 'shoulder_flexion', name: 'Front arm raise (seated or standing)', region: 'shoulder', regions: ['shoulder'], level: 'gentle', seatedOk: true, description: 'Raise one arm straight in front through a comfortable range.' },
  { id: 'shoulder_abduction', liveMode: 'shoulder_abduction', name: 'Lateral arm raise (one or both arms)', region: 'shoulder', regions: ['shoulder'], level: 'gentle', seatedOk: true, description: 'Raise one or both arms smoothly out to the side with soft elbows.' },
  { id: 'bilateral_front_raise', liveMode: 'bilateral_front_raise', name: 'Two-arm front raise', region: 'shoulder', regions: ['shoulder'], level: 'gentle', seatedOk: true, description: 'Lift both arms evenly in front together at a steady pace.' },
  { id: 'shoulder_scaption', liveMode: 'shoulder_scaption', name: 'Shoulder scaption raise', region: 'shoulder', regions: ['shoulder'], level: 'gentle', seatedOk: true, description: 'Raise your arm slightly angled forward (~30°) in a pain-free arc.' },
  { id: 'shoulder_rotation', liveMode: 'shoulder_rotation', name: 'Shoulder internal / external rotation', region: 'shoulder', regions: ['shoulder', 'elbow'], level: 'gentle', seatedOk: true, description: 'Keep elbow bent near 90° at your side and rotate forearm smoothly.' },
  { id: 'shoulder_extension', liveMode: 'shoulder_extension', name: 'Gentle shoulder extension', region: 'shoulder', regions: ['shoulder'], level: 'gentle', seatedOk: true, description: 'Press a straight arm gently backward beside your hip.' },
  { id: 'elbow_flexion', liveMode: 'elbow_flexion', name: 'Bicep curl (one or both arms)', region: 'elbow', regions: ['elbow'], level: 'gentle', seatedOk: true, description: 'Curl one or both forearms smoothly toward your shoulders.' },
  { id: 'arm_vw', liveMode: 'arm_vw', name: 'Overhead V-to-W scapular raise', region: 'shoulder', regions: ['shoulder', 'elbow', 'back'], level: 'moderate', seatedOk: true, description: 'Reach arms overhead into a V, then pull elbows down into a W.' },
  { id: 'shoulder_press', liveMode: 'shoulder_press', name: 'Overhead shoulder press', region: 'shoulder', regions: ['shoulder', 'elbow'], level: 'moderate', seatedOk: true, description: 'Press smoothly overhead from shoulder height while bracing core.' },
  { id: 'tricep_extensions', liveMode: 'tricep_extensions', name: 'Overhead tricep extension', region: 'elbow', regions: ['elbow', 'shoulder'], level: 'moderate', seatedOk: true, description: 'Extend forearms overhead with upper arms steady beside head.' },
  { id: 'dumbbell_rows', liveMode: 'dumbbell_rows', name: 'Bent-over row', region: 'back', regions: ['back', 'shoulder', 'elbow'], level: 'moderate', seatedOk: false, description: 'Hinge slightly at hips with flat back and pull elbows evenly back.' },
  { id: 'neck-range', liveMode: 'neck-range', name: 'Gentle neck range of motion', region: 'neck', regions: ['neck'], level: 'gentle', seatedOk: true, description: 'Small, pain-free turns while seated; no pulling or forcing.' },
  { id: 'ankle-pumps', liveMode: null, name: 'Seated ankle pumps', region: 'ankle', regions: ['ankle'], level: 'gentle', seatedOk: true, description: 'Slowly point and flex the feet while seated.' },
  { id: 'high_knee_march', liveMode: 'high_knee_march', name: 'High-knee march / hurdle step', region: 'knee', regions: ['knee', 'hip'], level: 'gentle', seatedOk: false, description: 'Alternate controlled knee lifts while standing tall.' },
  { id: 'leg_abduction', liveMode: 'leg_abduction', name: 'Standing hip / leg abduction', region: 'hip', regions: ['hip'], level: 'gentle', seatedOk: false, description: 'Lift a straight leg gently out to the side with upright posture.' },
  { id: 'side_tap', liveMode: 'side_tap', name: 'Lateral side tap', region: 'ankle', regions: ['hip', 'knee', 'ankle'], level: 'gentle', seatedOk: false, description: 'Tap one foot smoothly out to the side and return to center.' },
  { id: 'straight_leg_raise', liveMode: 'straight_leg_raise', name: 'Straight leg raise', region: 'hip', regions: ['hip', 'knee'], level: 'gentle', seatedOk: true, description: 'Lift a straight leg comfortably forward while keeping torso tall.' },
  { id: 'sit_to_stand', liveMode: 'sit_to_stand', name: 'Sit-to-stand', region: 'knee', regions: ['knee', 'hip'], level: 'gentle', seatedOk: false, description: 'Rise smoothly from a chair to standing with controlled posture.' },
  { id: 'squat', liveMode: 'squat', name: 'Bodyweight squat', region: 'knee', regions: ['knee', 'hip', 'back'], level: 'moderate', seatedOk: false, description: 'Lower hips comfortably as if sitting into a chair, chest lifted.' },
  { id: 'forward_lunge', liveMode: 'forward_lunge', name: 'Forward lunge', region: 'knee', regions: ['knee', 'hip'], level: 'moderate', seatedOk: false, description: 'Step forward smoothly with tall torso and front knee over ankle.' },
  { id: 'side_lunge', liveMode: 'side_lunge', name: 'Side lunge', region: 'hip', regions: ['hip', 'knee'], level: 'moderate', seatedOk: false, description: 'Step wide to the side, bending stepping knee over your foot.' },
  { id: 'push_up', liveMode: 'push_up', name: 'Push-up (wall, table, or floor)', region: 'elbow', regions: ['shoulder', 'elbow', 'wrist', 'back'], level: 'moderate', seatedOk: false, description: 'Keep torso aligned as you lower chest toward support and press up.' },
  { id: 'situps', liveMode: 'situps', name: 'Sit-up / core crunch', region: 'back', regions: ['back', 'hip'], level: 'moderate', seatedOk: false, description: 'Curl upper torso gently upward from bent-knee floor position.' },
  { id: 'jumping_jacks', liveMode: 'jumping_jacks', name: 'Jumping jacks', region: 'whole-body', regions: ['shoulder', 'knee', 'ankle', 'hip'], level: 'vigorous', seatedOk: false, description: 'Full-body jumping jacks landing softly with symmetric arms.' },
  { id: 'breathing', liveMode: null, name: 'Comfortable paced breathing', region: 'whole-body', regions: ['whole-body'], level: 'rest', seatedOk: true, description: 'A relaxed breathing pause; never hold your breath.' },
];

export const regionAliases = {
  knee: /knee|acl|anterior cruciate|meniscus|mcl|pcl|lcl|patella|patellar|runner'?s knee|jumper'?s knee|chondromalacia/i,
  shoulder: /shoulder|rotator cuff|impingement|labrum|frozen shoulder|ac joint|clavicle|deltoid|bursitis/i,
  hip: /hip|groin|it band|iliotibial|piriformis|hip flexor|glute|sciatica/i,
  ankle: /ankle|achilles|foot|feet|plantar|shin splint|calf/i,
  neck: /neck|cervical|whiplash|stiff neck/i,
  back: /back|spine|lumbar|thoracic|sciatica|disc|herniated|bulging|lumbago|scoliosis/i,
  elbow: /elbow|tennis elbow|golfer'?s elbow|tendonitis|tendinitis/i,
  wrist: /wrist|hand|carpal tunnel|thumb|finger/i,
};

const VALID_JOINTS = ['knee', 'shoulder', 'hip', 'ankle', 'neck', 'back', 'elbow', 'wrist'];
const SYMPTOM_CUE_PATTERN = /\b(pain(?:s|ful)?|ache[sd]?|aching|sore(?:ness)?|stiff(?:ness)?|hurt(?:s|ing)?|injur(?:y|ed|ies)|tear(?:s|ing)?|torn|sprain(?:ed|s)?|strain(?:ed|s)?|swoll(?:en)?|swelling|tight(?:ness)?|discomfort|pinch(?:ed|es|ing)?|weak(?:ness)?|surg(?:ery|ical)|tend[io]n(?:itis|opathy)?|arthr(?:itis|itic)|impingement|sciatica|bad|avoid(?:ing)?|sensitiv(?:e|ity)|spasm(?:s|ing)?|burn(?:s|ing)?|cramp(?:s|ing)?|recover(?:y|ing))\b/i;
const RED_FLAG_PATTERN = /\b(chest pain|shortness of breath|dizz(?:y|iness)|vertigo|faint(?:ing)?|numbness|tingling|pins and needles|loss of sensation|sudden weakness|severe pain|sharp(?:est)? pain|unbearable|locked joint|giving way|buckl(?:e|ing)|fever|post[- ]?op|just had surgery|recent surgery|fresh fracture|broken bone|dislocat(?:ed|ion)|achilles rupture|concussion|head injury)\b|\b(?:[7-9]|10)\s*\/\s*10\b/i;

export function affectedRegions(profile, requirements = '') {
  const historySource = `${profile?.injuries || ''} ${profile?.medicalHistory || ''}`.toLowerCase();
  const regions = new Set();
  for (const [region, pattern] of Object.entries(regionAliases)) {
    if (pattern.test(historySource)) regions.add(region);
  }
  for (const region of profile?.affectedJoints || []) {
    if (VALID_JOINTS.includes(region)) regions.add(region);
  }

  // Only treat body regions in goals/requirements as protected if paired with pain/injury/avoidance cues
  const contextualText = `${profile?.goals || ''}. ${requirements || ''}`;
  for (const clause of contextualText.split(/[.,;!?\n]+|\b(?:but|except|without|and want|i want|looking for|need)\b/i)) {
    if (!SYMPTOM_CUE_PATTERN.test(clause)) continue;
    for (const [region, pattern] of Object.entries(regionAliases)) {
      if (pattern.test(clause)) regions.add(region);
    }
  }
  return regions;
}

export function evaluateSafetyGate(profile, requirements = '', dailyCheckin = '') {
  const historyText = `${profile?.injuries || ''} ${profile?.medicalHistory || ''}`;
  const combinedText = `${historyText} ${profile?.goals || ''} ${requirements || ''}`;
  const hasUnspecifiedLigamentInjury = /ligament (tear|injury)|torn ligament/i.test(combinedText) && affectedRegions(profile, requirements).size === 0;
  const hasRedFlagSymptom = RED_FLAG_PATTERN.test(combinedText);

  if (
    ['moderate', 'severe'].includes(profile?.painLevel)
    || profile?.surgeryStatus === 'recent'
    || hasUnspecifiedLigamentInjury
    || hasRedFlagSymptom
  ) {
    return {
      needsClinicianReview: true,
      summary: 'Based on the symptoms or recovery history you shared, a qualified physiotherapist or clinician should review your needs before attempting guided exercises.',
      exercises: [],
      cautions: [
        hasRedFlagSymptom
          ? 'Possible red-flag symptom detected (such as severe/sharp pain, dizziness, chest symptoms, numbness, or acute injury).'
          : 'This prototype cannot safely plan post-surgical rehab or moderate-to-severe discomfort.',
        'Rest and seek in-person medical assessment before starting new movements.',
      ],
    };
  }
  return null;
}

export function usableExercises(profile, requirements = '', dailyCheckin = '') {
  const affected = affectedRegions(profile, requirements);
  const goalAndReq = `${profile?.goals || ''} ${requirements || ''}`;
  const seatedOnly = /\b(seated|chair|sitting|desk|wheelchair|cannot stand|non[- ]?weight[- ]?bearing)\b/i.test(goalAndReq);
  const noFloor = /\b(no floor|avoid floor|can'?t kneel|standing only|on feet)\b/i.test(goalAndReq);
  const gentleRequested = profile?.painLevel === 'mild'
    || profile?.surgeryStatus === 'previous'
    || dailyCheckin === 'Tight'
    || /\b(gentle|mild|easy|low[- ]impact|rehab|recovery|beginner|stiff|tight|warmup|warm-up)\b/i.test(goalAndReq);

  const filterList = (allowModerate, allowVigorous) => allowedExercises.filter((exercise) => {
    const regs = exercise.regions || [exercise.region];
    const protectedRegions = regs.filter((region) => region !== 'whole-body');
    if (protectedRegions.some((region) => affected.has(region))) return false;
    if (seatedOnly && !exercise.seatedOk) return false;
    if (noFloor && (exercise.id === 'situps' || exercise.id === 'push_up')) return false;
    if (exercise.level === 'vigorous' && !allowVigorous) return false;
    if (exercise.level === 'moderate' && !allowModerate) return false;
    return true;
  });

  if (profile?.painLevel === 'mild' || profile?.surgeryStatus === 'previous' || dailyCheckin === 'Tight') {
    return filterList(false, false);
  }
  if (gentleRequested) {
    const gentleOnly = filterList(false, false);
    if (gentleOnly.some((e) => e.region !== 'whole-body')) return gentleOnly;
    return filterList(true, false);
  }
  return filterList(true, true);
}

async function callGeminiWithFallback(client, prompt) {
  const candidates = [...new Set([
    process.env.GEMINI_MODEL?.trim(),
    'gemini-2.5-flash',
    'gemini-flash-latest',
    'gemini-3-flash-preview',
    'gemini-2.5-flash-lite',
    'gemini-3.8-flash',
  ].filter(Boolean))];

  let lastError;
  for (const model of candidates) {
    try {
      const response = await client.models.generateContent({
        model,
        contents: prompt,
        config: { responseMimeType: 'application/json', temperature: 0.2 },
      });
      return { response, model };
    } catch (err) {
      lastError = err;
      const msg = String(err?.message || err);
      // Do not retry other models when key is invalid or unauthorized
      if (/401|403|API_KEY_INVALID|API key not valid|PERMISSION_DENIED/i.test(msg)) {
        err.isInvalidKey = true;
        throw err;
      }
      const status = Number(err?.status || err?.code || 0);
      const retryable = [404, 429, 500, 503, 504].includes(status)
        || /404|NOT_FOUND|deprecated|no longer supported|not found for API version|503|500|UNAVAILABLE|high demand|overloaded|429|RESOURCE_EXHAUSTED/i.test(msg);
      if (!retryable) {
        throw err;
      }
    }
  }
  throw lastError;
}

app.get('/api/profile', signedIn, async (req, res) => {
  if (!clerkEnabled) {
    res.json({ profile: localDemoProfiles.get(req.userId) || null, demoMode: true });
    return;
  }
  try {
    const user = await clerkClient.users.getUser(req.userId);
    res.json({ profile: user.privateMetadata?.rehabProfile || null, demoMode: false });
  } catch (error) {
    console.error('Profile read failed:', error.message);
    res.status(502).json({ error: 'Could not load your profile from Clerk.' });
  }
});

app.put('/api/profile', signedIn, async (req, res) => {
  const { goals, affectedJoints, injuries, medicalHistory, surgeryStatus, painLevel } = req.body || {};
  if (typeof goals !== 'string' || goals.length > 500 || typeof injuries !== 'string' || injuries.length > 500 || typeof medicalHistory !== 'string' || medicalHistory.length > 1000) {
    return res.status(400).json({ error: 'Please keep profile details within the field limits.' });
  }
  if (!Array.isArray(affectedJoints) || affectedJoints.some((joint) => !VALID_JOINTS.includes(joint))) {
    return res.status(400).json({ error: 'Choose valid affected joint areas.' });
  }
  if (!['none', 'previous', 'recent', 'unsure'].includes(surgeryStatus) || !['none', 'mild', 'moderate', 'severe', 'unsure'].includes(painLevel)) {
    return res.status(400).json({ error: 'Choose valid recovery details.' });
  }
  const profile = {
    goals: goals.trim(),
    affectedJoints,
    injuries: injuries.trim(),
    medicalHistory: medicalHistory.trim(),
    surgeryStatus,
    painLevel,
    updatedAt: new Date().toISOString(),
  };
  if (!clerkEnabled) {
    localDemoProfiles.set(req.userId, profile);
    return res.json({ profile, demoMode: true });
  }
  try {
    await clerkClient.users.updateUserMetadata(req.userId, { privateMetadata: { rehabProfile: profile } });
    res.json({ profile, demoMode: false });
  } catch (error) {
    console.error('Profile save failed:', error.message);
    res.status(502).json({ error: 'Could not save your profile to Clerk.' });
  }
});

app.post('/api/recommend', signedIn, async (req, res) => {
  const now = Date.now();
  const recent = (recommendationRequests.get(req.userId) || []).filter((timestamp) => now - timestamp < 60_000);
  if (recent.length >= 8) return res.status(429).json({ error: 'Please wait a minute before requesting more suggestions.' });
  recent.push(now);
  recommendationRequests.set(req.userId, recent);

  const aiClient = getGeminiClient();
  const sarvamApiKey = getSarvamApiKey();
  if (!aiClient && !sarvamApiKey) {
    return res.status(503).json({
      error: 'AI API key is missing. Add GEMINI_API_KEY or SARVAM_API_KEY in .env and restart the server.',
    });
  }

  const { requirements, consentToGemini, dailyCheckin = '', languageCode = 'en-IN' } = req.body || {};
  const targetLangCode = normalizeLanguageCode(languageCode);
  const targetLangName = SUPPORTED_LANGUAGES[targetLangCode];
  if (consentToGemini !== true) return res.status(400).json({ error: 'Please confirm before sharing your health profile with AI.' });
  if (typeof requirements !== 'string' || requirements.trim().length < 4 || requirements.length > 500) {
    return res.status(400).json({ error: 'Describe what you want help with (4–500 characters).' });
  }

  try {
    let profile;
    if (!clerkEnabled) {
      profile = localDemoProfiles.get(req.userId);
    } else {
      const user = await clerkClient.users.getUser(req.userId);
      profile = user.privateMetadata?.rehabProfile;
    }
    if (!profile) return res.status(400).json({ error: 'Save your movement profile first.' });

    const checkin = ['Tight', 'Okay', 'Good', 'Great'].includes(dailyCheckin) ? dailyCheckin : '';
    const reviewGate = evaluateSafetyGate(profile, requirements, checkin);
    if (reviewGate) return res.json(reviewGate);

    const catalog = usableExercises(profile, requirements, checkin);
    if (!catalog.some((exercise) => exercise.region !== 'whole-body')) {
      return res.json({
        needsClinicianReview: true,
        summary: 'Your protected regions and preferences leave no safe active demo exercises without personalized supervision.',
        exercises: [],
        cautions: ['Please consult a physiotherapist for tailored safe movements around all affected joints.'],
      });
    }

    const protectedList = [...affectedRegions(profile, requirements)];
    const languageInstruction = targetLangCode === 'en-IN'
      ? 'Write summary, reason, suggestedReps, cue, stopIf, and cautions in clear English.'
      : `Write the string values of summary, reason, suggestedReps, cue, stopIf, and cautions strictly in ${targetLangName} (${targetLangCode}) using its natural native script, while keeping JSON keys and exercise id values in exact English.`;
    const prompt = [
      'You are an evidence-informed physiotherapy exercise selector for an educational rehab web app. This is NOT medical diagnosis.',
      'Select up to 3 DISTINCT exercises ONLY from Allowed catalog IDs that best match the user request, protected joints, posture preference (seated vs standing), and current comfort.',
      'CRITICAL RULES:',
      '- Never invent an exercise ID outside Allowed catalog.',
      '- If symptoms indicate acute/severe pathology or conflict with every remaining movement, set needsClinicianReview=true and exercises=[].',
      '- Tailor reason, suggestedReps (conservative, e.g. "5-8 slow reps" or "30-45 sec"), cue (form alignment), and stopIf (specific symptom warning) directly to the user request and history.',
      `- ${languageInstruction}`,
      '- Never encourage pushing through pain.',
      `User request today: ${requirements.trim()}`,
      `Today check-in feeling: ${checkin || 'Not reported'}`,
      `Detected protected regions to avoid loading: ${JSON.stringify(protectedList)}`,
      `Saved user profile: ${JSON.stringify(profile)}`,
      `Allowed catalog: ${JSON.stringify(catalog)}`,
      'Return strictly JSON matching: {"needsClinicianReview": boolean, "summary": string, "exercises": [{"id": string, "reason": string, "durationMinutes": number, "suggestedReps": string, "cue": string, "stopIf": string}], "cautions": [string]}',
    ].join('\n');

    let raw = '{}';
    let model = 'sarvam-105b-conversations';
    if (aiClient) {
      const geminiResult = await callGeminiWithFallback(aiClient, prompt);
      raw = geminiResult.response.text?.trim() || '{}';
      model = geminiResult.model;
    } else {
      raw = await callSarvamChat({
        apiKey: sarvamApiKey,
        messages: [{ role: 'user', content: prompt }],
        temperature: 0.2,
        maxTokens: 700,
      });
    }
    const result = JSON.parse(raw.replace(/^```(?:json)?\s*|\s*```$/g, ''));
    const allowed = new Map(catalog.map((exercise) => [exercise.id, exercise]));
    const seen = new Set();
    const exercises = Array.isArray(result.exercises)
      ? result.exercises.flatMap((exercise) => {
        if (!exercise?.id || seen.has(exercise.id)) return [];
        const source = allowed.get(exercise.id);
        if (!source) return [];
        seen.add(exercise.id);
        return [{
          ...source,
          reason: String(exercise.reason || source.description).slice(0, 280),
          durationMinutes: Math.max(1, Math.min(5, Number(exercise.durationMinutes) || 2)),
          suggestedReps: String(exercise.suggestedReps || '6–8 slow reps').slice(0, 80),
          cue: String(exercise.cue || source.description).slice(0, 260),
          stopIf: String(exercise.stopIf || 'Stop immediately if you feel sharp pain, numbness, or dizziness.').slice(0, 200),
        }];
      }).slice(0, 3)
      : [];

    res.json({
      modelUsed: model,
      languageCode: targetLangCode,
      needsClinicianReview: Boolean(result.needsClinicianReview),
      summary: String(result.summary || '').slice(0, 600),
      exercises: result.needsClinicianReview ? [] : exercises,
      cautions: Array.isArray(result.cautions) ? result.cautions.slice(0, 4).map((text) => String(text).slice(0, 240)) : [],
    });
  } catch (error) {
    console.error('Recommendation request failed:', error.message);
    if (error.isInvalidKey) {
      return res.status(502).json({
        error: 'Your GEMINI_API_KEY in .env is invalid or expired. Generate an AI Studio key at aistudio.google.com/apikey, paste it in .env, and restart the server.',
      });
    }
    if (/429|RESOURCE_EXHAUSTED/i.test(error.message)) {
      return res.status(429).json({ error: 'AI rate limit reached. Wait a moment and try again.' });
    }
    res.status(502).json({ error: 'AI could not prepare suggestions right now. Please try again later.' });
  }
});

const coachRequests = new Map();

function checkRateLimit(map, key, limit) {
  const now = Date.now();
  const recent = (map.get(key) || []).filter((ts) => now - ts < 60_000);
  if (recent.length >= limit) return false;
  recent.push(now);
  map.set(key, recent);
  return true;
}

async function resolveOptionalProfile(req, fallbackProfile) {
  let profile = null;
  if (!clerkEnabled) {
    profile = localDemoProfiles.get('local-demo-user') || null;
  } else {
    const auth = getAuth(req);
    if (auth?.userId) {
      try {
        const user = await clerkClient.users.getUser(auth.userId);
        profile = user.privateMetadata?.rehabProfile || null;
      } catch (err) {
        console.warn('Optional profile read skipped:', err.message);
      }
    }
  }
  if (!profile && fallbackProfile && typeof fallbackProfile === 'object') {
    profile = {
      goals: String(fallbackProfile.goals || '').slice(0, 500),
      affectedJoints: Array.isArray(fallbackProfile.affectedJoints)
        ? fallbackProfile.affectedJoints.filter((j) => VALID_JOINTS.includes(j))
        : [],
      injuries: String(fallbackProfile.injuries || '').slice(0, 500),
      medicalHistory: String(fallbackProfile.medicalHistory || '').slice(0, 1000),
      surgeryStatus: String(fallbackProfile.surgeryStatus || 'none').slice(0, 32),
      painLevel: String(fallbackProfile.painLevel || 'none').slice(0, 32),
    };
  }
  return profile;
}

async function callSarvamChat({ apiKey, messages, temperature = 0.25, maxTokens = 280 }) {
  const response = await fetch('https://api.sarvam.ai/v2/chat/completions', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'api-subscription-key': apiKey,
    },
    body: JSON.stringify({
      model: 'sarvam-105b-conversations',
      messages,
      temperature,
      max_tokens: maxTokens,
    }),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const msg = payload?.error?.message || payload?.message || `Sarvam chat failed (${response.status})`;
    throw new Error(msg);
  }
  const text = payload?.choices?.[0]?.message?.content?.trim();
  if (!text) throw new Error('Sarvam chat returned empty content.');
  return text;
}

async function callSarvamTts({ apiKey, text, languageCode }) {
  if (!SARVAM_TTS_CODES.has(languageCode)) return null;
  const raw = String(text || '').replace(/[*_`#]/g, '').trim();
  if (!raw) return null;
  const cleaned = raw.length <= 520 ? raw : raw.slice(0, 520).replace(/\s+\S*$/, '');
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const response = await fetch('https://api.sarvam.ai/text-to-speech', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'api-subscription-key': apiKey,
        },
        body: JSON.stringify({
          text: cleaned,
          target_language_code: languageCode,
          model: 'bulbul:v3',
          speaker: 'shubh',
          pace: 1.0,
        }),
      });
      if (!response.ok) continue;
      const payload = await response.json().catch(() => null);
      if (Array.isArray(payload?.audios) && payload.audios[0]) {
        return payload.audios[0];
      }
    } catch {
      // Retry once on transient network hiccup
    }
  }
  return null;
}

async function callSarvamStt({ apiKey, audioBuffer, mimeType, languageCode }) {
  const form = new FormData();
  const safeMime = typeof mimeType === 'string' && audioBuffer && mimeType.startsWith('audio/') ? mimeType : 'audio/wav';
  const ext = safeMime.includes('webm') ? 'webm' : safeMime.includes('ogg') ? 'ogg' : safeMime.includes('mp4') ? 'm4a' : 'wav';
  form.append('file', new Blob([audioBuffer], { type: safeMime }), `speech.${ext}`);
  form.append('model', 'saaras:v4');
  form.append('language_code', SARVAM_TTS_CODES.has(languageCode) ? languageCode : 'unknown');
  const response = await fetch('https://api.sarvam.ai/speech-to-text', {
    method: 'POST',
    headers: { 'api-subscription-key': apiKey },
    body: form,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const msg = payload?.error?.message || payload?.message || `Sarvam STT failed (${response.status})`;
    throw new Error(msg);
  }
  return {
    transcript: String(payload?.transcript || '').trim(),
    languageCode: payload?.language_code || languageCode || 'en-IN',
  };
}

app.post('/api/sarvam-stt', async (req, res) => {
  const apiKey = getSarvamApiKey();
  if (!apiKey) {
    return res.status(503).json({ error: 'Sarvam API key is not configured on the server.' });
  }
  const rateKey = (clerkEnabled ? getAuth(req)?.userId : '') || req.ip || 'anon';
  if (!checkRateLimit(coachRequests, `stt:${rateKey}`, 25)) {
    return res.status(429).json({ error: 'Too many voice requests. Wait a moment and try again.' });
  }
  const { audioBase64, mimeType = 'audio/wav', languageCode = 'en-IN' } = req.body || {};
  if (typeof audioBase64 !== 'string' || audioBase64.length < 32) {
    return res.status(400).json({ error: 'Missing recorded audio clip.' });
  }
  try {
    const cleanBase64 = audioBase64.replace(/^data:[^;]+;base64,/, '');
    const audioBuffer = Buffer.from(cleanBase64, 'base64');
    if (audioBuffer.length < 64 || audioBuffer.length > 4_500_000) {
      return res.status(400).json({ error: 'Audio clip is empty or exceeds the 4.5 MB limit.' });
    }
    const targetLang = languageCode === 'unknown' ? 'unknown' : normalizeLanguageCode(languageCode);
    const result = await callSarvamStt({ apiKey, audioBuffer, mimeType, languageCode: targetLang });
    res.json(result);
  } catch (error) {
    console.error('Sarvam STT error:', error.message);
    res.status(502).json({ error: 'Could not transcribe voice input right now.' });
  }
});

app.post('/api/sarvam-coach', async (req, res) => {
  const apiKey = getSarvamApiKey();
  if (!apiKey) {
    return res.status(503).json({ error: 'Sarvam API key is not configured on the server.' });
  }
  const rateKey = (clerkEnabled ? getAuth(req)?.userId : '') || req.ip || 'anon';
  if (!checkRateLimit(coachRequests, `coach:${rateKey}`, 36)) {
    return res.status(429).json({ error: 'Too many coaching requests. Please pause briefly.' });
  }

  const {
    mode = 'live',
    languageCode = 'en-IN',
    question = '',
    speak = false,
    exercise = {},
    profileSnapshot = null,
    dailyCheckin = '',
  } = req.body || {};

  const targetLangCode = normalizeLanguageCode(languageCode);
  const targetLangName = SUPPORTED_LANGUAGES[targetLangCode];
  const safeMode = ['live', 'ask', 'report'].includes(mode) ? mode : 'live';
  const safeQuestion = typeof question === 'string' ? question.trim().slice(0, 600) : '';

  if (safeMode === 'ask' && safeQuestion.length < 2) {
    return res.status(400).json({ error: 'Ask a question by speaking or typing first.' });
  }

  try {
    const profile = await resolveOptionalProfile(req, profileSnapshot);
    const exSummary = {
      name: String(exercise?.name || 'General movement').slice(0, 80),
      formScore: Number.isFinite(Number(exercise?.formScore)) ? Math.round(Number(exercise.formScore)) : null,
      reps: Number.isFinite(Number(exercise?.reps)) ? Math.round(Number(exercise.reps)) : 0,
      cues: Array.isArray(exercise?.cues) ? exercise.cues.slice(0, 3).map((c) => String(c).slice(0, 140)) : [],
      jointAngles: String(exercise?.jointAngles || '').slice(0, 120),
      needsCorrection: Boolean(exercise?.needsCorrection),
      reportSummary: String(exercise?.reportSummary || '').slice(0, 500),
    };

    const redFlagSignal = [safeQuestion, profile?.painLevel, profile?.surgeryStatus, profile?.injuries, profile?.medicalHistory]
      .filter(Boolean)
      .join(' ');
    const hasRedFlag = /\b(severe|sharp|stabbing|chest pain|dizz|faint|numb|tingl|recent)\b/i.test(redFlagSignal);

    const modeGuidance = safeMode === 'live'
      ? 'Give 1 to 2 crisp, encouraging sentences suggesting immediate form or posture improvements suited to the user condition and live metrics.'
      : safeMode === 'report'
        ? 'Summarize the completed session metrics and give 2 to 3 specific recovery improvement tips tailored to the user condition.'
        : 'Answer the user question directly in 2 to 4 clear, empathetic sentences tailored to their condition, pain level, affected joints, and current exercise.';

    const systemPrompt = [
      'You are the supportive AI physiotherapy movement coach for "Joints and Giggles" (educational guidance, not medical diagnosis).',
      `CRITICAL: Reply strictly in ${targetLangName} (${targetLangCode}) using natural native script so the user understands easily.`,
      'Do NOT use markdown bullets, asterisks, or headers because your response is displayed as plain text and may be read aloud by speech synthesis.',
      modeGuidance,
      hasRedFlag
        ? 'IMPORTANT SAFETY: Potential red-flag symptoms or recent surgery detected. Advise stopping stressful movement gently and checking with a licensed physiotherapist or clinician first.'
        : 'Always keep suggestions low-impact and remind never to push into sharp pain.',
    ].join('\n');

    const userContext = [
      `Condition & profile: ${profile ? JSON.stringify(profile) : 'No medical condition saved yet (general safe gentle mobility guidance)'}`,
      `Today check-in: ${dailyCheckin || 'Not reported'}`,
      `Current exercise & metrics: ${JSON.stringify(exSummary)}`,
      safeQuestion ? `User question: ${safeQuestion}` : 'Task: Provide live improvement guidance for this movement.',
    ].join('\n');

    const reply = await callSarvamChat({
      apiKey,
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userContext },
      ],
      temperature: safeMode === 'live' ? 0.2 : 0.3,
      maxTokens: safeMode === 'live' ? 160 : 320,
    });

    const audioBase64 = speak ? await callSarvamTts({ apiKey, text: reply, languageCode: targetLangCode }) : null;
    res.json({
      reply,
      languageCode: targetLangCode,
      languageName: targetLangName,
      audioBase64,
    });
  } catch (error) {
    console.error('Sarvam coach error:', error.message);
    res.status(502).json({ error: 'Sarvam AI coach could not respond right now.' });
  }
});

if (!process.env.VERCEL && process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  app.listen(port, () => console.log(`Joints and Giggles running at http://localhost:${port}`));
}

export { app };
export default app;
