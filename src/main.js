import './landing.css';
import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import { OnnxFormCoach } from './onnxCoach.js';
import { EXERCISE_CATALOG } from './formCoach.js';
import { extractKinematicFeatures, classifyExercise } from './kinematics/classifier.js';
import { computeClinicalMetrics } from './kinematics/metrics.js';

const $ = (selector) => document.querySelector(selector);
const toast = $('#toast');
let toastTimeout;
let clerk;
let clerkConfigured = false;
let currentCheckin = '';
let mountedAuthMode = null;
let lastAuthenticatedUserId = null;
let cameraStream;
let poseLandmarker;
let animationFrame;
let lastVideoTime = -1;
let repCount = 0;
let raised = false;
let neckNeutralTurn = null;
let shoulderNeutralLift = null;
let lastCueAt = 0;
const onnxCoach = new OnnxFormCoach();
let activeHighlightJoints = new Set();
let kinematicFrames = [];
const ANALYSIS_HISTORY_KEY = 'rehabrise.analysis-history.v1';
const POSE_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10],
  [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19],
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20], [11, 23],
  [12, 24], [23, 24], [23, 25], [24, 26], [25, 27], [26, 28], [27, 29],
  [28, 30], [29, 31], [30, 32], [27, 31], [28, 32]
];

function showToast(message) {
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => toast.classList.remove('show'), 3800);
}
let installPromptEvent = window.__deferredInstallPrompt || null;
const installButtons = [...document.querySelectorAll('.install-app-button')];
const isInstalledApp = () => window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;
function refreshInstallButtons() {
  const supported = 'serviceWorker' in navigator && window.isSecureContext;
  for (const button of installButtons) button.hidden = !supported || isInstalledApp();
}
async function triggerNativeInstall() {
  const promptEvent = installPromptEvent || window.__deferredInstallPrompt;
  if (!promptEvent) return false;
  installPromptEvent = null;
  window.__deferredInstallPrompt = null;
  await promptEvent.prompt();
  const result = await promptEvent.userChoice;
  if (result.outcome === 'accepted') {
    showToast('Joints and Giggles is being installed.');
    $('#installDialog')?.close();
  }
  refreshInstallButtons();
  return true;
}
function openInstallGuide() {
  const dialog = $('#installDialog');
  if (!dialog) return;
  const ua = navigator.userAgent || '';
  const isIOS = /iphone|ipad|ipod/i.test(ua) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const isSafari = isIOS && /safari/i.test(ua) && !/crios|fxios|edgios|opios/i.test(ua);
  const isAndroid = /android/i.test(ua);
  const lead = $('#installDialogLead');
  const steps = $('#installSteps');
  const retryBtn = $('#installPromptRetryBtn');
  steps.replaceChildren();
  retryBtn.hidden = !(installPromptEvent || window.__deferredInstallPrompt);

  let items = [];
  if (isIOS && !isSafari) {
    lead.textContent = 'Apple only allows installing web apps from Safari on iPhone and iPad.';
    items = [
      'Copy this website link and open it in Safari.',
      'Tap the Share icon (square with an up arrow) at the bottom of Safari.',
      'Scroll down and tap "Add to Home Screen", then tap Add.'
    ];
  } else if (isIOS) {
    lead.textContent = 'Add Joints and Giggles to your iPhone or iPad Home Screen in 3 quick taps:';
    items = [
      'Tap the Share icon (square with an up arrow) in Safari’s toolbar.',
      'Scroll down and choose "Add to Home Screen".',
      'Tap "Add" in the top-right corner.'
    ];
  } else if (isAndroid) {
    lead.textContent = 'Your browser did not trigger the automatic install popup yet — you can install directly from the browser menu:';
    items = [
      'Tap the browser menu button (⋮ in Chrome/Edge or ≡ in Brave) near the address bar.',
      'Tap "Install app" or "Add to Home screen".',
      'Confirm "Install" — the app icon will appear on your home screen.'
    ];
  } else {
    lead.textContent = 'Install Joints and Giggles directly from your browser:';
    items = [
      'Click the Install icon in the right side of your address bar, or open the browser menu (⋮).',
      'Choose "Install Joints and Giggles" / "Apps → Install this site as an app".'
    ];
  }
  for (const text of items) {
    const li = document.createElement('li');
    li.textContent = text;
    steps.append(li);
  }
  if (!dialog.open) dialog.showModal();
}

window.addEventListener('beforeinstallprompt', (event) => {
  event.preventDefault();
  installPromptEvent = event;
  window.__deferredInstallPrompt = event;
  refreshInstallButtons();
  const retryBtn = $('#installPromptRetryBtn');
  if (retryBtn) retryBtn.hidden = false;
});
window.addEventListener('appinstalled', () => {
  installPromptEvent = null;
  window.__deferredInstallPrompt = null;
  refreshInstallButtons();
  $('#installDialog')?.close();
  showToast('Joints and Giggles was added to your device.');
});
$('#closeInstallDialog')?.addEventListener('click', () => $('#installDialog')?.close());
$('#installDialogOkBtn')?.addEventListener('click', () => $('#installDialog')?.close());
$('#installPromptRetryBtn')?.addEventListener('click', () => { triggerNativeInstall().catch(() => {}); });
for (const button of installButtons) button.addEventListener('click', async () => {
  const triggered = await triggerNativeInstall().catch(() => false);
  if (!triggered) openInstallGuide();
});
refreshInstallButtons();
if ('serviceWorker' in navigator && window.isSecureContext) {
  const registerSw = () => {
    navigator.serviceWorker
      .register('/sw.js', { scope: '/', updateViaCache: 'none' })
      .catch((error) => console.warn('Offline app setup failed:', error));
  };
  if (document.readyState === 'complete') registerSw();
  else window.addEventListener('load', registerSw);
}
function setStatus(message, kind = 'info') {
  const box = $('#liveFeedback');
  box.classList.toggle('warning', kind === 'warning');
  box.classList.toggle('success', kind === 'success');
  box.querySelector('span:last-child').textContent = message;
}
function authToken() { return clerk?.session?.getToken(); }
async function api(path, options = {}) {
  const headers = { 'Content-Type': 'application/json', ...(options.headers || {}) };
  if (clerkConfigured) {
    const token = await authToken();
    if (!token) throw new Error('Please sign in first.');
    headers.Authorization = `Bearer ${token}`;
  }
  const response = await fetch(path, { ...options, headers });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
  return data;
}

let clerkInitError = null;
let clerkInitPromise = null;
let mountedAuthContainer = null;
let authFallbackTimer = null;
let threeScenes = null;

function enterAppWorkspace(scrollToSelector = null) {
  document.body.classList.remove('landing-active', 'auth-required');
  threeScenes?.setActive(false);
  if (scrollToSelector) {
    requestAnimationFrame(() => {
      document.querySelector(scrollToSelector)?.scrollIntoView({ behavior: 'smooth' });
    });
  } else {
    window.scrollTo({ top: 0, behavior: 'instant' });
  }
}

function showLandingPage() {
  if (cameraStream) stopCamera();
  document.body.classList.add('landing-active');
  threeScenes?.setActive(true);
  window.scrollTo({ top: 0, behavior: 'instant' });
}

function unmountCurrentAuth() {
  clearTimeout(authFallbackTimer);
  if (!clerk || !mountedAuthContainer) {
    mountedAuthMode = null;
    mountedAuthContainer = null;
    return;
  }
  try {
    if (mountedAuthMode === 'sign-in') clerk.unmountSignIn(mountedAuthContainer);
    else if (mountedAuthMode === 'sign-up') clerk.unmountSignUp(mountedAuthContainer);
    else if (mountedAuthMode === 'profile') clerk.unmountUserProfile(mountedAuthContainer);
  } catch { /* Ignore cleanup error if already unmounted. */ }
  mountedAuthMode = null;
  mountedAuthContainer = null;
}

function showAuthFallback(messageText, { showClerkHosted = false } = {}) {
  const mount = $('#authMount');
  if (!mount) return;
  const wrap = document.createElement('div');
  wrap.className = 'auth-error';
  wrap.style.marginTop = '12px';
  const msg = document.createElement('p');
  msg.style.margin = '0 0 12px';
  msg.textContent = messageText;
  wrap.append(msg);

  const actions = document.createElement('div');
  actions.style.display = 'flex';
  actions.style.flexWrap = 'wrap';
  actions.style.gap = '8px';

  if (showClerkHosted && clerk) {
    const hostedBtn = document.createElement('button');
    hostedBtn.className = 'primary-button';
    hostedBtn.type = 'button';
    hostedBtn.textContent = 'Open Clerk Sign-In';
    hostedBtn.addEventListener('click', () => {
      $('#authDialog').close();
      if (typeof clerk.openSignIn === 'function') clerk.openSignIn();
      else if (typeof clerk.redirectToSignIn === 'function') clerk.redirectToSignIn();
    });
    actions.append(hostedBtn);
  }

  const labBtn = document.createElement('button');
  labBtn.className = showClerkHosted ? 'secondary-button' : 'primary-button';
  labBtn.type = 'button';
  labBtn.style.padding = '10px 14px';
  labBtn.textContent = 'Open On-Device Pose Lab →';
  labBtn.addEventListener('click', () => {
    $('#authDialog').close();
    enterAppWorkspace('#session');
  });
  actions.append(labBtn);
  wrap.append(actions);
  mount.append(wrap);
}

async function openAuthModal(mode = 'sign-in') {
  const dialog = $('#authDialog');
  $('#closeAuth').hidden = false;
  if (!dialog.open) dialog.showModal();

  if (!clerk && !clerkInitError && clerkInitPromise) {
    $('#authModes').hidden = false;
    $('#authHint').hidden = true;
    const mount = $('#authMount');
    mount.replaceChildren();
    const loading = document.createElement('p');
    loading.className = 'notice';
    loading.textContent = 'Loading secure sign-in…';
    mount.append(loading);
    await clerkInitPromise;
  }

  if (clerkInitError) {
    $('#authModes').hidden = true;
    $('#authHint').hidden = true;
    $('#authMount').replaceChildren();
    showAuthFallback(`Secure sign-in could not connect (${clerkInitError.message}). Make sure this domain is added to your Clerk allowed origins, or continue directly to the on-device pose lab.`);
    return;
  }
  if (!clerk) {
    $('#authModes').hidden = true;
    $('#authHint').hidden = true;
    $('#authMount').replaceChildren();
    showAuthFallback('Running in local demo mode without Clerk keys — no login is required.');
    return;
  }
  if (clerk.isSignedIn) {
    dialog.close();
    enterAppWorkspace();
    return;
  }
  await new Promise((resolve) => requestAnimationFrame(resolve));
  mountAuthScreen(mode);
}

async function initializeClerk() {
  const configResponse = await fetch('/api/config');
  const contentType = configResponse.headers.get('content-type') || '';
  if (!configResponse.ok || !contentType.includes('application/json')) {
    throw new Error('The server API is missing from this deployment. Check that the Vercel build includes the API functions and server environment variables.');
  }
  const { clerkPublishableKey, geminiConfigured } = await configResponse.json();
  clerkConfigured = Boolean(clerkPublishableKey);
  if (!geminiConfigured) {
    $('#recommendationResult').innerHTML = '<div class="empty-recommendation">Add your GEMINI_API_KEY to .env and restart the server to generate personalized plans.</div>';
  }
  if (!clerkPublishableKey) {
    document.body.classList.remove('auth-required');
    $('#profileForm').hidden = false;
    $('#signInNotice').textContent = 'Running in local demo mode without Clerk keys. Save a fictional profile below to test personalized suggestions.';
    $('#authButton').textContent = 'Local demo';
    $('#userButton').innerHTML = '<span class="avatar">☺</span><span><strong>Local demo</strong><small>Profile stored in server session</small></span>';
    await loadProfile().catch(() => {});
    return;
  }
  const frontendApi = atob(clerkPublishableKey.split('_')[2]).replace(/\$$/, '');
  await loadScript(`https://${frontendApi}/npm/@clerk/ui@1/dist/ui.browser.js`);
  await loadClerkScript(`https://${frontendApi}/npm/@clerk/clerk-js@6/dist/clerk.browser.js`, clerkPublishableKey);
  clerk = window.Clerk;
  await clerk.load(window.__internal_ClerkUICtor ? { ui: { ClerkUI: window.__internal_ClerkUICtor } } : {});
  clerk.addListener(() => updateAuthUI(clerk));
  updateAuthUI(clerk);
}
function loadClerkScript(src, publishableKey) {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = src;
    script.crossOrigin = 'anonymous';
    script.dataset.clerkPublishableKey = publishableKey;
    script.onload = resolve;
    script.onerror = () => reject(new Error('Could not load ClerkJS.'));
    document.head.append(script);
  });
}
function loadScript(src) {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = src;
    script.crossOrigin = 'anonymous';
    script.onload = resolve;
    script.onerror = () => reject(new Error('Could not load the Clerk sign-in interface.'));
    document.head.append(script);
  });
}
function updateAuthUI(state) {
  const signedIn = Boolean(state.isSignedIn);
  $('#authButton').textContent = signedIn ? 'Account' : 'Sign in / Sign up';
  $('#signInNotice').hidden = signedIn;
  $('#profileForm').hidden = !signedIn;
  const user = state.user;
  if (signedIn && user) {
    document.body.classList.remove('auth-required', 'landing-active');
    threeScenes?.setActive(false);
    $('#closeAuth').hidden = false;
    if ($('#authDialog').open) $('#authDialog').close();
    const slot = $('#userButton');
    slot.replaceChildren();
    slot.className = 'profile-button';
    slot.innerHTML = '<span id="clerkUserButton"></span><span><strong></strong><small>Signed in with Clerk</small></span>';
    slot.querySelector('strong').textContent = user.fullName || user.primaryEmailAddress?.emailAddress || 'Your account';
    try { state.mountUserButton(slot.querySelector('#clerkUserButton')); } catch { /* The sign-in button remains available. */ }
    if (lastAuthenticatedUserId !== user.id) {
      lastAuthenticatedUserId = user.id;
      document.body.classList.add('profile-required');
      loadProfile().catch((error) => showToast(error.message));
    }
  } else {
    lastAuthenticatedUserId = null;
    document.body.classList.remove('profile-required', 'auth-required');
    document.body.classList.add('landing-active');
    threeScenes?.setActive(true);
    $('#closeAuth').hidden = false;
    $('#userButton').innerHTML = '<span class="avatar">?</span><span><strong>Guest</strong><small>Sign in to save your profile</small></span>';
    $('#recommendationResult').innerHTML = '<div class="empty-recommendation">Sign in and save your profile to get started.</div>';
    if ($('#authDialog').open) {
      mountAuthScreen('sign-in');
    } else {
      unmountCurrentAuth();
      $('#authMount')?.replaceChildren();
    }
  }
}
$('#authButton').addEventListener('click', () => {
  if (!clerk) { openAuthModal('sign-in'); return; }
  if (!$('#authDialog').open) $('#authDialog').showModal();
  if (clerk.isSignedIn) {
    mountAuthScreen('profile');
  } else {
    mountAuthScreen('sign-in');
  }
});
function mountAuthScreen(mode) {
  if (!clerk) return;
  const dialog = $('#authDialog');
  dialog?.classList.toggle('is-profile', mode === 'profile');
  const mount = $('#authMount');
  const tabs = $('#authModes');
  tabs.hidden = mode === 'profile';
  $('#authHint').hidden = mode !== 'sign-up';
  for (const button of tabs.querySelectorAll('[data-auth-mode]')) {
    const selected = button.dataset.authMode === mode;
    button.classList.toggle('active', selected);
    button.setAttribute('aria-pressed', String(selected));
  }
  if (mountedAuthMode === mode && mountedAuthContainer && mountedAuthContainer.offsetHeight > 40) {
    return;
  }
  unmountCurrentAuth();
  mount.replaceChildren();
  const slot = document.createElement('div');
  mount.append(slot);
  mountedAuthContainer = slot;
  mountedAuthMode = mode;

  try {
    if (mode === 'profile') clerk.mountUserProfile(slot);
    else if (mode === 'sign-up') clerk.mountSignUp(slot);
    else clerk.mountSignIn(slot);
  } catch (err) {
    mountedAuthMode = null;
    console.error('Clerk mount failed:', err);
    showAuthFallback(`Could not render Clerk ${mode} form (${err.message}). Check that VITE_CLERK_PUBLISHABLE_KEY and CLERK_SECRET_KEY in Vercel match the same Clerk instance.`, { showClerkHosted: true });
    return;
  }

  authFallbackTimer = setTimeout(() => {
    if ($('#authDialog').open && slot.isConnected && slot.offsetHeight < 40 && !mount.querySelector('.auth-error')) {
      showAuthFallback(
        'The embedded Clerk form did not render (check that https://joints-and-giggles.vercel.app is added to your Clerk allowed origins and that Vercel keys match).',
        { showClerkHosted: true }
      );
    }
  }, 1800);
}
$('#authModes').addEventListener('click', (event) => {
  const button = event.target.closest('[data-auth-mode]');
  if (button) mountAuthScreen(button.dataset.authMode);
});
$('#closeAuth').addEventListener('click', () => $('#authDialog').close());
$('#authDialog').addEventListener('close', () => {
  $('#authDialog')?.classList.remove('is-profile');
  unmountCurrentAuth();
});
$('#authDialog').addEventListener('cancel', (event) => {
  if (document.body.classList.contains('auth-required')) event.preventDefault();
});

async function loadProfile() {
  const { profile } = await api('/api/profile');
  const form = $('#profileForm');
  if (!profile) {
    form.reset();
    $('#profileStatus').textContent = 'Complete your movement profile to continue.';
    $('#breadcrumb').innerHTML = 'Getting started <span>/</span> Your profile';
    document.body.classList.add('profile-required');
    return;
  }
  form.elements.goals.value = profile.goals || '';
  form.elements.injuries.value = profile.injuries || '';
  form.elements.medicalHistory.value = profile.medicalHistory || '';
  form.elements.surgeryStatus.value = profile.surgeryStatus || 'unsure';
  form.elements.painLevel.value = profile.painLevel || 'unsure';
  [...form.querySelectorAll('[name="affectedJoints"]')].forEach((input) => { input.checked = profile.affectedJoints?.includes(input.value) || false; });
  $('#profileStatus').textContent = 'Profile loaded from your private Clerk metadata.';
  $('#breadcrumb').innerHTML = 'Your space <span>/</span> Overview';
  $('#recommendationResult').innerHTML = '<div class="empty-recommendation">Your profile is ready. Add a goal and consent to request suggestions.</div>';
  document.body.classList.remove('profile-required');
}
$('#profileForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const profile = {
    goals: form.elements.goals.value.trim(),
    affectedJoints: [...form.querySelectorAll('[name="affectedJoints"]:checked')].map((input) => input.value),
    injuries: form.elements.injuries.value.trim(),
    medicalHistory: form.elements.medicalHistory.value.trim(),
    surgeryStatus: form.elements.surgeryStatus.value,
    painLevel: form.elements.painLevel.value
  };
  $('#profileStatus').textContent = 'Saving…';
  try {
    await api('/api/profile', { method: 'PUT', body: JSON.stringify(profile) });
    $('#profileStatus').textContent = 'Saved privately to your Clerk account.';
    document.body.classList.remove('profile-required');
    $('#breadcrumb').innerHTML = 'Your space <span>/</span> Overview';
    showToast('Your movement profile was saved.');
  } catch (error) { $('#profileStatus').textContent = error.message; }
});

$('#recommendForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  if (!form.elements.consent.checked) return;
  const button = $('#recommendButton');
  button.disabled = true;
  button.textContent = 'Preparing suggestions…';
  $('#recommendationResult').innerHTML = '<div class="empty-recommendation">Reviewing your saved movement profile…</div>';
  try {
    const data = await api('/api/recommend', {
      method: 'POST',
      body: JSON.stringify({
        requirements: form.elements.requirements.value.trim(),
        consentToGemini: true,
        dailyCheckin: currentCheckin,
      }),
    });
    renderRecommendations(data);
  } catch (error) {
    $('#recommendationResult').innerHTML = `<div class="empty-recommendation error-message"></div>`;
    $('#recommendationResult .error-message').textContent = error.message;
  } finally { button.disabled = false; button.innerHTML = 'Suggest exercises <span>→</span>'; }
});
function renderRecommendations(data) {
  const root = $('#recommendationResult');
  root.replaceChildren();
  const summary = document.createElement('p');
  summary.className = data.needsClinicianReview ? 'review-banner' : 'recommend-summary';
  summary.textContent = data.summary || (data.needsClinicianReview ? 'Please check in with a physiotherapist before trying new movements.' : 'Suggestions based on your profile:');
  root.append(summary);
  if (data.needsClinicianReview) {
    const review = document.createElement('div'); review.className = 'review-banner'; review.textContent = 'A clinician should review your current symptoms or recovery needs before exercise suggestions are used.'; root.append(review);
  }
  for (const exercise of data.exercises || []) {
    const card = document.createElement('article'); card.className = 'suggestion-item';
    const title = document.createElement('strong'); title.textContent = exercise.name;
    const reason = document.createElement('p'); reason.textContent = exercise.reason;
    const cue = document.createElement('small');
    const repsPart = exercise.suggestedReps ? ` · ${exercise.suggestedReps}` : '';
    cue.textContent = `${exercise.durationMinutes} min${repsPart} · ${exercise.cue}`;
    card.append(title, reason, cue);
    const shortDemo = document.createElement('a');
    const shortsSearch = new URL('https://www.youtube.com/results');
    shortsSearch.searchParams.set('search_query', `${exercise.name} exercise demonstration shorts`);
    // YouTube's current Shorts type filter; the query also includes "shorts" as a graceful fallback.
    shortsSearch.searchParams.set('sp', 'EgIQCQ==');
    shortDemo.href = shortsSearch.toString();
    shortDemo.target = '_blank';
    shortDemo.rel = 'noopener noreferrer';
    shortDemo.className = 'short-demo-link';
    shortDemo.setAttribute('aria-label', `Find YouTube Shorts demonstrating ${exercise.name}`);
    const play = document.createElement('span'); play.className = 'short-demo-play'; play.setAttribute('aria-hidden', 'true'); play.textContent = '▶';
    const shortCopy = document.createElement('span'); shortCopy.className = 'short-demo-copy';
    const shortLabel = document.createElement('small'); shortLabel.textContent = `YOUTUBE SHORTS · ${exercise.name}`;
    const shortTitle = document.createElement('strong'); shortTitle.textContent = 'Watch a quick how-to';
    shortCopy.append(shortLabel, shortTitle);
    const shortArrow = document.createElement('span'); shortArrow.className = 'short-demo-arrow'; shortArrow.setAttribute('aria-hidden', 'true'); shortArrow.textContent = '↗';
    shortDemo.append(play, shortCopy, shortArrow);
    card.append(shortDemo);
    if (exercise.stopIf) {
      const stop = document.createElement('small');
      stop.className = 'caution-note';
      stop.textContent = `Stop if: ${exercise.stopIf}`;
      card.append(stop);
    }
    if (exercise.liveMode) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'track-btn';
      btn.textContent = 'Practice with live AI form coach →';
      btn.addEventListener('click', () => {
        const select = $('#liveExercise');
        if ([...select.options].some((o) => o.value === exercise.liveMode)) {
          select.value = exercise.liveMode;
          select.dispatchEvent(new Event('change'));
        }
        $('#session')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
      card.append(btn);
    }
    root.append(card);
  }
  for (const cautionText of data.cautions || []) { const caution = document.createElement('p'); caution.className = 'caution-note'; caution.textContent = `• ${cautionText}`; root.append(caution); }
  if (!data.exercises?.length && !data.needsClinicianReview) { const none = document.createElement('p'); none.className = 'caution-note'; none.textContent = 'No suitable movements were returned. Try a physiotherapist reviewed plan.'; root.append(none); }
}

const feedbackMessages = {
  auto: 'Perform any exercise (squat, lunge, curl, raise, shoulder press, row, push-up, sit-up, jumping jack, leg lift). AI recognizes it automatically.',
  'shoulder-rolls': 'Gently lift both shoulders, then relax them to complete one rep. This camera estimate does not measure circular shoulder rolls.',
  'neck-range': 'Turn your head gently to either side, then return to your comfortable center position to complete one rep.'
};
function renderFormCues(cues = []) {
  const list = $('#formCues');
  if (!list) return;
  if (!cues.length) {
    list.hidden = true;
    list.replaceChildren();
    return;
  }
  list.replaceChildren();
  for (const text of cues) {
    const li = document.createElement('li');
    li.textContent = text;
    list.append(li);
  }
  list.hidden = false;
}
function updateMovementMetrics() {
  const mode = $('#liveExercise').value;
  if (mode === 'neck-range') {
    $('#detectedMetricCell').firstChild.textContent = 'Mode ';
    $('#detectedMetric').textContent = 'Head turns';
    $('#formMetricCell').firstChild.textContent = 'Head tilt ';
    $('#angleMetricCell').firstChild.textContent = 'Head turn / tilt ';
  } else if (mode === 'shoulder-rolls') {
    $('#detectedMetricCell').firstChild.textContent = 'Mode ';
    $('#detectedMetric').textContent = 'Shoulder lifts';
    $('#formMetricCell').firstChild.textContent = 'Shoulder level ';
    $('#angleMetricCell').firstChild.textContent = 'Shoulder lift ';
  } else {
    $('#detectedMetricCell').firstChild.textContent = 'Detected ';
    $('#formMetricCell').firstChild.textContent = 'Form score ';
    $('#angleMetricCell').firstChild.textContent = 'Joint angles ';
    $('#detectedMetric').textContent = EXERCISE_CATALOG[mode]?.label || 'Auto-detect';
  }
  $('#formMetric').textContent = '—';
  $('#angleMetric').textContent = '—';
}
updateMovementMetrics();
$('#liveExercise').addEventListener('change', () => {
  repCount = 0; raised = false; neckNeutralTurn = null; shoulderNeutralLift = null; kinematicFrames = [];
  activeHighlightJoints = new Set();
  onnxCoach.reset();
  $('#repMetric').textContent = '0';
  renderFormCues([]);
  updateMovementMetrics();
  const mode = $('#liveExercise').value;
  const cat = EXERCISE_CATALOG[mode];
  setStatus(feedbackMessages[mode] || (cat ? `${cat.label}: ${cat.cue}` : 'Move slowly within your comfortable range.'));
});
$('#cameraButton').addEventListener('click', async () => {
  if (cameraStream) { stopCamera(); return; }
  if (!navigator.mediaDevices?.getUserMedia) { showToast('Camera access needs HTTPS or localhost.'); return; }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    const video = $('#cameraVideo'); video.classList.remove('uploaded-video'); video.src = ''; video.srcObject = cameraStream; video.hidden = false; await video.play();
    $('#cameraPlaceholder').hidden = true; $('#cameraStatus').textContent = 'Camera preview on · local processing';
    $('#cameraButton').classList.add('camera-on'); $('#cameraButton').innerHTML = '<span>◉</span> Stop camera';
    $('#poseBadge').classList.add('live'); $('#poseBadge').querySelector('span:last-child').textContent = 'Starting AI models…';
    setStatus('Loading 3D pose tracking and on-device ONNX form assessment model…');
    await startPoseModel();
  } catch (error) {
    stopCamera();
    setStatus(error.name === 'NotAllowedError' ? 'Camera permission was declined. Enable it in browser settings, then try again.' : `Could not start pose tracking: ${error.message}`, 'warning');
  }
});
async function startPoseModel() {
  const vision = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm');
  const options = {
    baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' },
    runningMode: 'VIDEO', numPoses: 1, minPoseDetectionConfidence: 0.55, minPosePresenceConfidence: 0.55, minTrackingConfidence: 0.5
  };
  const posePromise = PoseLandmarker.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: 'GPU' } })
    .catch(() => PoseLandmarker.createFromOptions(vision, options));
  const [landmarker] = await Promise.all([
    posePromise,
    onnxCoach.init().catch((err) => { console.warn('ONNX form model init failed:', err); })
  ]);
  poseLandmarker = landmarker;
  onnxCoach.reset();
  $('#poseBadge').querySelector('span:last-child').textContent = onnxCoach.session ? 'On-device 3D + AI form coach' : 'On-device pose tracking';
  setStatus('Keep your upper body (and legs for standing moves) in view. AI cues stay on-device; stop if anything hurts.');
  predictFrame();
}
function predictFrame() {
  const video = $('#cameraVideo');
  if (!poseLandmarker || video.readyState < 2) { animationFrame = requestAnimationFrame(predictFrame); return; }
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    try {
      const result = poseLandmarker.detectForVideo(video, performance.now());
      const points = Array.isArray(result.landmarks?.[0]) ? result.landmarks[0] : [];
      const worldPoints = Array.isArray(result.worldLandmarks?.[0]) ? result.worldLandmarks[0] : [];
      drawPose(points);
      processPose(points, worldPoints);
    } catch (error) {
      console.error('Pose tracking frame failed:', error);
      setStatus('Pose tracking stopped after a processing error. Stop and restart the camera to try again.', 'warning');
      return;
    }
  }
  animationFrame = requestAnimationFrame(predictFrame);
}
function drawPose(landmarks, mirror = true) {
  const canvas = $('#poseCanvas'); const video = $('#cameraVideo');
  const width = video.clientWidth; const height = video.clientHeight;
  if (!width || !height) return;
  if (canvas.width !== width * devicePixelRatio || canvas.height !== height * devicePixelRatio) { canvas.width = width * devicePixelRatio; canvas.height = height * devicePixelRatio; }
  canvas.style.width = `${width}px`; canvas.style.height = `${height}px`;
  const ctx = canvas.getContext('2d'); ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0); ctx.clearRect(0, 0, width, height);
  if (!landmarks.length) return;

  let drawW = width; let drawH = height; let offsetX = 0; let offsetY = 0;
  if (!mirror && video.videoWidth && video.videoHeight) {
    const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
    drawW = video.videoWidth * scale;
    drawH = video.videoHeight * scale;
    offsetX = (width - drawW) / 2;
    offsetY = (height - drawH) / 2;
  }

  ctx.save();
  if (mirror) { ctx.translate(width, 0); ctx.scale(-1, 1); }
  ctx.lineWidth = 2.5;
  for (const [a, b] of POSE_CONNECTIONS) {
    if ((landmarks[a]?.visibility ?? 0) < 0.45 || (landmarks[b]?.visibility ?? 0) < 0.45) continue;
    const warn = activeHighlightJoints.has(a) || activeHighlightJoints.has(b);
    ctx.strokeStyle = warn ? '#f29e4c' : '#b5e388';
    ctx.beginPath();
    ctx.moveTo(offsetX + landmarks[a].x * drawW, offsetY + landmarks[a].y * drawH);
    ctx.lineTo(offsetX + landmarks[b].x * drawW, offsetY + landmarks[b].y * drawH);
    ctx.stroke();
  }
  landmarks.forEach((point, idx) => {
    if ((point.visibility ?? 0) < 0.45) return;
    const warn = activeHighlightJoints.has(idx);
    ctx.fillStyle = warn ? '#ffb469' : '#f5fff0';
    ctx.beginPath();
    ctx.arc(offsetX + point.x * drawW, offsetY + point.y * drawH, warn ? 4.5 : 3, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.restore();
}
function processPose(points, worldPoints) {
  if (!points.length) { setStatus('I can’t see a full pose yet. Adjust the camera or your position.'); $('#visibilityMetric').textContent = 'No pose'; return; }
  const mode = $('#liveExercise').value;
  if (mode === 'auto-kinematic') {
    const bodyIndices = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
    const vis = bodyIndices.filter((i) => (points[i]?.visibility ?? 0) > 0.4).length / bodyIndices.length;
    $('#visibilityMetric').textContent = `${Math.round(vis * 100)}%`;
    kinematicFrames.push(points);
    if (kinematicFrames.length > 300) kinematicFrames.shift();
    if (kinematicFrames.length >= 30 && kinematicFrames.length % 15 === 0) {
      const features = extractKinematicFeatures(kinematicFrames, 30);
      const pred = classifyExercise(features);
      const metrics = computeClinicalMetrics(kinematicFrames, pred.label, 30);
      renderKinematicReport(pred, metrics, 'Live webcam session');
      setStatus(`Detected ${pred.displayName} (${Math.round(pred.confidence * 100)}% confidence) · ROM ${metrics.primaryRom}° · Symmetry ${metrics.symmetry}%`, 'success');
    } else if (kinematicFrames.length < 30) {
      setStatus('Collecting movement frames for exercise classification…');
    }
    return;
  }
  const required = mode === 'neck-range' ? [0, 7, 8, 11, 12]
    : mode === 'shoulder-rolls' ? [11, 12, 23, 24]
      : [11, 12, 13, 14, 15, 16];
  const visible = required.filter((i) => (points[i]?.visibility ?? 0) > 0.5).length / required.length;
  $('#visibilityMetric').textContent = `${Math.round(visible * 100)}%`;
  if (visible < 0.6) {
    const guidance = mode === 'neck-range' ? 'Keep your face and both shoulders in view.'
      : mode === 'shoulder-rolls' ? 'Keep both shoulders and hips in view.'
        : 'Keep your shoulders, elbows, and wrists in view.';
    setStatus(`${guidance} Move into a brighter, wider camera view.`); return;
  }

  if (mode === 'neck-range') {
    const head = estimateHeadTurn(points);
    $('#angleMetric').textContent = head ? `${head.turn > 0 ? '+' : ''}${head.turn}° / ${head.tilt > 0 ? '+' : ''}${head.tilt}°` : '—';
    $('#formMetric').textContent = head ? `${Math.abs(head.tilt)}°` : '—';
    if (!head) { setStatus('Keep your face and both shoulders in view to estimate head movement.'); return; }
    if (neckNeutralTurn === null) neckNeutralTurn = head.turn;
    const turnFromNeutral = Math.abs(head.turn - neckNeutralTurn);
    if (turnFromNeutral > 8 && !raised) { repCount += 1; raised = true; $('#repMetric').textContent = String(repCount); }
    if (turnFromNeutral < 5 && raised) raised = false;
    if (Math.abs(head.tilt) > 20) setStatus('Your head tilt estimate is large. Keep the movement gentle and comfortable.', 'warning');
    else if (raised) setStatus('Head turn counted. Return gently toward center to reset for the next rep.', 'success');
    else setStatus('Turn gently to either side, then return to center. Stop if you feel pain or dizziness.', 'info');
    return;
  }
  if (mode === 'shoulder-rolls') {
    const tilt = estimateShoulderTilt(points);
    if (tilt === null) { setStatus(feedbackMessages[mode]); return; }
    $('#formMetric').textContent = `${tilt > 0 ? '+' : ''}${Math.round(tilt)}°`;
    const lift = estimateShoulderLift(points);
    if (lift === null) { setStatus('Keep both shoulders and hips in view to count shoulder lifts.'); return; }
    $('#angleMetric').textContent = `${Math.round(lift * 100)}%`;
    if (shoulderNeutralLift === null) shoulderNeutralLift = lift;
    if (lift > shoulderNeutralLift + 0.02 && !raised) { repCount += 1; raised = true; $('#repMetric').textContent = String(repCount); }
    if (lift < shoulderNeutralLift + 0.01 && raised) raised = false;
    if (Math.abs(tilt) > 18) setStatus('Your shoulders look uneven in this camera view. Settle into a comfortable position.', 'warning');
    else if (raised) setStatus('Shoulder lift counted. Relax your shoulders to reset for the next rep.', 'success');
    else setStatus('Gently lift both shoulders, then relax. Stop if this causes discomfort.', 'info');
    return;
  }

  if (worldPoints.length < 25) { setStatus('3D pose landmarks are unavailable for movement analysis.'); return; }
  onnxCoach.processFrame(worldPoints, points, performance.now(), mode).then((res) => {
    if (!res?.hasPose) return;
    const { kin, repCompleted, repCount: aiReps, assessment } = res;
    if (repCompleted) {
      repCount = aiReps;
      $('#repMetric').textContent = String(repCount);
    }
    const isLowerEx = assessment && ['squat', 'forward_lunge', 'side_lunge', 'high_knee_march', 'sit_to_stand', 'straight_leg_raise', 'leg_abduction', 'side_tap', 'situps', 'jumping_jacks'].includes(assessment.exercise);
    $('#angleMetric').textContent = isLowerEx
      ? `Kn ${Math.round(Math.min(kin.lKn, kin.rKn))}° · Sp ${Math.round(kin.spineTilt)}°`
      : `Sh ${Math.round(kin.shMax)}° · El ${Math.round(Math.min(kin.lEl, kin.rEl))}°`;

    if (assessment) {
      const confPct = Math.round(assessment.confidence * 100);
      $('#detectedMetric').textContent = assessment.isRest
        ? 'At rest'
        : (mode === 'auto' ? `${assessment.label} (${confPct}%)` : assessment.label);
      $('#formMetric').textContent = assessment.isRest
        ? 'Ready'
        : `${assessment.formScore}% · ${assessment.needsCorrection ? 'Fix' : 'Good'}`;
      activeHighlightJoints = assessment.highlightJoints || new Set();
      if (repCompleted || performance.now() - lastCueAt > 750) {
        lastCueAt = performance.now();
        setStatus(assessment.summary, assessment.kind);
        renderFormCues(assessment.cues);
      }
    }
  }).catch(() => {});
}
function estimateHeadTurn(points) {
  if (![0, 7, 8, 11, 12].every((i) => (points[i]?.visibility ?? 0) > 0.45)) return null;
  const earMidX = (points[7].x + points[8].x) / 2;
  const halfEarWidth = Math.abs(points[8].x - points[7].x) / 2;
  const turn = Math.atan2(points[0].x - earMidX, halfEarWidth || 0.001) * (180 / Math.PI);
  const earTilt = Math.atan2(points[8].y - points[7].y, points[8].x - points[7].x);
  const shoulderTilt = Math.atan2(points[12].y - points[11].y, points[12].x - points[11].x);
  const tilt = ((earTilt - shoulderTilt + Math.PI / 2) % Math.PI + Math.PI) % Math.PI - Math.PI / 2;
  return { turn: Math.round(turn), tilt: Math.round(tilt * (180 / Math.PI)) };
}
function estimateShoulderTilt(points) {
  if (![11, 12].every((i) => (points[i]?.visibility ?? 0) > 0.45)) return null;
  return Math.atan2(points[12].y - points[11].y, points[12].x - points[11].x) * (180 / Math.PI);
}
function estimateShoulderLift(points) {
  if (![11, 12, 23, 24].every((i) => (points[i]?.visibility ?? 0) > 0.55)) return null;
  const shoulderX = (points[11].x + points[12].x) / 2;
  const shoulderY = (points[11].y + points[12].y) / 2;
  const hipX = (points[23].x + points[24].x) / 2;
  const hipY = (points[23].y + points[24].y) / 2;
  const torsoLength = Math.hypot(hipX - shoulderX, hipY - shoulderY);
  return torsoLength > 0 ? (hipY - shoulderY) / torsoLength : null;
}
function stopCamera() {
  cancelAnimationFrame(animationFrame);
  poseLandmarker?.close(); poseLandmarker = null;
  cameraStream?.getTracks().forEach((track) => track.stop()); cameraStream = null;
  raised = false; neckNeutralTurn = null; shoulderNeutralLift = null;
  activeHighlightJoints = new Set();
  onnxCoach.reset();
  renderFormCues([]);
  $('#cameraVideo').srcObject = null; $('#cameraVideo').src = ''; $('#cameraVideo').classList.remove('uploaded-video'); $('#cameraVideo').hidden = true; $('#cameraPlaceholder').hidden = false;
  const canvas = $('#poseCanvas'); canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  $('#cameraButton').classList.remove('camera-on'); $('#cameraButton').innerHTML = '<span>⌾</span> Start camera';
  $('#cameraStatus').textContent = 'Camera is off'; $('#poseBadge').classList.remove('live'); $('#poseBadge').querySelector('span:last-child').textContent = 'Camera off';
  $('#visibilityMetric').textContent = '—';
  updateMovementMetrics();
}

const moodAdvice = { Tight: 'Take it extra gently or rest. Don’t exercise through pain.', Okay: 'Go slowly, stay comfortable, and pause if anything feels unusual.', Good: 'Keep your movement steady and within a comfortable range.', Great: 'Build gradually. You can always take a break.' };
document.querySelectorAll('.mood-option').forEach((button) => button.addEventListener('click', () => {
  document.querySelectorAll('.mood-option').forEach((option) => option.classList.remove('active'));
  button.classList.add('active');
  currentCheckin = button.dataset.mood || '';
  $('#checkinResult').textContent = moodAdvice[button.dataset.mood];
  if (button.dataset.mood === 'Tight') setStatus('You reported feeling tight. Consider resting; don’t push through discomfort.', 'warning');
}));
$('.today-label').textContent = new Date().toLocaleDateString(undefined, { weekday: 'long', month: 'long', day: 'numeric' });
document.querySelectorAll('.nav-link').forEach((link) => link.addEventListener('click', () => {
  document.querySelectorAll('.nav-link').forEach((item) => item.classList.remove('active'));
  link.classList.add('active');
}));
window.addEventListener('beforeunload', () => {
  stopCamera();
  threeScenes?.destroy();
});

// Initialize Three.js 3D Landing Visualizations & Interactive Controls
(function setupLandingExperience() {
  const heroCanvas = $('#heroThreeCanvas');
  const jointCanvas = $('#jointShowcaseCanvas');
  if (!heroCanvas && !jointCanvas) return;

  let currentHeroExercise = 'squat';
  let currentXRayMode = false;
  let currentPaused = false;
  let currentJointMode = 'knee';

  import('./three/biomechanicsScene.js')
    .then(({ initLandingThreeScenes }) => {
      threeScenes = initLandingThreeScenes({
        heroCanvas,
        jointCanvas,
        onHeroTelemetry: ({ label, angleDeg, symmetryPct }) => {
          if ($('#lpHudAngleLabel')) $('#lpHudAngleLabel').textContent = label;
          if ($('#lpHudAngleVal')) $('#lpHudAngleVal').textContent = `${angleDeg}°`;
          if ($('#lpHudSymmetry')) $('#lpHudSymmetry').textContent = `${symmetryPct}%`;
        }
      });
      threeScenes.setActive(document.body.classList.contains('landing-active'));
      threeScenes.hero?.setExercise(currentHeroExercise);
      threeScenes.hero?.setXRayMode(currentXRayMode);
      threeScenes.hero?.setPaused(currentPaused);
      threeScenes.joint?.setMode(currentJointMode, Number($('#lpJointSlider')?.value || 75));
    })
    .catch((err) => console.warn('3D scene initialization skipped:', err));

  function selectHeroExercise(exKey) {
    currentHeroExercise = exKey;
    threeScenes?.hero?.setExercise(exKey);
    document.querySelectorAll('[data-hero-ex]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.heroEx === exKey);
    });
    document.querySelectorAll('[data-sync-ex]').forEach((card) => {
      card.classList.toggle('active', card.dataset.syncEx === exKey);
    });
  }

  document.querySelectorAll('[data-hero-ex]').forEach((btn) => {
    btn.addEventListener('click', () => selectHeroExercise(btn.dataset.heroEx));
  });

  document.querySelectorAll('[data-sync-ex]').forEach((card) => {
    card.addEventListener('click', () => {
      selectHeroExercise(card.dataset.syncEx);
      $('#heroThreeCanvas')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
  });

  const xRayBtn = $('#lpXRayBtn');
  if (xRayBtn) {
    xRayBtn.addEventListener('click', () => {
      currentXRayMode = !xRayBtn.classList.contains('active');
      xRayBtn.classList.toggle('active', currentXRayMode);
      xRayBtn.setAttribute('aria-pressed', String(currentXRayMode));
      threeScenes?.hero?.setXRayMode(currentXRayMode);
    });
  }

  const pauseBtn = $('#lpPause3DBtn');
  if (pauseBtn) {
    pauseBtn.addEventListener('click', () => {
      currentPaused = !pauseBtn.classList.contains('active');
      pauseBtn.classList.toggle('active', currentPaused);
      pauseBtn.setAttribute('aria-pressed', String(currentPaused));
      pauseBtn.textContent = currentPaused ? 'Resume' : 'Pause';
      threeScenes?.hero?.setPaused(currentPaused);
    });
  }

  const JOINT_CONFIG = {
    knee: {
      min: 0, max: 140, defaultDeg: 75,
      canvasLabel: '3D Knee Goniometer · Move cursor to tilt',
      presets: [
        { label: 'Extension (10°)', deg: 10 },
        { label: 'Gentle (65°)', deg: 65 },
        { label: 'Target Squat (115°)', deg: 115 }
      ],
      zone: (d) => (d <= 25 ? 'Near Full Extension' : d <= 95 ? 'Gentle Recovery ROM' : 'Deep Flexion Range'),
      note: '<strong>Knee Flexion (Squat & Forward Lunge):</strong> Measures hip–knee–ankle vector angle across frames. Rep counting tracks smooth flexion and extension without requiring deep pain-provoking bends.'
    },
    shoulder: {
      min: 0, max: 165, defaultDeg: 85,
      canvasLabel: '3D Shoulder Elevation · Move cursor to tilt',
      presets: [
        { label: 'Rest (15°)', deg: 15 },
        { label: 'Seated Raise (75°)', deg: 75 },
        { label: 'Wall Walk Peak (150°)', deg: 150 }
      ],
      zone: (d) => (d <= 35 ? 'Resting Range' : d <= 110 ? 'Comfortable Elevation' : 'Overhead Reach Zone'),
      note: '<strong>Shoulder Elevation (Arm Raise & Wall Walk):</strong> Tracks hip–shoulder–elbow angle in 3D world space. Wide hysteresis counts comfortable partial raises while warning against sudden asymmetric strain.'
    },
    neck: {
      min: -60, max: 60, defaultDeg: 28,
      canvasLabel: '3D Cervical Rotation · Move cursor to tilt',
      presets: [
        { label: 'Left (-40°)', deg: -40 },
        { label: 'Center (0°)', deg: 0 },
        { label: 'Right (+40°)', deg: 40 }
      ],
      zone: (d) => (Math.abs(d) <= 12 ? 'Neutral Alignment' : Math.abs(d) <= 45 ? 'Gentle Turn Range' : 'End-Range Turn'),
      note: '<strong>Cervical Rotation (Gentle Head Turns):</strong> Approximates horizontal head turn and lateral tilt relative to ear and shoulder landmarks, pausing cues if excessive tilt is detected.'
    }
  };

  const slider = $('#lpJointSlider');
  const degDisplay = $('#lpJointDegDisplay');
  const zoneBadge = $('#lpJointZoneBadge');
  const noteBox = $('#lpJointNote');
  const canvasLabel = $('#lpJointCanvasLabel');
  const presetBtns = document.querySelectorAll('[data-preset]');

  function syncJointUI(deg) {
    const cfg = JOINT_CONFIG[currentJointMode];
    const num = Number(deg);
    if (degDisplay) degDisplay.textContent = `${num > 0 && currentJointMode === 'neck' ? '+' : ''}${num}°`;
    if (zoneBadge) zoneBadge.textContent = cfg.zone(num);
    threeScenes?.joint?.setAngle(num);
  }

  function setJointMode(mode) {
    currentJointMode = mode;
    const cfg = JOINT_CONFIG[mode];
    document.querySelectorAll('[data-joint-mode]').forEach((t) => {
      t.classList.toggle('active', t.dataset.jointMode === mode);
    });
    if (slider) {
      slider.min = String(cfg.min);
      slider.max = String(cfg.max);
      slider.value = String(cfg.defaultDeg);
    }
    if (noteBox) noteBox.innerHTML = cfg.note;
    if (canvasLabel) canvasLabel.textContent = cfg.canvasLabel;
    presetBtns.forEach((btn, idx) => {
      const p = cfg.presets[idx];
      if (!p) return;
      btn.textContent = p.label;
      btn.dataset.presetDeg = String(p.deg);
    });
    threeScenes?.joint?.setMode(mode, cfg.defaultDeg);
    syncJointUI(cfg.defaultDeg);
  }

  document.querySelectorAll('[data-joint-mode]').forEach((tab) => {
    tab.addEventListener('click', () => setJointMode(tab.dataset.jointMode));
  });
  slider?.addEventListener('input', (e) => syncJointUI(e.target.value));
  presetBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const deg = Number(btn.dataset.presetDeg || 45);
      if (slider) slider.value = String(deg);
      syncJointUI(deg);
    });
  });
  setJointMode('knee');

  $('#lpSignInBtn')?.addEventListener('click', () => openAuthModal('sign-in'));
  $('#lpGetStartedBtn')?.addEventListener('click', () => openAuthModal('sign-up'));
  $('#lpHeroStartBtn')?.addEventListener('click', () => openAuthModal('sign-up'));
  $('#lpFooterStartBtn')?.addEventListener('click', () => openAuthModal('sign-up'));
  $('#lpPreviewLabBtn')?.addEventListener('click', () => enterAppWorkspace('#session'));
  $('#lpFooterLabBtn')?.addEventListener('click', () => enterAppWorkspace('#session'));
  $('#backToLandingBtn')?.addEventListener('click', showLandingPage);
})();

clerkInitPromise = initializeClerk().catch((error) => {
  console.warn('Clerk initialization skipped/failed:', error);
  clerkInitError = error;
  $('#authButton').textContent = 'Sign in unavailable';
  $('#signInNotice').textContent = 'Secure sign-in could not connect right now. On-device camera & video analysis remain available.';
});

let latestReportData = null;
const EXERCISE_DISPLAY = {
  squat: 'Squat',
  forward_lunge: 'Forward Lunge',
  single_leg_balance: 'Single-Leg Balance',
  wall_walk: 'Wall Walk'
};

function renderKinematicReport(pred, metrics, sourceLabel) {
  latestReportData = { pred, metrics, sourceLabel, generatedAt: new Date().toISOString() };
  if ($('#detectedMetric')) $('#detectedMetric').textContent = `${pred.displayName} (${Math.round(pred.confidence * 100)}%)`;
  if ($('#formMetric')) $('#formMetric').textContent = `${metrics.smoothness} / 100`;
  if ($('#angleMetric')) $('#angleMetric').textContent = `${metrics.primaryRom}° ROM`;
  $('#repMetric').textContent = String(metrics.reps);

  $('#kinematicReportPanel').hidden = false;
  $('#downloadReportBtn').hidden = false;
  if ($('#videoAnalysisHint')) $('#videoAnalysisHint').hidden = true;
  $('#reportTitle').textContent = sourceLabel;
  $('#reportExercise').textContent = `${pred.displayName} (${Math.round(pred.confidence * 100)}%)`;
  $('#reportReps').textContent = String(metrics.reps);
  $('#reportRom').textContent = `${metrics.primaryRom}°`;
  $('#reportSymmetry').textContent = `${metrics.symmetry}%`;
  $('#reportSmoothness').textContent = `${metrics.smoothness} / 100`;
  $('#reportKneeHip').textContent = `${metrics.kneeRom}° / ${metrics.hipRom}°`;
  $('#reportShoulder').textContent = `${metrics.shoulderRom}°`;
  $('#reportDuration').textContent = `${metrics.durationSec}s`;

  const probList = $('#reportProbList');
  probList.replaceChildren();
  const entries = Object.entries(pred.probabilities).sort((a, b) => b[1] - a[1]);
  for (const [cls, prob] of entries) {
    const pct = Math.round(prob * 100);
    const row = document.createElement('div');
    row.className = 'prob-row';
    const label = document.createElement('span');
    label.textContent = EXERCISE_DISPLAY[cls] || cls;
    const bar = document.createElement('div');
    bar.className = 'prob-bar';
    const fill = document.createElement('span');
    fill.style.width = `${pct}%`;
    bar.append(fill);
    const val = document.createElement('strong');
    val.textContent = `${pct}%`;
    row.append(label, bar, val);
    probList.append(row);
  }
}

function readAnalysisHistory() {
  try {
    const parsed = JSON.parse(localStorage.getItem(ANALYSIS_HISTORY_KEY) || '[]');
    return Array.isArray(parsed) ? parsed.filter((item) => item && typeof item.title === 'string' && typeof item.createdAt === 'string').slice(0, 10) : [];
  } catch { return []; }
}
function renderAnalysisHistory() {
  const root = $('#analysisHistory');
  if (!root) return;
  root.replaceChildren();
  const history = readAnalysisHistory();
  if (!history.length) {
    const empty = document.createElement('p'); empty.className = 'history-empty';
    empty.textContent = 'Your completed video analyses will appear here.'; root.append(empty); return;
  }
  for (const item of history) {
    const row = document.createElement('div'); row.className = 'history-item';
    const name = document.createElement('strong'); name.textContent = item.title;
    const detail = document.createElement('span');
    detail.textContent = `${item.exercise} · ${item.reps} reps · ${item.rom}° ROM · ${new Date(item.createdAt).toLocaleString()}`;
    row.append(name, detail); root.append(row);
  }
}
function saveAnalysisHistory(pred, metrics, fileName) {
  const item = { title: fileName.slice(0, 120), exercise: pred.displayName, reps: metrics.reps, rom: metrics.primaryRom, createdAt: new Date().toISOString() };
  try { localStorage.setItem(ANALYSIS_HISTORY_KEY, JSON.stringify([item, ...readAnalysisHistory()].slice(0, 10))); }
  catch { showToast('Analysis completed, but browser storage is unavailable.'); }
  renderAnalysisHistory();
}
$('#clearHistoryButton')?.addEventListener('click', () => {
  try { localStorage.removeItem(ANALYSIS_HISTORY_KEY); } catch { /* History remains unavailable in restricted storage modes. */ }
  renderAnalysisHistory();
});
renderAnalysisHistory();

$('#downloadReportBtn')?.addEventListener('click', () => {
  if (!latestReportData) return;
  const { pred, metrics, sourceLabel, generatedAt } = latestReportData;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const rows = Object.entries(pred.probabilities)
    .sort((a, b) => b[1] - a[1])
    .map(([cls, p]) => `<tr><td>${esc(EXERCISE_DISPLAY[cls] || cls)}</td><td>${Math.round(p * 100)}%</td></tr>`)
    .join('');
  const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Physio-Vision Clinical Report</title><style>body{font-family:system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;color:#183832}h1{margin-bottom:4px}.meta{color:#66756e;font-size:13px;margin-bottom:24px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}.card{background:#f5f8f2;border:1px solid #e2eadb;border-radius:10px;padding:12px}.card span{display:block;font-size:12px;color:#62756a}.card strong{font-size:20px;display:block;margin-top:4px}table{width:100%;border-collapse:collapse;margin-top:16px}td,th{text-align:left;padding:8px 10px;border-bottom:1px solid #e7ece4}</style></head><body><h1>Physio-Vision Kinematic Report</h1><p class="meta">Source: ${esc(sourceLabel)} · Generated: ${esc(new Date(generatedAt).toLocaleString())}</p><div class="grid"><div class="card"><span>Detected Exercise</span><strong>${esc(pred.displayName)} (${Math.round(pred.confidence * 100)}%)</strong></div><div class="card"><span>Repetitions</span><strong>${metrics.reps}</strong></div><div class="card"><span>Primary ROM</span><strong>${metrics.primaryRom}°</strong></div><div class="card"><span>Bilateral Symmetry</span><strong>${metrics.symmetry}%</strong></div><div class="card"><span>Smoothness Score</span><strong>${metrics.smoothness} / 100</strong></div><div class="card"><span>Knee ROM</span><strong>${metrics.kneeRom}°</strong></div><div class="card"><span>Hip ROM</span><strong>${metrics.hipRom}°</strong></div><div class="card"><span>Shoulder ROM</span><strong>${metrics.shoulderRom}°</strong></div></div><h3>Exercise Classification Confidence</h3><table><thead><tr><th>Exercise</th><th>Confidence</th></tr></thead><tbody>${rows}</tbody></table><p class="meta" style="margin-top:28px">Student prototype · Estimates are derived from 2D MediaPipe pose landmarks and are not a clinical diagnosis.</p></body></html>`;
  const blob = new Blob([html], { type: 'text/html' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `kinematic-report-${pred.label}.html`;
  a.click();
  URL.revokeObjectURL(url);
});

$('#videoUpload')?.addEventListener('change', async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  if (cameraStream) stopCamera();
  $('#liveExercise').value = 'auto';
  updateMovementMetrics();

  const uploadLabel = $('#uploadButtonLabel');
  uploadLabel?.classList.add('disabled');
  $('#cameraStatus').textContent = `Analyzing "${file.name}"…`;
  $('#poseBadge').classList.add('live');
  $('#poseBadge').querySelector('span:last-child').textContent = 'Analyzing uploaded video…';
  setStatus(`Loading pose model to analyze "${file.name}" on-device…`);

  const video = $('#cameraVideo');
  const objectUrl = URL.createObjectURL(file);
  let landmarker = null;
  try {
    const vision = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm');
    const options = {
      baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' },
      runningMode: 'VIDEO',
      numPoses: 1
    };
    try { landmarker = await PoseLandmarker.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: 'GPU' } }); }
    catch { landmarker = await PoseLandmarker.createFromOptions(vision, options); }

    video.pause();
    video.srcObject = null;
    video.classList.add('uploaded-video');
    video.muted = true;
    video.playsInline = true;
    video.hidden = false;
    $('#cameraPlaceholder').hidden = true;
    video.src = objectUrl;

    await new Promise((resolve, reject) => {
      video.onloadedmetadata = resolve;
      video.onerror = () => reject(new Error('Could not decode video file. Try MP4 (H.264) or WebM.'));
    });

    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
    if (!duration) throw new Error('Video duration could not be read.');

    const sampleFps = Math.min(15, Math.max(8, Math.round(180 / Math.max(duration, 1))));
    const step = 1 / sampleFps;
    const frames = [];
    for (let t = 0; t < duration; t += step) {
      video.currentTime = t;
      await new Promise((resolve) => { video.onseeked = resolve; });
      const res = landmarker.detectForVideo(video, Math.round(t * 1000) + 1);
      const pts = res.landmarks?.[0] || [];
      if (pts.length) frames.push(pts);
      drawPose(pts, false);
      const pct = Math.min(99, Math.round((t / duration) * 100));
      $('#poseBadge').querySelector('span:last-child').textContent = `Analyzing video · ${pct}%`;
    }

    if (frames.length < 10) {
      setStatus('Not enough pose frames detected in the video. Ensure full body is visible.', 'warning');
      $('#poseBadge').classList.remove('live');
      $('#poseBadge').querySelector('span:last-child').textContent = 'Analysis incomplete';
      return;
    }

    const features = extractKinematicFeatures(frames, sampleFps);
    const pred = classifyExercise(features);
    const metrics = computeClinicalMetrics(frames, pred.label, sampleFps);
    renderKinematicReport(pred, metrics, `Video: ${file.name}`);
    saveAnalysisHistory(pred, metrics, file.name);
    $('#visibilityMetric').textContent = `${frames.length} frames`;
    $('#cameraStatus').textContent = `Analyzed "${file.name}" (${frames.length} frames)`;
    $('#poseBadge').classList.remove('live');
    $('#poseBadge').querySelector('span:last-child').textContent = `${pred.displayName} · ${Math.round(pred.confidence * 100)}%`;
    setStatus(`Video analyzed: ${pred.displayName} (${Math.round(pred.confidence * 100)}%) · ${metrics.reps} reps · ROM ${metrics.primaryRom}° · Symmetry ${metrics.symmetry}%`, 'success');
  } catch (err) {
    console.error('Video analysis failed:', err);
    $('#poseBadge').classList.remove('live');
    $('#poseBadge').querySelector('span:last-child').textContent = 'Analysis failed';
    setStatus(`Video analysis failed: ${err.message}`, 'warning');
  } finally {
    landmarker?.close();
    URL.revokeObjectURL(objectUrl);
    uploadLabel?.classList.remove('disabled');
    event.target.value = '';
  }
});



