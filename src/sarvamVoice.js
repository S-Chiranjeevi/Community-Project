// Browser helpers for microphone capture -> 16 kHz mono WAV -> Sarvam STT / TTS playback

export const COACH_LANGUAGES = [
  { code: 'en-IN', label: 'English' },
  { code: 'hi-IN', label: 'हिन्दी (Hindi)' },
  { code: 'kn-IN', label: 'ಕನ್ನಡ (Kannada)' },
  { code: 'ta-IN', label: 'தமிழ் (Tamil)' },
  { code: 'te-IN', label: 'తెలుగు (Telugu)' },
  { code: 'ml-IN', label: 'മലയാളം (Malayalam)' },
  { code: 'mr-IN', label: 'मराठी (Marathi)' },
  { code: 'bn-IN', label: 'বাংলা (Bengali)' },
  { code: 'gu-IN', label: 'ગુજરાતી (Gujarati)' },
  { code: 'pa-IN', label: 'ਪੰਜਾਬੀ (Punjabi)' },
  { code: 'od-IN', label: 'ଓଡ଼ିଆ (Odia)' },
];

let activeAudioElement = null;

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function encodeMonoWav16k(floatSamples, sampleRate) {
  const targetRate = 16000;
  const ratio = sampleRate / targetRate;
  const targetLength = Math.max(1, Math.round(floatSamples.length / ratio));
  const buffer = new ArrayBuffer(44 + targetLength * 2);
  const view = new DataView(buffer);

  const writeString = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + targetLength * 2, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, targetLength * 2, true);

  let offset = 44;
  for (let i = 0; i < targetLength; i += 1) {
    const srcIdx = Math.min(floatSamples.length - 1, Math.floor(i * ratio));
    const sample = Math.max(-1, Math.min(1, floatSamples[srcIdx] || 0));
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    offset += 2;
  }
  return buffer;
}

export async function blobToWavBase64(blob) {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      const ctx = new AudioCtx();
      try {
        const arrayBuf = await blob.arrayBuffer();
        const decoded = await ctx.decodeAudioData(arrayBuf);
        const channelCount = decoded.numberOfChannels || 1;
        const length = decoded.length;
        const mono = new Float32Array(length);
        for (let ch = 0; ch < channelCount; ch += 1) {
          const data = decoded.getChannelData(ch);
          for (let i = 0; i < length; i += 1) mono[i] += data[i] / channelCount;
        }
        const wavBuffer = encodeMonoWav16k(mono, decoded.sampleRate);
        return {
          audioBase64: arrayBufferToBase64(wavBuffer),
          mimeType: 'audio/wav',
        };
      } finally {
        await ctx.close().catch(() => {});
      }
    }
  } catch {
    // Fall back to raw encoded blob if browser cannot decode
  }
  const rawBuffer = await blob.arrayBuffer();
  return {
    audioBase64: arrayBufferToBase64(rawBuffer),
    mimeType: blob.type || 'audio/webm',
  };
}

export async function startMicCapture() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Microphone capture is not supported in this browser.');
  }
  if (typeof MediaRecorder === 'undefined') {
    throw new Error('Audio recording is not supported in this browser.');
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const preferredTypes = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus'];
  const mimeType = preferredTypes.find((type) => MediaRecorder.isTypeSupported(type)) || '';
  const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
  const chunks = [];
  recorder.addEventListener('dataavailable', (event) => {
    if (event.data && event.data.size > 0) chunks.push(event.data);
  });

  const stopPromise = new Promise((resolve) => {
    recorder.addEventListener('stop', () => {
      stream.getTracks().forEach((track) => track.stop());
      resolve(new Blob(chunks, { type: recorder.mimeType || mimeType || 'audio/webm' }));
    }, { once: true });
  });

  recorder.start(250);
  return {
    stop() {
      if (recorder.state !== 'inactive') {
        recorder.stop();
      }
      return stopPromise;
    },
    cancel() {
      if (recorder.state !== 'inactive') {
        recorder.stop();
      }
      stream.getTracks().forEach((track) => track.stop());
    },
  };
}

export function stopSpeaking() {
  if (activeAudioElement) {
    try {
      activeAudioElement.pause();
      activeAudioElement.src = '';
    } catch {
      // ignore cleanup error
    }
    activeAudioElement = null;
  }
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }
}

export function playBase64Audio(audioBase64, fallbackText = '', languageCode = 'en-IN') {
  stopSpeaking();
  if (audioBase64) {
    try {
      const audio = new Audio(`data:audio/wav;base64,${audioBase64}`);
      activeAudioElement = audio;
      const playPromise = audio.play();
      if (playPromise && typeof playPromise.catch === 'function') {
        playPromise.catch(() => {
          speakWithBrowserFallback(fallbackText, languageCode);
        });
      }
      return;
    } catch {
      // Fallback below
    }
  }
  speakWithBrowserFallback(fallbackText, languageCode);
}

function speakWithBrowserFallback(text, languageCode) {
  if (!text || !('speechSynthesis' in window)) return;
  try {
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = languageCode || 'en-IN';
    utterance.rate = 0.98;
    window.speechSynthesis.speak(utterance);
  } catch {
    // ignore speech synthesis errors
  }
}
