// Browser helpers for microphone capture -> 16 kHz mono WAV -> STT & neural TTS playback
export { COACH_LANGUAGES } from './i18n.js';

const SARVAM_NATIVE_VOICE_CODES = new Set([
  'en-IN', 'kn-IN', 'hi-IN', 'ta-IN', 'te-IN', 'ml-IN', 'mr-IN', 'bn-IN', 'gu-IN', 'pa-IN', 'od-IN',
]);

let activeAudioElement = null;
let activeAudioObjectUrl = null;

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function base64WavToObjectUrl(audioBase64) {
  const binary = atob(audioBase64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return URL.createObjectURL(new Blob([bytes], { type: 'audio/wav' }));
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
  view.setUint8(8, 'W'.charCodeAt(0));
  view.setUint8(9, 'A'.charCodeAt(0));
  view.setUint8(10, 'V'.charCodeAt(0));
  view.setUint8(11, 'E'.charCodeAt(0));
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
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

export function isSpeakingNow() {
  if (activeAudioElement && !activeAudioElement.paused && !activeAudioElement.ended) {
    return true;
  }
  return Boolean('speechSynthesis' in window && window.speechSynthesis.speaking);
}

export function stopSpeaking() {
  if (activeAudioElement) {
    try {
      activeAudioElement.pause();
      activeAudioElement.removeAttribute('src');
      activeAudioElement.load();
    } catch {
      // ignore cleanup error
    }
    activeAudioElement = null;
  }
  if (activeAudioObjectUrl) {
    try { URL.revokeObjectURL(activeAudioObjectUrl); } catch { /* ignore */ }
    activeAudioObjectUrl = null;
  }
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }
}

export function playBase64Audio(audioBase64, fallbackText = '', languageCode = 'en-IN') {
  stopSpeaking();
  if (audioBase64) {
    try {
      const objectUrl = base64WavToObjectUrl(audioBase64);
      const audio = new Audio(objectUrl);
      activeAudioElement = audio;
      activeAudioObjectUrl = objectUrl;
      audio.addEventListener('ended', () => {
        if (activeAudioObjectUrl === objectUrl) {
          URL.revokeObjectURL(objectUrl);
          activeAudioObjectUrl = null;
          activeAudioElement = null;
        }
      }, { once: true });
      const playPromise = audio.play();
      if (playPromise && typeof playPromise.catch === 'function') {
        playPromise.catch((err) => {
          if (err?.name === 'AbortError') return;
          // Only use browser TTS for non-Indian languages where Sarvam neural voice is not used
          if (!SARVAM_NATIVE_VOICE_CODES.has(languageCode)) {
            speakWithBrowserFallback(fallbackText, languageCode);
          }
        });
      }
      return;
    } catch {
      // Ignore blob creation error
    }
  }
  // Never replace Kannada/Indian male Sarvam voice with mismatched browser female OS voice
  if (!SARVAM_NATIVE_VOICE_CODES.has(languageCode)) {
    speakWithBrowserFallback(fallbackText, languageCode);
  }
}

function speakWithBrowserFallback(text, languageCode) {
  if (!text || !('speechSynthesis' in window)) return;
  try {
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = languageCode || 'en-IN';
    utterance.rate = 0.98;
    const voices = window.speechSynthesis.getVoices?.() || [];
    const matching = voices.find((v) => v.lang?.toLowerCase() === (languageCode || '').toLowerCase())
      || voices.find((v) => v.lang?.toLowerCase().startsWith((languageCode || '').split('-')[0].toLowerCase()));
    if (matching) utterance.voice = matching;
    window.speechSynthesis.speak(utterance);
  } catch {
    // ignore speech synthesis errors
  }
}
