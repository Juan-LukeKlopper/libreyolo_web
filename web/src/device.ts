import type { DeviceInfo } from './types';

// Minimal wasm module that validates only if the host supports the SIMD
// proposal (v128 return type / i8x16 ops).
const SIMD_TEST_MODULE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15,
  253, 98, 11,
]);

export function detectSimd(): boolean {
  try {
    return WebAssembly.validate(SIMD_TEST_MODULE);
  } catch {
    return false;
  }
}

// Fixed per page load.
export const simdSupported = detectSimd();
export const crossOriginIsolated = !!(typeof window !== 'undefined' && window.crossOriginIsolated);
export const sabSupported = typeof SharedArrayBuffer !== 'undefined';

export function detectBrowser(ua: string): string {
  if (/Edg\//.test(ua)) return 'Edge';
  if (/OPR\//.test(ua)) return 'Opera';
  if (/Chrome\//.test(ua)) return 'Chrome';
  if (/Firefox\//.test(ua)) return 'Firefox';
  if (/Safari\//.test(ua)) return 'Safari'; // checked after Chrome/Edge/Opera
  return 'Unknown';
}

export function detectOs(ua: string): string {
  if (/Windows/.test(ua)) return 'Windows';
  if (/Android/.test(ua)) return 'Android';
  if (/iPhone|iPad|iPod/.test(ua)) return 'iOS';
  if (/Mac OS X/.test(ua)) return 'macOS';
  if (/Linux/.test(ua)) return 'Linux';
  return 'Unknown';
}

/**
 * The WASM binary onnxruntime-web will load for a given (simd, threads) pair.
 * Threads require cross-origin isolation + SharedArrayBuffer; SIMD requires the
 * host to advertise v128 support.
 */
export function resolveWasmBinary(simd: boolean, threads: number): string {
  const useThreads = threads > 1 && sabSupported && crossOriginIsolated;
  const useSimd = simd && simdSupported;
  if (useThreads) return useSimd ? 'ort-wasm-simd-threaded.wasm' : 'ort-wasm-threaded.wasm';
  return useSimd ? 'ort-wasm-simd.wasm' : 'ort-wasm.wasm';
}

function safeOrtVersion(): string {
  try {
    if (typeof ort !== 'undefined' && ort?.env?.versions?.web) return ort.env.versions.web;
  } catch {
    // ignore: ort global not initialised
  }
  return 'unknown';
}

export function collectDeviceInfo(): DeviceInfo {
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const hasWindow = typeof window !== 'undefined';
  return {
    schema: 'dect-v1',
    timestamp: new Date().toISOString(),
    userAgent: ua,
    browser: detectBrowser(ua),
    os: detectOs(ua),
    platform: typeof navigator !== 'undefined' ? navigator.platform || '' : '',
    language: typeof navigator !== 'undefined' ? navigator.language || '' : '',
    hardwareConcurrency: typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 0 : 0,
    deviceMemoryGB: typeof navigator !== 'undefined' ? (navigator.deviceMemory ?? null) : null,
    crossOriginIsolated,
    sharedArrayBuffer: sabSupported,
    wasmSimdSupported: simdSupported,
    wasmThreadsSupported: sabSupported && crossOriginIsolated,
    screen: typeof screen !== 'undefined' ? `${screen.width}x${screen.height}` : '',
    viewport: hasWindow ? `${window.innerWidth}x${window.innerHeight}` : '',
    pixelRatio: hasWindow ? window.devicePixelRatio || 1 : 1,
    timezone: typeof Intl !== 'undefined' ? Intl.DateTimeFormat().resolvedOptions().timeZone || '' : '',
    ortVersion: safeOrtVersion(),
  };
}
