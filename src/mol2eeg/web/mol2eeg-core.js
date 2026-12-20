/**
 * mol2eeg browser core -- a direct port of the fast half of the Python pipeline.
 *
 * What runs here:
 *   - trilinear interpolation of the thalamic response surface (models/lut.py)
 *   - resynthesis of the thalamic drive from its harmonics (models/lut.py)
 *   - the Jansen-Rit cortical column (models/jansen_rit.py)
 *   - Welch power spectral density (spectrum/psd.py)
 *   - aperiodic background fit and alpha-peak detection (spectrum/peaks.py)
 *   - Hill occupancy and the gating-parameter mapping (pharmacology/)
 *
 * What does not run here: the conductance-based thalamic model. It is far too
 * slow for a slider, which is exactly why the lookup table exists.
 *
 * Every constant below is duplicated from the Python source rather than
 * imported, so the two can drift. `tests/test_web_parity.py` runs this file
 * under Node and checks the alpha peak it reports against Python's, which is
 * what keeps them honest.
 */

// ---------------------------------------------------------------------------
// Constants mirrored from Python
// ---------------------------------------------------------------------------

/** Gas constant, kcal/(mol K). */
export const R_KCAL = 1.987204258640832e-3;
/** Physiological temperature, K. */
export const T_PHYSIOLOGICAL = 310.15;
/** Drive standard deviation in the drug-free condition (jansen_rit.py). */
export const DRIVE_REFERENCE_STD = 0.117;

/** Jansen-Rit parameters (jansen_rit.py: JansenRitParams defaults). */
export const JR = {
  aAmp: 3.25, aRate: 100.0,
  bAmp: 22.0, bRate: 50.0,
  c: 135.0,
  e0: 2.5, v0: 6.0, r: 0.56,
  pMean: 120.0, pSigma: 30.0,
  thalamicGain: 160.0,
  sigmaReferenceDt: 1e-3,
};

/** HCN gating defaults for the thalamic current (channels/hcn.py). */
export const HCN = { vHalf: -75.0, slope: 5.5, eRev: -43.0, gMax: 0.02 };
/** Cav3.1 relay-cell gating defaults (channels/cav3.py, thalamic.py override). */
export const CAV3 = { vHalfM: -59.0, slopeM: -6.2, vHalfH: -83.0, slopeH: 4.0, gMax: 1.6 };

/** Feature order of the lookup table (models/lut.py: FEATURE_NAMES). */
export const FEATURE_NAMES = [
  "f0_hz", "amplitude", "mean", "h2", "h3", "phi2", "phi3", "osc_index",
];

// ---------------------------------------------------------------------------
// Deterministic random numbers
// ---------------------------------------------------------------------------

/**
 * A small seeded generator, so the page is reproducible and a given dose always
 * draws the same spectrum. mulberry32 plus Box-Muller.
 */
export function makeRng(seed) {
  let s = seed >>> 0;
  let spare = null;
  const uniform = () => {
    s |= 0; s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    uniform,
    normal() {
      if (spare !== null) { const v = spare; spare = null; return v; }
      let u = 0, v = 0, r = 0;
      do { u = 2 * uniform() - 1; v = 2 * uniform() - 1; r = u * u + v * v; }
      while (r === 0 || r >= 1);
      const f = Math.sqrt((-2 * Math.log(r)) / r);
      spare = v * f;
      return u * f;
    },
  };
}

// ---------------------------------------------------------------------------
// Pharmacology (pharmacology/binding.py, pharmacology/mapping.py)
// ---------------------------------------------------------------------------

/** Hill occupancy. `conc` and `kd` in molar. */
export function occupancy(conc, kd, hill = 1.0) {
  if (conc <= 0) return 0;
  return 1 / (1 + Math.exp(hill * (Math.log(kd) - Math.log(conc))));
}

/** Binding free energy (kcal/mol) from a dissociation constant (molar). */
export function kdToDg(kd, T = T_PHYSIOLOGICAL) {
  return R_KCAL * T * Math.log(kd);
}

/** Dissociation constant (molar) from a binding free energy (kcal/mol). */
export function dgToKd(dg, T = T_PHYSIOLOGICAL) {
  return Math.exp(dg / (R_KCAL * T));
}

/**
 * Compose a drug's effects at one concentration into the three gating handles.
 * Blocks multiply, shifts add -- the rules of pharmacology/mapping.py.
 *
 * @param {Array} effects entries with {action, potency_M, hill, e_max}
 * @param {number} concM free concentration, molar
 */
export function modulationFor(effects, concM) {
  const out = {
    gHScale: 1, hVHalfShift: 0, hTauScale: 1, gTScale: 1,
    occupancies: {},
  };
  for (const e of effects) {
    const theta = occupancy(concM, e.potency_M, e.hill ?? 1);
    out.occupancies[`${e.target}/${e.action}`] = theta;
    switch (e.action) {
      case "hcn_block":    out.gHScale *= 1 - theta * e.e_max; break;
      case "cav3_block":   out.gTScale *= 1 - theta * e.e_max; break;
      case "hcn_vhalf_shift": out.hVHalfShift += theta * e.e_max; break;
      case "hcn_tau_scale":   out.hTauScale *= 1 + theta * (e.e_max - 1); break;
      default: break;
    }
  }
  return out;
}

/** HCN steady-state activation, for the gating panel. */
export function hcnActivation(v, vHalfShift = 0) {
  return 1 / (1 + Math.exp((v - (HCN.vHalf + vHalfShift)) / HCN.slope));
}

/** Cav3 steady-state window availability m_inf^2 * h_inf, for the gating panel. */
export function cav3Window(v) {
  const m = 1 / (1 + Math.exp((v - CAV3.vHalfM) / CAV3.slopeM));
  const h = 1 / (1 + Math.exp((v - CAV3.vHalfH) / CAV3.slopeH));
  return m * m * h;
}

// ---------------------------------------------------------------------------
// Lookup table (models/lut.py)
// ---------------------------------------------------------------------------

/** Wrap a parsed LUT JSON document with an interpolator. */
export function makeLut(doc) {
  if (doc.format !== "mol2eeg-thalamic-lut/1") {
    throw new Error(`unsupported LUT format ${doc.format}`);
  }
  const gh = doc.axes.g_h_scale;
  const dv = doc.axes.h_v_half_shift;
  const gt = doc.axes.g_t_scale;
  const table = doc.table;

  const weights = (axis, value) => {
    if (value <= axis[0]) return [0, 0, 0];
    if (value >= axis[axis.length - 1]) {
      const last = axis.length - 1;
      return [last, last, 0];
    }
    let i1 = 0;
    while (i1 < axis.length && axis[i1] < value) i1 += 1;
    const i0 = Math.max(0, i1 - 1);
    const span = axis[i1] - axis[i0];
    return [i0, i1, span === 0 ? 0 : (value - axis[i0]) / span];
  };

  return {
    axes: { gh, dv, gt },
    metadata: doc.metadata || {},
    /** Trilinear interpolation, matching ThalamicLUT.interpolate. */
    interpolate(gHScale, hVHalfShift, gTScale) {
      const [ih0, ih1, wh] = weights(gh, gHScale);
      const [iv0, iv1, wv] = weights(dv, hVHalfShift);
      const [it0, it1, wt] = weights(gt, gTScale);

      const corners = [];
      for (const [i, wi] of [[ih0, 1 - wh], [ih1, wh]]) {
        if (wi === 0 && ih0 !== ih1) continue;
        for (const [j, wj] of [[iv0, 1 - wv], [iv1, wv]]) {
          if (wj === 0 && iv0 !== iv1) continue;
          for (const [k, wk] of [[it0, 1 - wt], [it1, wt]]) {
            if (wk === 0 && it0 !== it1) continue;
            corners.push([wi * wj * wk, table[i][j][k]]);
          }
        }
      }
      if (corners.length === 0) corners.push([1, table[ih0][iv0][it0]]);

      const total = corners.reduce((a, [w]) => a + w, 0) || 1;
      const acc = { amplitude: 0, mean: 0, h2: 0, h3: 0, osc_index: 0 };
      let v2re = 0, v2im = 0, v3re = 0, v3im = 0, fAcc = 0, fWeight = 0;
      for (let [w, vals] of corners) {
        w /= total;
        const rec = {};
        FEATURE_NAMES.forEach((name, idx) => { rec[name] = vals[idx]; });
        for (const key of ["amplitude", "mean", "h2", "h3", "osc_index"]) {
          acc[key] += w * (rec[key] ?? 0);
        }
        v2re += w * rec.h2 * Math.cos(rec.phi2); v2im += w * rec.h2 * Math.sin(rec.phi2);
        v3re += w * rec.h3 * Math.cos(rec.phi3); v3im += w * rec.h3 * Math.sin(rec.phi3);
        if (rec.f0_hz !== null && Number.isFinite(rec.f0_hz)) {
          fAcc += w * rec.f0_hz; fWeight += w;
        }
      }
      return {
        f0_hz: fWeight > 0 ? fAcc / fWeight : NaN,
        amplitude: acc.amplitude,
        mean: acc.mean,
        h2: acc.h2,
        h3: acc.h3,
        phi2: Math.hypot(v2re, v2im) > 1e-12 ? Math.atan2(v2im, v2re) : 0,
        phi3: Math.hypot(v3re, v3im) > 1e-12 ? Math.atan2(v3im, v3re) : 0,
        osc_index: acc.osc_index,
      };
    },
  };
}

/**
 * Resynthesise a drive trace from interpolated features.
 * Port of models/lut.py: synthesise_drive (noise left broadband rather than
 * FFT-filtered; the cortical filter removes the difference).
 */
export function synthesiseDrive(features, durationS, fsHz = 1000, seed = 1) {
  const n = Math.round(durationS * fsHz);
  const out = new Float64Array(n);
  if (!(features.amplitude > 0) || !Number.isFinite(features.f0_hz)) return out;

  const w = 2 * Math.PI * features.f0_hz;
  const periodic = new Float64Array(n);
  let mean = 0;
  for (let i = 0; i < n; i += 1) {
    const t = i / fsHz;
    periodic[i] = Math.cos(w * t)
      + features.h2 * Math.cos(2 * w * t + features.phi2)
      + features.h3 * Math.cos(3 * w * t + features.phi3);
    mean += periodic[i];
  }
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i += 1) variance += (periodic[i] - mean) ** 2;
  const sd = Math.sqrt(variance / n) || 1;

  const osc = Math.min(1, Math.max(0, features.osc_index));
  const rng = makeRng(seed);
  const noise = new Float64Array(n);
  // One-pole low pass at ~60 Hz, standing in for the FFT brick wall in Python.
  const alpha = Math.exp((-2 * Math.PI * 60) / fsHz);
  let state = 0, nMean = 0;
  for (let i = 0; i < n; i += 1) {
    state = alpha * state + (1 - alpha) * rng.normal();
    noise[i] = state; nMean += state;
  }
  nMean /= n;
  let nVar = 0;
  for (let i = 0; i < n; i += 1) nVar += (noise[i] - nMean) ** 2;
  const nSd = Math.sqrt(nVar / n) || 1;

  const kOsc = Math.sqrt(osc), kNoise = Math.sqrt(Math.max(0, 1 - osc));
  let outMean = 0;
  for (let i = 0; i < n; i += 1) {
    out[i] = kOsc * ((periodic[i] - mean) / sd) + kNoise * ((noise[i] - nMean) / nSd);
    outMean += out[i];
  }
  outMean /= n;
  let oVar = 0;
  for (let i = 0; i < n; i += 1) oVar += (out[i] - outMean) ** 2;
  const oSd = Math.sqrt(oVar / n) || 1;
  for (let i = 0; i < n; i += 1) out[i] = (features.amplitude * (out[i] - outMean)) / oSd;
  return out;
}

// ---------------------------------------------------------------------------
// Cortical column (models/jansen_rit.py)
// ---------------------------------------------------------------------------

const sigmoidRate = (v) => (2 * JR.e0) / (1 + Math.exp(JR.r * (JR.v0 - v)));

/**
 * Integrate the Jansen-Rit column driven by `drive`.
 *
 * @param {Float64Array} drive thalamic drive in natural units
 * @param {object} opts {dtS, discardS, seed, params}
 * @returns {Float64Array} the EEG trace (y1 - y2), mV
 */
export function simulateCortex(drive, opts = {}) {
  const dt = opts.dtS ?? 1e-3;
  const discard = Math.round((opts.discardS ?? 2.0) / dt);
  const p = { ...JR, ...(opts.params || {}) };
  const rng = makeRng(opts.seed ?? 2);

  const nTotal = drive.length;
  const nKeep = Math.max(0, nTotal - discard);
  const eeg = new Float64Array(nKeep);

  const a = p.aRate, b = p.bRate;
  const aa = p.aAmp * a, bb = p.bAmp * b;
  const a2 = a * a, b2 = b * b;
  const c1 = p.c, c2 = 0.8 * p.c, c3 = 0.25 * p.c, c4 = 0.25 * p.c;
  const noiseScale = p.pSigma * Math.sqrt(p.sigmaReferenceDt / dt);

  let y0 = 0, y1 = 0, y2 = 0, y3 = 0, y4 = 0, y5 = 0;
  for (let i = 0; i < nTotal; i += 1) {
    const d = drive[i] / DRIVE_REFERENCE_STD;
    const pt = p.pMean + noiseScale * rng.normal() + p.thalamicGain * d;

    const sPyr = sigmoidRate(y1 - y2);
    const sExc = sigmoidRate(c1 * y0);
    const sInh = sigmoidRate(c3 * y0);

    const dy3 = aa * sPyr - 2 * a * y3 - a2 * y0;
    const dy4 = aa * (pt + c2 * sExc) - 2 * a * y4 - a2 * y1;
    const dy5 = bb * c4 * sInh - 2 * b * y5 - b2 * y2;

    y0 += dt * y3; y1 += dt * y4; y2 += dt * y5;
    y3 += dt * dy3; y4 += dt * dy4; y5 += dt * dy5;

    if (i >= discard) eeg[i - discard] = y1 - y2;
  }
  return eeg;
}

/** Mean-centre the drive the way simulateCortex consumes it (for display). */
export function centreDrive(drive) {
  let mean = 0;
  for (let i = 0; i < drive.length; i += 1) mean += drive[i];
  mean /= drive.length || 1;
  const out = new Float64Array(drive.length);
  for (let i = 0; i < drive.length; i += 1) out[i] = drive[i] - mean;
  return out;
}

// ---------------------------------------------------------------------------
// Spectrum (spectrum/psd.py, spectrum/peaks.py)
// ---------------------------------------------------------------------------

/** In-place iterative radix-2 complex FFT. `re`/`im` must have power-of-two length. */
export function fft(re, im) {
  const n = re.length;
  if ((n & (n - 1)) !== 0) throw new Error(`FFT length ${n} is not a power of two`);
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang), wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1, curIm = 0;
      for (let k = 0; k < len / 2; k += 1) {
        const uRe = re[i + k], uIm = im[i + k];
        const vRe = re[i + k + len / 2] * curRe - im[i + k + len / 2] * curIm;
        const vIm = re[i + k + len / 2] * curIm + im[i + k + len / 2] * curRe;
        re[i + k] = uRe + vRe; im[i + k] = uIm + vIm;
        re[i + k + len / 2] = uRe - vRe; im[i + k + len / 2] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
}

/**
 * Welch power spectral density: Hann window, 50 % overlap, constant detrend,
 * density scaling, one-sided. Matches spectrum/psd.py.
 *
 * @returns {{freqs: Float64Array, psd: Float64Array, nperseg: number}}
 */
export function welchPsd(signal, fs, nperseg = 4096) {
  const n = Math.min(nperseg, signal.length);
  const seg = 2 ** Math.floor(Math.log2(n));
  const noverlap = seg >> 1;
  const step = seg - noverlap;
  const nSeg = 1 + Math.floor((signal.length - seg) / step);
  if (nSeg < 1) throw new Error("signal shorter than one Welch segment");

  const window = new Float64Array(seg);
  let winSq = 0;
  for (let i = 0; i < seg; i += 1) {
    window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / seg); // periodic Hann
    winSq += window[i] * window[i];
  }
  const scale = 1 / (fs * winSq);

  const nFreq = seg / 2 + 1;
  const psd = new Float64Array(nFreq);
  const re = new Float64Array(seg);
  const im = new Float64Array(seg);

  for (let s = 0; s < nSeg; s += 1) {
    const off = s * step;
    let mean = 0;
    for (let i = 0; i < seg; i += 1) mean += signal[off + i];
    mean /= seg;
    for (let i = 0; i < seg; i += 1) { re[i] = (signal[off + i] - mean) * window[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k < nFreq; k += 1) psd[k] += (re[k] * re[k] + im[k] * im[k]) * scale;
  }
  for (let k = 0; k < nFreq; k += 1) {
    psd[k] /= nSeg;
    if (k > 0 && k < nFreq - 1) psd[k] *= 2;
  }
  const freqs = new Float64Array(nFreq);
  for (let k = 0; k < nFreq; k += 1) freqs[k] = (k * fs) / seg;
  return { freqs, psd, nperseg: seg };
}

/**
 * Robust log-log fit of the aperiodic background.
 * Port of spectrum/peaks.py: fit_aperiodic.
 */
export function fitAperiodic(freqs, psd, fitRange = [2, 45], iterations = 3) {
  const lf = [], lp = [];
  for (let i = 0; i < freqs.length; i += 1) {
    if (freqs[i] >= fitRange[0] && freqs[i] <= fitRange[1] && freqs[i] > 0 && psd[i] > 0) {
      lf.push(Math.log10(freqs[i])); lp.push(Math.log10(psd[i]));
    }
  }
  if (lf.length < 4) return null;
  let keep = lf.map(() => true);
  let offset = 0, slope = 0;
  for (let it = 0; it < iterations; it += 1) {
    let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
    for (let i = 0; i < lf.length; i += 1) {
      if (!keep[i]) continue;
      sx += lf[i]; sy += lp[i]; sxx += lf[i] * lf[i]; sxy += lf[i] * lp[i]; m += 1;
    }
    const denom = m * sxx - sx * sx;
    if (m < 4 || denom === 0) break;
    slope = (m * sxy - sx * sy) / denom;
    offset = (sy - slope * sx) / m;

    const resid = lf.map((x, i) => lp[i] - (offset + slope * x));
    const below = resid.filter((r) => r <= 0);
    if (below.length === 0) break;
    const mu = below.reduce((a, r) => a + r, 0) / below.length;
    const sd = Math.sqrt(below.reduce((a, r) => a + (r - mu) ** 2, 0) / below.length);
    if (!(sd > 0)) break;
    const next = resid.map((r) => r <= sd);
    if (next.filter(Boolean).length < 4) break;
    keep = next;
  }
  return { offset, exponent: -slope, evaluate: (f) => 10 ** (offset + slope * Math.log10(f)) };
}

/**
 * Find the alpha peak above the aperiodic background.
 * Port of spectrum/peaks.py: find_alpha_peak.
 */
export function findAlphaPeak(freqs, psd, opts = {}) {
  const band = opts.searchBand ?? [6, 14];
  const minProm = opts.minProminenceDb ?? 1.0;
  const maxBw = opts.maxBandwidthHz ?? 5.0;

  // Trapezoidal integration over the in-band bins only. Both endpoints of a
  // segment must be inside the band: including the segment that enters it
  // would silently add a sliver of out-of-band power and put this out of step
  // with numpy.trapezoid over the masked array in spectrum/psd.py.
  let bandPower = 0;
  for (let i = 1; i < freqs.length; i += 1) {
    if (freqs[i] < band[0] || freqs[i] > band[1]) continue;
    if (freqs[i - 1] < band[0]) continue;
    bandPower += 0.5 * (psd[i] + psd[i - 1]) * (freqs[i] - freqs[i - 1]);
  }

  const aper = fitAperiodic(freqs, psd, opts.fitRange ?? [2, 45]);
  if (!aper) return { found: false, bandPower, aperiodic: null };

  const flat = new Float64Array(freqs.length);
  for (let i = 0; i < freqs.length; i += 1) {
    const bg = freqs[i] > 0 ? aper.evaluate(freqs[i]) : NaN;
    flat[i] = psd[i] > 0 && bg > 0 ? 10 * Math.log10(psd[i] / bg) : -Infinity;
  }

  let best = -1, bestVal = -Infinity;
  for (let i = 0; i < freqs.length; i += 1) {
    if (freqs[i] < band[0] || freqs[i] > band[1]) continue;
    if (flat[i] > bestVal) { bestVal = flat[i]; best = i; }
  }
  if (best < 0 || !Number.isFinite(bestVal) || bestVal < minProm) {
    return { found: false, bandPower, aperiodic: aper, flat };
  }

  let fPeak = freqs[best], height = bestVal;
  if (best > 0 && best < freqs.length - 1) {
    const y0 = flat[best - 1], y1 = flat[best], y2 = flat[best + 1];
    const den = y0 - 2 * y1 + y2;
    if (den !== 0) {
      const delta = Math.max(-1, Math.min(1, 0.5 * (y0 - y2) / den));
      fPeak = freqs[best] + delta * (freqs[best + 1] - freqs[best]);
      height = y1 - 0.25 * (y0 - y2) * delta;
    }
  }

  const half = height / 2;
  let lo = best, hi = best;
  while (lo > 0 && flat[lo] > half) lo -= 1;
  while (hi < freqs.length - 1 && flat[hi] > half) hi += 1;
  const bandwidth = freqs[hi] - freqs[lo];
  if (bandwidth > maxBw) return { found: false, bandPower, aperiodic: aper, flat, bandwidth };

  return {
    found: true,
    frequencyHz: fPeak,
    power: psd[best],
    prominenceDb: height,
    bandwidthHz: bandwidth,
    bandPower,
    aperiodic: aper,
    flat,
  };
}

// ---------------------------------------------------------------------------
// One-call pipeline
// ---------------------------------------------------------------------------

/**
 * Interpolate, resynthesise, integrate cortex, and measure the alpha peak.
 *
 * @param {object} lut from makeLut
 * @param {object} modulation {gHScale, hVHalfShift, gTScale}
 * @param {object} opts {durationS, discardS, seed, nperseg}
 */
export function runPipeline(lut, modulation, opts = {}) {
  const durationS = opts.durationS ?? 16;
  const discardS = opts.discardS ?? 2;
  const fs = 1000;
  const features = lut.interpolate(
    modulation.gHScale, modulation.hVHalfShift, modulation.gTScale,
  );
  const drive = synthesiseDrive(
    features, durationS + discardS, fs, (opts.seed ?? 0) + 1,
  );
  const eeg = simulateCortex(drive, { dtS: 1 / fs, discardS, seed: (opts.seed ?? 0) + 2 });
  const { freqs, psd } = welchPsd(eeg, fs, opts.nperseg ?? 4096);
  const peak = findAlphaPeak(freqs, psd, opts);
  return { features, drive, eeg, freqs, psd, peak };
}
