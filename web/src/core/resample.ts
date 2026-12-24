export function gcd(a: number, b: number): number {
  while (b) [a, b] = [b, a % b];
  return Math.abs(a);
}

const mod = (a: number, n: number) => ((a % n) + n) % n;

/** Modified Bessel function of the first kind, order 0 (power series; |x| here is at most 5). */
function besselI0(x: number): number {
  const q = (x * x) / 4;
  let term = 1;
  let sum = 1;
  for (let k = 1; k < 500; k++) {
    term *= q / (k * k);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

function sinc(x: number): number {
  const y = Math.PI * (x === 0 ? 1e-20 : x);
  return Math.sin(y) / y;
}

/** scipy.signal.firwin(numtaps, cutoff, window=("kaiser", beta)): low-pass, scaled to unit DC gain. */
export function firwinKaiser(numtaps: number, cutoff: number, beta: number): Float64Array {
  const alpha = 0.5 * (numtaps - 1);
  const i0beta = besselI0(beta);
  const h = new Float64Array(numtaps);
  let sum = 0;
  for (let n = 0; n < numtaps; n++) {
    const m = n - alpha;
    const r = (n - alpha) / alpha;
    const win = besselI0(beta * Math.sqrt(1 - r * r)) / i0beta;
    h[n] = cutoff * sinc(cutoff * m) * win;
    sum += h[n];
  }
  for (let n = 0; n < numtaps; n++) h[n] /= sum;
  return h;
}

function outputLen(lenH: number, inLen: number, up: number, down: number): number {
  const inLenCopy = inLen + Math.floor((lenH + mod(-lenH, up)) / up) - 1;
  const nt = inLenCopy * up;
  return Math.floor(nt / down) + (nt % down > 0 ? 1 : 0);
}

/** scipy.signal.upfirdn(h, x, up, down, mode="line") for 1-D x. */
export function upfirdnLine(h: Float64Array, x: Float64Array, up: number, down: number): Float64Array {
  const lenX = x.length;
  const lenOut = outputLen(h.length, lenX, up, down);
  const padLen = h.length + mod(-h.length, up);
  const perPhase = padLen / up;
  // _pad_h: reshape(-1, up).T[:, ::-1].ravel()
  const hf = new Float64Array(padLen);
  for (let c = 0; c < up; c++) {
    for (let r = 0; r < perPhase; r++) {
      const src = (perPhase - 1 - r) * up + c;
      hf[c * perPhase + r] = src < h.length ? h[src] : 0;
    }
  }
  const slope = (x[lenX - 1] - x[0]) / (lenX - 1);
  const at = (i: number) => (i < 0 ? x[0] + i * slope : i >= lenX ? x[lenX - 1] + (i - lenX + 1) * slope : x[i]);
  const out = new Float64Array(lenOut);
  if (lenOut === 0) return out;
  const paddedLen = lenX + perPhase - 1;
  let xIdx = 0;
  let yIdx = 0;
  let t = 0;
  while (xIdx < paddedLen) {
    let hIdx = t * perPhase;
    let acc = 0;
    for (let i = xIdx - perPhase + 1; i <= xIdx; i++) acc += at(i) * hf[hIdx++];
    out[yIdx++] = acc;
    if (yIdx >= lenOut) break;
    t += down;
    xIdx += Math.floor(t / up);
    t %= up;
  }
  return out;
}

/** scipy.signal.resample_poly(x, up, down, padtype="line") for 1-D x, default Kaiser (beta 5) filter. */
export function resamplePoly(x: Float64Array, up: number, down: number): Float64Array {
  const g = gcd(up, down);
  up /= g;
  down /= g;
  if (up === 1 && down === 1) return Float64Array.from(x);
  const nIn = x.length;
  const nOut = Math.floor((nIn * up) / down) + ((nIn * up) % down ? 1 : 0);
  const maxRate = Math.max(up, down);
  const halfLen = 10 * maxRate;
  const taps = firwinKaiser(2 * halfLen + 1, 1 / maxRate, 5.0);
  const nPrePad = down - (halfLen % down);
  const nPreRemove = Math.floor((halfLen + nPrePad) / down);
  let nPostPad = 0;
  while (outputLen(taps.length + nPrePad + nPostPad, nIn, up, down) < nOut + nPreRemove) nPostPad++;
  const h = new Float64Array(nPrePad + taps.length + nPostPad);
  for (let i = 0; i < taps.length; i++) h[nPrePad + i] = taps[i] * up;
  return upfirdnLine(h, x, up, down).slice(nPreRemove, nPreRemove + nOut);
}
