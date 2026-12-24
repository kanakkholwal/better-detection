/** Python's f"{x:.{digits}f}": round half to even on the exact binary value. */
export function pyFixed(x: number, digits: number): string {
  if (!Number.isFinite(x)) return Number.isNaN(x) ? "nan" : x > 0 ? "inf" : "-inf";
  const s = x.toFixed(digits);
  // toFixed breaks exact ties away from zero; Python picks the even neighbour.
  const longer = Math.abs(x).toFixed(digits + 30);
  const tail = longer.slice(longer.length - 30);
  if (tail !== `5${"0".repeat(29)}`) return s;
  const negative = s.startsWith("-");
  const body = negative ? s.slice(1) : s;
  let n = BigInt(body.replace(".", ""));
  if (n % 2n === 0n) return s;
  n -= 1n;
  let out = n.toString().padStart(digits + 1, "0");
  if (digits > 0) out = `${out.slice(0, -digits)}.${out.slice(-digits)}`;
  return negative ? `-${out}` : out;
}

/** Python's round(x, digits) for floats. */
export function pyRound(x: number, digits: number): number {
  return Number(pyFixed(x, digits));
}

/** Python's np.round(x) / round(x): nearest integer, ties to even. */
export function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** Python's repr() of a float: always shows a decimal point for whole numbers. */
export function pyFloat(x: number): string {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  const s = String(x);
  return /[.e]/.test(s) ? s : `${s}.0`;
}
