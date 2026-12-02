// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Method: every row and column is solved exactly with a small automaton DP
// (states = "block j, t of its cells placed"), stepped cell by cell with
// bitset transitions, forward and backward, so a cell is forced exactly when
// only one of its values survives in some placement of its line. Propagation
// iterates those deductions to a fixpoint; line results are cached per line.
//
// These puzzles are planted at random, so most lines start with far more
// slack than block length and line solving alone forces almost nothing: the
// search has to bootstrap from global evidence. It does so with belief
// propagation over the same automaton: each line repeatedly computes its
// cells' fill probabilities under placement distributions weighted by the
// perpendicular lines' current messages, messages are damped and iterated,
// and the combined beliefs sharpen toward the planted grid, which is the
// consensus of the row and column evidence. The search then branches on
// whole placements of the most constrained line, most likely first under
// the beliefs, so the consensus is tested line by line under exact
// propagation. Before branching, placement probing eliminates the
// placements that already contradict under full propagation, which turns
// most backtracking into upfront elimination; a line with one surviving
// placement is forced. Dives are capped by node count and restarted
// with a fresh
// deterministic seed (small jitter in placement order, growing caps),
// which escapes subtrees where early guesses misled. All
// effort is budgeted in counted work units, never by the clock, and every
// random choice comes from a seeded PRNG, so two runs produce identical
// output: easy puzzles are banked first, then leftover budget is poured
// into the unsolved ones in growing slices. A puzzle that stays unsolved
// still gets a well-formed grid (its most-propagated state), so every
// instance is answered in the stated format.

import { mkdirSync, readdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- work budget
// Work is counted in abstract units (about one 32-bit word operation in the
// line DP). The run stops searching when the budget is spent, so runtime is
// bounded by counted work, never by the clock, and two runs agree byte for
// byte. TOTAL_WORK is calibrated so the whole set finishes in roughly a
// fifth of the 60 s wall on the build machine, leaving room for a slower
// grader and a harder drawn set.
const TOTAL_WORK = 700_000_000;
const RESERVE = 1_000_000;
let workLeft = TOTAL_WORK;
let workFloor = RESERVE;

// ---------------------------------------------------------------- line solver
// Cell states: 0 unknown, 1 filled, 2 empty.

interface LineSpec {
  n: number;
  w: number; // 32-bit words in a state bitset
  k: number;
  blocks: number[];
  offset: number[]; // offset[j] = state id of (j,0); length k+1
  states: number;
  zeroSelf: Uint32Array; // states (j,0)
  blockEnd: Uint32Array; // states (j, blocks[j])
  t1Src: Uint32Array; // states (j,t) with t < blocks[j]
  accept: Uint32Array; // (k,0) and (k-1, blocks[k-1])
  transE: Int32Array; // per state: successor on an empty cell, -1 none
  transF: Int32Array; // per state: successor on a filled cell, -1 none
}

function makeLineSpec(n: number, blocks: number[]): LineSpec {
  const k = blocks.length;
  const offset: number[] = [0];
  for (let j = 0; j < k; j++) offset.push(offset[j] + blocks[j] + 1);
  const states = offset[k] + 1;
  const w = Math.max(1, Math.ceil(states / 32));
  const zeroSelf = new Uint32Array(w);
  const blockEnd = new Uint32Array(w);
  const t1Src = new Uint32Array(w);
  const accept = new Uint32Array(w);
  const transE = new Int32Array(states).fill(-1);
  const transF = new Int32Array(states).fill(-1);
  const setBit = (a: Uint32Array, i: number) => { a[i >> 5] |= 1 << (i & 31); };
  for (let j = 0; j <= k; j++) {
    setBit(zeroSelf, offset[j]);
    transE[offset[j]] = offset[j]; // (j,0) on empty stays
  }
  for (let j = 0; j < k; j++) {
    setBit(blockEnd, offset[j] + blocks[j]);
    transE[offset[j] + blocks[j]] = offset[j + 1]; // (j,b) on empty -> (j+1,0)
    for (let t = 0; t < blocks[j]; t++) {
      setBit(t1Src, offset[j] + t);
      transF[offset[j] + t] = offset[j] + t + 1;
    }
  }
  setBit(accept, offset[k]);
  if (k > 0) setBit(accept, offset[k - 1] + blocks[k - 1]);
  return { n, w, k, blocks, offset, states, zeroSelf, blockEnd, t1Src, accept, transE, transF };
}

// Scratch for the bitset DP: forward/backward state sets, (maxN+1) x maxW.
const MAXN = 70;
const MAXW = 3;
const dpF = new Uint32Array((MAXN + 1) * MAXW);
const dpB = new Uint32Array((MAXN + 1) * MAXW);

// Exact line solve. Writes mustFill/mustEmpty (cell bitsets, 3 words) for
// unknown cells; returns false on contradiction.
function solveLineBits(
  spec: LineSpec,
  cells: Int8Array,
  mustFill: Uint32Array,
  mustEmpty: Uint32Array,
): boolean {
  const { n, w, zeroSelf, blockEnd, t1Src, accept } = spec;
  workLeft -= n * w * 6 + 24;
  const F = dpF;
  const B = dpB;
  for (let q = 0; q < w; q++) F[q] = 0;
  F[0] = 1; // state (0,0)
  for (let i = 0; i < n; i++) {
    const fo = i * w;
    const no = (i + 1) * w;
    const c = cells[i];
    for (let q = 0; q < w; q++) F[no + q] = 0;
    if (c !== 1) {
      // empty: (cur & zeroSelf) | ((cur & blockEnd) << 1)
      let carry = 0;
      for (let q = 0; q < w; q++) {
        const v = F[fo + q] & blockEnd[q];
        F[no + q] = ((v << 1) | carry) | (F[fo + q] & zeroSelf[q]);
        carry = v >>> 31;
      }
    }
    if (c !== 2) {
      // filled: (cur & t1Src) << 1
      let carry = 0;
      for (let q = 0; q < w; q++) {
        const v = F[fo + q] & t1Src[q];
        F[no + q] |= (v << 1) | carry;
        carry = v >>> 31;
      }
    }
    let any = 0;
    for (let q = 0; q < w; q++) any |= F[no + q];
    if (any === 0) return false;
  }
  let acc = 0;
  for (let q = 0; q < w; q++) acc |= F[n * w + q] & accept[q];
  if (acc === 0) return false;
  for (let q = 0; q < w; q++) B[n * w + q] = accept[q];
  for (let i = n - 1; i >= 0; i--) {
    const bo = i * w;
    const no = (i + 1) * w;
    const c = cells[i];
    for (let q = 0; q < w; q++) B[bo + q] = 0;
    if (c !== 1) {
      // predecessors via empty: (set & zeroSelf) | ((set & zeroSelf) >> 1)
      let carry = 0;
      for (let q = w - 1; q >= 0; q--) {
        const v = B[no + q] & zeroSelf[q];
        B[bo + q] = v | ((v >>> 1) | (carry << 31));
        carry = v & 1;
      }
    }
    if (c !== 2) {
      // predecessors via filled: (set >> 1) & t1Src
      let carry = 0;
      for (let q = w - 1; q >= 0; q--) {
        const v = B[no + q];
        B[bo + q] |= ((v >>> 1) | (carry << 31)) & t1Src[q];
        carry = v & 1;
      }
    }
  }
  mustFill.fill(0);
  mustEmpty.fill(0);
  for (let i = 0; i < n; i++) {
    if (cells[i] !== 0) continue;
    const fo = i * w;
    const no = (i + 1) * w;
    // canFill: T1(F[i]) meets B[i+1]; canEmpty: T0(F[i]) meets B[i+1]
    let canF = 0;
    let canE = 0;
    {
      let carry = 0;
      for (let q = 0; q < w; q++) {
        const v = F[fo + q] & t1Src[q];
        canF |= (((v << 1) | carry) & B[no + q]);
        carry = v >>> 31;
      }
    }
    {
      let carry = 0;
      for (let q = 0; q < w; q++) {
        const v = F[fo + q] & blockEnd[q];
        canE |= ((((v << 1) | carry) | (F[fo + q] & zeroSelf[q])) & B[no + q]);
        carry = v >>> 31;
      }
    }
    if (canF === 0 && canE === 0) return false;
    if (canF === 0) mustEmpty[i >> 5] |= 1 << (i & 31);
    else if (canE === 0) mustFill[i >> 5] |= 1 << (i & 31);
  }
  return true;
}

// Weighted placement probabilities: placements are weighted by the product
// of per-cell incoming beliefs (w_i for filled, 1-w_i for empty); out[i] is
// cell i's fill probability under that distribution. Rows of the forward
// and backward counts are normalised as they go; the scaling cancels in
// each cell's filled/(filled+empty) ratio. Returns false when the line has
// no placement at all.
const wF = new Float64Array((MAXN + 1) * 80);
const wB = new Float64Array((MAXN + 1) * 80);

function weightedLineProbs(
  spec: LineSpec,
  cells: Int8Array,
  weights: Float64Array,
  out: Float64Array,
): boolean {
  const { n, states: S, transE, transF, offset, k, blocks } = spec;
  workLeft -= n * S * 3 + 24;
  wF.fill(0, 0, (n + 1) * S);
  wF[0] = 1;
  for (let i = 0; i < n; i++) {
    const fo = i * S;
    const no = (i + 1) * S;
    const c = cells[i];
    const wi = weights[i];
    const wE = c === 2 ? 1 : 1 - wi;
    const wFl = c === 1 ? 1 : wi;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const v = wF[fo + s];
      if (v === 0) continue;
      if (c !== 1 && transE[s] >= 0) wF[no + transE[s]] += v * wE;
      if (c !== 2 && transF[s] >= 0) wF[no + transF[s]] += v * wFl;
    }
    for (let s = 0; s < S; s++) sum += wF[no + s];
    if (sum <= 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) wF[no + s] *= inv;
  }
  let acc = wF[n * S + offset[k]];
  if (k > 0) acc += wF[n * S + offset[k - 1] + blocks[k - 1]];
  if (acc <= 0) return false;
  wB.fill(0, 0, (n + 1) * S);
  wB[n * S + offset[k]] = 1;
  if (k > 0) wB[n * S + offset[k - 1] + blocks[k - 1]] = 1;
  {
    let sum = 0;
    for (let s = 0; s < S; s++) sum += wB[n * S + s];
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) wB[n * S + s] *= inv;
  }
  for (let i = n - 1; i >= 0; i--) {
    const bo = i * S;
    const no = (i + 1) * S;
    const c = cells[i];
    const wi = weights[i];
    const wE = c === 2 ? 1 : 1 - wi;
    const wFl = c === 1 ? 1 : wi;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (c !== 1 && transE[s] >= 0) v += wB[no + transE[s]] * wE;
      if (c !== 2 && transF[s] >= 0) v += wB[no + transF[s]] * wFl;
      wB[bo + s] = v;
      sum += v;
    }
    if (sum > 0) {
      const inv = 1 / sum;
      for (let s = 0; s < S; s++) wB[bo + s] *= inv;
    }
  }
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    if (c === 1) { out[i] = 1; continue; }
    if (c === 2) { out[i] = 0; continue; }
    const fo = i * S;
    const no = (i + 1) * S;
    const wi = weights[i];
    let fill = 0;
    let empty = 0;
    for (let s = 0; s < S; s++) {
      const fv = wF[fo + s];
      if (fv === 0) continue;
      if (transF[s] >= 0) fill += fv * wB[no + transF[s]];
      if (transE[s] >= 0) empty += fv * wB[no + transE[s]];
    }
    const pf = wi * fill;
    const pe = (1 - wi) * empty;
    out[i] = pf + pe > 0 ? pf / (pf + pe) : wi;
  }
  return true;
}

// ---------------------------------------------------------------- line cache

interface LineEntry {
  f0: number; f1: number; f2: number;
  e0: number; e1: number; e2: number;
  ok: boolean;
  mustFill: Uint32Array;
  mustEmpty: Uint32Array;
}

type LineCache = Map<number, LineEntry[]>;

function getEntry(cache: LineCache, spec: LineSpec, cells: Int8Array): LineEntry {
  const n = spec.n;
  let f0 = 0, f1 = 0, f2 = 0, e0 = 0, e1 = 0, e2 = 0;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    if (c === 0) continue;
    const bit = 1 << (i & 31);
    if (c === 1) { if (i < 32) f0 |= bit; else if (i < 64) f1 |= bit; else f2 |= bit; }
    else { if (i < 32) e0 |= bit; else if (i < 64) e1 |= bit; else e2 |= bit; }
  }
  const hash = (
    Math.imul(f0, 0x9e3779b1) ^ Math.imul(f1, 0x85ebca6b) ^ Math.imul(f2, 0xc2b2ae35) ^
    Math.imul(e0, 0x27d4eb2f) ^ Math.imul(e1, 0x165667b1) ^ Math.imul(e2, 0x9fb21c65)
  ) >>> 0;
  let bucket = cache.get(hash);
  if (bucket) {
    for (const en of bucket) {
      if (en.f0 === f0 && en.f1 === f1 && en.f2 === f2 && en.e0 === e0 && en.e1 === e1 && en.e2 === e2) {
        workLeft -= 6 + (n >> 3);
        return en;
      }
    }
  } else {
    bucket = [];
    cache.set(hash, bucket);
  }
  const mustFill = new Uint32Array(3);
  const mustEmpty = new Uint32Array(3);
  const ok = solveLineBits(spec, cells, mustFill, mustEmpty);
  const entry: LineEntry = { f0, f1, f2, e0, e1, e2, ok, mustFill, mustEmpty };
  if (cache.size > 100_000) cache.clear();
  bucket.push(entry);
  return entry;
}

// ---------------------------------------------------------------- puzzle

interface Puzzle {
  id: string;
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  rowSpecs: LineSpec[];
  colSpecs: LineSpec[];
  rowCache: LineCache[];
  colCache: LineCache[];
  prior: number; // overall filled fraction from the clues
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split(/\r?\n/);
  const head = (lines[0] ?? '').trim().split(/\s+/).map(Number);
  const W = head[0] | 0;
  const H = head[1] | 0;
  const clue = (raw: string | undefined): number[] => {
    const t = (raw ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number).filter((v) => v > 0);
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let y = 0; y < H; y++) rowClues.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) colClues.push(clue(lines[1 + H + x]));
  let filled = 0;
  for (const c of rowClues) for (const b of c) filled += b;
  return {
    id, W, H, rowClues, colClues,
    rowSpecs: rowClues.map((c) => makeLineSpec(W, c)),
    colSpecs: colClues.map((c) => makeLineSpec(H, c)),
    rowCache: rowClues.map(() => new Map()),
    colCache: colClues.map(() => new Map()),
    prior: W * H > 0 ? filled / (W * H) : 0.5,
  };
}

interface State {
  grid: Int8Array;
  unknowns: number;
}

// Reused propagation buffers (propagation is never reentrant).
const propCells = new Int8Array(MAXN);
const propQueue: number[] = [];
const propInq = new Uint8Array(160);

function extractLine(pz: Puzzle, grid: Int8Array, isRow: boolean, idx: number, out: Int8Array): number {
  const n = isRow ? pz.W : pz.H;
  if (isRow) {
    const base = idx * pz.W;
    for (let i = 0; i < n; i++) out[i] = grid[base + i];
  } else {
    for (let i = 0; i < n; i++) out[i] = grid[i * pz.W + idx];
  }
  return n;
}

// Propagate line deductions to a fixpoint. Seeds are encoded lines
// (row y -> y, column x -> H + x). Returns 0 contradiction, 1 fixpoint,
// 2 work exhausted (grid left sound but not fully propagated).
function propagate(pz: Puzzle, st: State, seeds: number[], changedOut?: number[]): number {
  const { W, H } = pz;
  propInq.fill(0, 0, H + W);
  propQueue.length = 0;
  for (const s of seeds) if (!propInq[s]) { propInq[s] = 1; propQueue.push(s); }
  let head = 0;
  while (head < propQueue.length) {
    if (workLeft <= workFloor) return 2;
    const line = propQueue[head++];
    propInq[line] = 0;
    const isRow = line < H;
    const idx = isRow ? line : line - H;
    const n = extractLine(pz, st.grid, isRow, idx, propCells);
    const entry = getEntry(
      isRow ? pz.rowCache[idx] : pz.colCache[idx],
      isRow ? pz.rowSpecs[idx] : pz.colSpecs[idx],
      propCells,
    );
    if (!entry.ok) return 0;
    for (let i = 0; i < n; i++) {
      const cellIdx = isRow ? idx * W + i : i * W + idx;
      if (st.grid[cellIdx] !== 0) continue;
      const bit = 1 << (i & 31);
      const word = i >> 5;
      let v = 0;
      if (entry.mustFill[word] & bit) v = 1;
      else if (entry.mustEmpty[word] & bit) v = 2;
      if (v !== 0) {
        st.grid[cellIdx] = v;
        st.unknowns--;
        if (changedOut) changedOut.push(cellIdx);
        const perp = isRow ? H + i : i;
        if (!propInq[perp]) { propInq[perp] = 1; propQueue.push(perp); }
      }
    }
  }
  return 1;
}

function allLines(pz: Puzzle): number[] {
  const out: number[] = [];
  for (let i = 0; i < pz.H + pz.W; i++) out.push(i);
  return out;
}
function linesOfCell(pz: Puzzle, cellIdx: number): number[] {
  const y = Math.floor(cellIdx / pz.W);
  const x = cellIdx - y * pz.W;
  return [y, pz.H + x];
}

// ---------------------------------------------------------------- belief propagation

interface BPState {
  rowMsg: Float32Array[]; // rowMsg[y][x]
  colMsg: Float32Array[]; // colMsg[x][y]
  dirtyRow: Uint8Array;
  dirtyCol: Uint8Array;
}

function initBP(pz: Puzzle): BPState {
  return {
    rowMsg: Array.from({ length: pz.H }, () => new Float32Array(pz.W).fill(pz.prior)),
    colMsg: Array.from({ length: pz.W }, () => new Float32Array(pz.H).fill(pz.prior)),
    dirtyRow: new Uint8Array(pz.H).fill(1),
    dirtyCol: new Uint8Array(pz.W).fill(1),
  };
}
function cloneBP(bp: BPState): BPState {
  return {
    rowMsg: bp.rowMsg.map((a) => Float32Array.from(a)),
    colMsg: bp.colMsg.map((a) => Float32Array.from(a)),
    dirtyRow: Uint8Array.from(bp.dirtyRow),
    dirtyCol: Uint8Array.from(bp.dirtyCol),
  };
}
function markDirty(pz: Puzzle, bp: BPState, changed: number[]): void {
  for (const idx of changed) {
    const y = Math.floor(idx / pz.W);
    bp.dirtyRow[y] = 1;
    bp.dirtyCol[idx - y * pz.W] = 1;
  }
}

// Asynchronous BP: recompute messages only for dirty lines, marking a
// perpendicular line dirty when a message it reads moves. Each line
// recomputes its cells' fill probabilities weighted by the perpendicular
// messages, damped halfway; known cells' messages are pinned. Stops when
// nothing is dirty or the line-update cap is spent.
function bpUpdate(pz: Puzzle, grid: Int8Array, bp: BPState, maxUpdates: number): void {
  const cells = new Int8Array(MAXN);
  const weights = new Float64Array(MAXN);
  const out = new Float64Array(MAXN);
  let updates = 0;
  for (let round = 0; round < 80; round++) {
    if (workLeft <= workFloor) return;
    let anyDirty = false;
    for (let y = 0; y < pz.H; y++) {
      if (!bp.dirtyRow[y]) continue;
      anyDirty = true;
      bp.dirtyRow[y] = 0;
      extractLine(pz, grid, true, y, cells);
      for (let x = 0; x < pz.W; x++) weights[x] = bp.colMsg[x][y];
      weightedLineProbs(pz.rowSpecs[y], cells, weights, out);
      const msg = bp.rowMsg[y];
      for (let x = 0; x < pz.W; x++) {
        const c = cells[x];
        const nv = c === 1 ? 1 : c === 2 ? 0 : 0.5 * msg[x] + 0.5 * out[x];
        if (Math.abs(nv - msg[x]) > 2e-3) bp.dirtyCol[x] = 1;
        msg[x] = nv;
      }
      if (++updates > maxUpdates) return;
    }
    for (let x = 0; x < pz.W; x++) {
      if (!bp.dirtyCol[x]) continue;
      anyDirty = true;
      bp.dirtyCol[x] = 0;
      extractLine(pz, grid, false, x, cells);
      for (let y = 0; y < pz.H; y++) weights[y] = bp.rowMsg[y][x];
      weightedLineProbs(pz.colSpecs[x], cells, weights, out);
      const msg = bp.colMsg[x];
      for (let y = 0; y < pz.H; y++) {
        const c = cells[y];
        const nv = c === 1 ? 1 : c === 2 ? 0 : 0.5 * msg[y] + 0.5 * out[y];
        if (Math.abs(nv - msg[y]) > 2e-3) bp.dirtyRow[y] = 1;
        msg[y] = nv;
      }
      if (++updates > maxUpdates) return;
    }
    if (!anyDirty) return;
  }
}

function combinedP(pr: number, pc: number, prior: number): number {
  const cl = (p: number) => (p < 1e-6 ? 1e-6 : p > 1 - 1e-6 ? 1 - 1e-6 : p);
  const a = cl(pr);
  const b = cl(pc);
  const o = ((a / (1 - a)) * (b / (1 - b))) / (prior / (1 - prior));
  return o / (1 + o);
}

function beliefAt(pz: Puzzle, bp: BPState, x: number, y: number): number {
  return combinedP(bp.rowMsg[y][x], bp.colMsg[x][y], pz.prior);
}


// ---------------------------------------------------------------- probing

// Number of placements of a line consistent with its known cells, capped
// at `cap` (the search only needs to know whether a line is constrained
// enough to branch on, and roughly how much).
function countPlacements(spec: LineSpec, cells: Int8Array, cap: number): number {
  const { n, states: S, transE, transF, offset, k, blocks } = spec;
  workLeft -= n * S + 24;
  let cur = new Float64Array(S);
  let nxt = new Float64Array(S);
  cur[0] = 1;
  for (let i = 0; i < n; i++) {
    nxt.fill(0);
    const c = cells[i];
    for (let s = 0; s < S; s++) {
      const v = cur[s];
      if (v === 0) continue;
      if (c !== 1 && transE[s] >= 0) {
        const t = transE[s];
        nxt[t] = Math.min(cap, nxt[t] + v);
      }
      if (c !== 2 && transF[s] >= 0) {
        const t = transF[s];
        nxt[t] = Math.min(cap, nxt[t] + v);
      }
    }
    const tmp = cur;
    cur = nxt;
    nxt = tmp;
  }
  let total = cur[offset[k]];
  if (k > 0) total += cur[offset[k - 1] + blocks[k - 1]];
  return Math.min(cap, total);
}

// Enumerate a line's placements (as 0/1 patterns over the whole line),
// pruned by a backward-reachability pass so dead branches are never
// entered. Callers first check the placement count, so `limit` is a
// safety net rather than the usual stop.
function enumeratePlacements(spec: LineSpec, cells: Int8Array, limit: number): Uint8Array[] {
  const { n, states: S, transE, transF, offset, k, blocks } = spec;
  workLeft -= n * S + 24;
  const reach = new Uint8Array((n + 1) * S);
  reach[n * S + offset[k]] = 1;
  if (k > 0) reach[n * S + offset[k - 1] + blocks[k - 1]] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i];
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (c !== 1 && transE[s] >= 0 && reach[(i + 1) * S + transE[s]]) ok = 1;
      if (c !== 2 && transF[s] >= 0 && reach[(i + 1) * S + transF[s]]) ok = 1;
      reach[i * S + s] = ok;
    }
  }
  const out: Uint8Array[] = [];
  const pat = new Uint8Array(n);
  const dfs = (i: number, s: number): void => {
    if (out.length >= limit) return;
    if (i === n) {
      out.push(Uint8Array.from(pat));
      return;
    }
    const c = cells[i];
    if (c !== 2 && transF[s] >= 0 && reach[(i + 1) * S + transF[s]]) {
      pat[i] = 1;
      dfs(i + 1, transF[s]);
    }
    if (c !== 1 && transE[s] >= 0 && reach[(i + 1) * S + transE[s]]) {
      pat[i] = 0;
      dfs(i + 1, transE[s]);
    }
  };
  if (reach[0]) dfs(0, 0);
  workLeft -= out.length * n * 2;
  return out;
}

// ---------------------------------------------------------------- search

// mulberry32: small deterministic PRNG; seeds derive from puzzle content
// and restart index only, so runs agree byte for byte.
function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

let bestPartial: State | null = null;
function notePartial(st: State): void {
  if (!bestPartial || st.unknowns < bestPartial.unknowns) {
    bestPartial = { grid: Int8Array.from(st.grid), unknowns: st.unknowns };
  }
}

// The most confident unknown cell by BP belief, with a small seeded jitter
// so restarts explore different orders.
function chooseCell(pz: Puzzle, st: State, bp: BPState, rng: () => number, jitterAmp: number): { cell: number; p: number } {
  let bestCell = -1;
  let bestScore = -1;
  let bestP = 0.5;
  for (let y = 0; y < pz.H; y++) {
    const base = y * pz.W;
    for (let x = 0; x < pz.W; x++) {
      if (st.grid[base + x] !== 0) continue;
      const p = beliefAt(pz, bp, x, y);
      const conf = p >= 0.5 ? p : 1 - p;
      const score = conf + jitterAmp * rng();
      if (score > bestScore) {
        bestScore = score;
        bestCell = base + x;
        bestP = p;
      }
    }
  }
  return { cell: bestCell, p: bestP };
}

interface Frame {
  grid: Int8Array;
  unknowns: number;
  bp: BPState;
  counts: Float64Array; // placements per line: H rows, then W columns
  dirtyCount: Uint8Array; // lines whose placement count is stale
  // Branch options, computed on first entry. A line branch stores one
  // line's placements in likelihood order; a cell branch stores one cell.
  options: Uint8Array[] | null;
  branchLine: number; // line index for placement options, -1 for a cell
  branchCell: number;
  branchP: number;
  next: number;
  // Lazy probing state for line branches: placements before probeIdx have
  // been probed (and either eliminated or turned into children). When
  // preProbed is set, options are already known survivors.
  probeIdx: number;
  preProbed: boolean;
}

function refreshCounts(pz: Puzzle, fr: Frame): void {
  const cells = new Int8Array(MAXN);
  for (let y = 0; y < pz.H; y++) {
    if (!fr.dirtyCount[y]) continue;
    fr.dirtyCount[y] = 0;
    extractLine(pz, fr.grid, true, y, cells);
    fr.counts[y] = countPlacements(pz.rowSpecs[y], cells, 100_000);
  }
  for (let x = 0; x < pz.W; x++) {
    const li = pz.H + x;
    if (!fr.dirtyCount[li]) continue;
    fr.dirtyCount[li] = 0;
    extractLine(pz, fr.grid, false, x, cells);
    fr.counts[li] = countPlacements(pz.colSpecs[x], cells, 100_000);
  }
}

function minCountLine(pz: Puzzle, fr: Frame): [number, number] {
  let bestLine = -1;
  let bestCount = Infinity;
  for (let li = 0; li < pz.H + pz.W; li++) {
    const c = fr.counts[li];
    if (c >= 2 && c < bestCount) {
      bestCount = c;
      bestLine = li;
    }
  }
  return [bestLine, bestCount];
}

// Order placements by BP log-likelihood (most likely first), with seeded
// jitter on restarts so a fresh dive tries a different order.
function orderPlacements(
  pz: Puzzle, fr: Frame, li: number, pats: Uint8Array[], rng: () => number, jitterAmp: number,
): Uint8Array[] {
  const isRow = li < pz.H;
  const idx = isRow ? li : li - pz.H;
  const n = isRow ? pz.W : pz.H;
  const logB = new Float64Array(n);
  const log1B = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const b = Math.min(0.999999, Math.max(0.000001,
      beliefAt(pz, fr.bp, isRow ? i : idx, isRow ? idx : i)));
    logB[i] = Math.log(b);
    log1B[i] = Math.log(1 - b);
  }
  const scored = pats.map((pat) => {
    let ll = 0;
    for (let i = 0; i < n; i++) ll += pat[i] === 1 ? logB[i] : log1B[i];
    if (jitterAmp > 0) ll += jitterAmp * 30 * (rng() - 0.5);
    return { pat, ll };
  });
  scored.sort((a, b) => b.ll - a.ll);
  return scored.map((s) => s.pat);
}

// Apply a placement pattern to a state and propagate. Returns the
// propagate status.
function applyPlacement(pz: Puzzle, st: State, li: number, pat: Uint8Array, changedOut?: number[]): number {
  const isRow = li < pz.H;
  const idx = isRow ? li : li - pz.H;
  const seeds: number[] = [];
  for (let i = 0; i < pat.length; i++) {
    const cellIdx = isRow ? idx * pz.W + i : i * pz.W + idx;
    if (st.grid[cellIdx] === 0) {
      st.grid[cellIdx] = pat[i] === 1 ? 1 : 2;
      st.unknowns--;
      seeds.push(...linesOfCell(pz, cellIdx));
      if (changedOut) changedOut.push(cellIdx);
    }
  }
  return propagate(pz, st, seeds, changedOut);
}

// Placement probing: try the most constrained line's placements (most
// likely first) against exact propagation run to its fixpoint.
// Placements that contradict are eliminated before branching, which
// turns most backtracking into upfront elimination: on sparse grids a
// wrong placement's contradiction often needs a long cascade to surface,
// and only full propagation finds it before the search commits. Every
// placement is examined and every survivor becomes a branch option, so
// the search stays complete. `exhausted` reports whether every
// placement was examined (only then is a single survivor forced, and
// zero survivors a genuine dead end).
function probePlacements(
  pz: Puzzle, fr: Frame, li: number, ordered: Uint8Array[],
): { survivors: Uint8Array[]; exhausted: boolean } {
  const survivors: Uint8Array[] = [];
  let exhausted = true;
  for (const pat of ordered) {
    if (workLeft <= workFloor) {
      exhausted = false;
      break;
    }
    const grid = Int8Array.from(fr.grid);
    const child: State = { grid, unknowns: fr.unknowns };
    const status = applyPlacement(pz, child, li, pat);
    if (status !== 0) survivors.push(pat);
  }
  return { survivors, exhausted };
}

// One capped cell probe: set a cell on a copy and propagate with a small
// work allowance. Partial propagation is sound for both uses made of it:
// a contradiction found is real, and a cell both branches set the same
// way is forced.
function probe(
  pz: Puzzle,
  st: State,
  cell: number,
  v: number,
  cap: number,
): { status: number; grid: Int8Array; changed: number[] } {
  const grid = Int8Array.from(st.grid);
  grid[cell] = v;
  const child: State = { grid, unknowns: st.unknowns - 1 };
  const changed: number[] = [cell];
  const savedFloor = workFloor;
  workFloor = Math.max(savedFloor, workLeft - cap);
  const status = propagate(pz, child, linesOfCell(pz, cell), changed);
  workFloor = savedFloor;
  return { status, grid, changed };
}

// Singleton-consistency rounds: probe unknown cells (most confident
// first) both ways; a side that contradicts forces the other, and a cell
// both sides set the same way is forced. Applies forced cells and
// re-propagates until a round forces nothing. Placement probing alone
// only interrogates one line at a time; cell probing interrogates every
// cell, which cracks mid-size puzzles where no single line is tight
// enough. Returns 0 contradiction, 1 settled, 2 work exhausted.
function probingLoop(pz: Puzzle, st: State, bp: BPState): number {
  const PROBE_CAP = 40_000;
  for (let round = 0; round < 8; round++) {
    if (st.unknowns === 0) return 1;
    if (workLeft <= workFloor) return 2;
    const scored: [number, number][] = [];
    for (let y = 0; y < pz.H; y++) {
      const base = y * pz.W;
      for (let x = 0; x < pz.W; x++) {
        if (st.grid[base + x] !== 0) continue;
        const b = beliefAt(pz, bp, x, y);
        scored.push([base + x, b >= 0.5 ? b : 1 - b]);
      }
    }
    scored.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    const forced = new Map<number, number>();
    let exhausted = false;
    // Probe every cell while the grid is small enough for that to pay;
    // on the largest grids, probing all cells costs more than the
    // deductions are worth, so probe the most confident few hundred.
    const limit = st.unknowns <= 2200 ? scored.length : Math.min(200, scored.length);
    for (let ci = 0; ci < limit; ci++) {
      const cell = scored[ci][0];
      if (st.grid[cell] !== 0) continue;
      if (workLeft <= workFloor) { exhausted = true; break; }
      const rF = probe(pz, st, cell, 1, PROBE_CAP);
      const rE = probe(pz, st, cell, 2, PROBE_CAP);
      if (rF.status === 0 && rE.status === 0) return 0;
      if (rF.status === 0) { forced.set(cell, 2); continue; }
      if (rE.status === 0) { forced.set(cell, 1); continue; }
      const inF = new Set<number>(rF.changed);
      for (const d of rE.changed) {
        if (!inF.has(d) || st.grid[d] !== 0) continue;
        if (rF.grid[d] !== rE.grid[d]) continue;
        const prev = forced.get(d);
        if (prev !== undefined && prev !== rF.grid[d]) return 0;
        forced.set(d, rF.grid[d]);
      }
    }
    if (forced.size === 0) return exhausted ? 2 : 1;
    const seeds: number[] = [];
    for (const [idx, v] of forced) {
      if (st.grid[idx] === 0) {
        st.grid[idx] = v;
        st.unknowns--;
        seeds.push(...linesOfCell(pz, idx));
      } else if (st.grid[idx] !== v) {
        return 0;
      }
    }
    const status = propagate(pz, st, seeds);
    if (status === 0) return 0;
    if (status === 2) return 2;
    if (exhausted) return 2;
  }
  return 1;
}

// Node inference + branch choice. When the most constrained line has few
// placements, probe them all up front: no survivors means the frame is
// dead, one survivor is forced (apply and probe again), several become
// the branch options. When it has many placements, probing them all
// would dominate the node cost, so the frame stores them in likelihood
// order and the dive probes lazily — one placement at a time, only as
// backtracking demands — reusing each probe's propagated grid as the
// child. If every line is too loose to enumerate, branch on the most
// confident cell. Returns 0 dead, 1 branch ready, 2 work exhausted.
const FULL_PROBE_MAX = 400;
const ENUMERATE_MAX = 3000;
function prepareBranch(
  pz: Puzzle, fr: Frame, rng: () => number, jitterAmp: number, flipProb: number,
): number {
  const cells = new Int8Array(MAXN);
  // Singleton consistency first: it forces cells placement probing
  // cannot see, and its contradictions prune dead frames early.
  {
    const st: State = { grid: fr.grid, unknowns: fr.unknowns };
    const status = probingLoop(pz, st, fr.bp);
    fr.unknowns = st.unknowns;
    notePartial(st);
    if (status === 0) return 0;
    if (status === 2) return 2;
    if (fr.unknowns === 0) return 1;
    fr.dirtyCount.fill(1); // probing may have set cells anywhere
  }
  for (let round = 0; round < 3; round++) {
    refreshCounts(pz, fr);
    const [li, bc] = minCountLine(pz, fr);
    if (li < 0) return 1; // no line has 2+ placements: solved or stuck
    const isRow = li < pz.H;
    const idx = isRow ? li : li - pz.H;
    extractLine(pz, fr.grid, isRow, idx, cells);
    const spec = isRow ? pz.rowSpecs[idx] : pz.colSpecs[idx];
    if (bc > FULL_PROBE_MAX) {
      if (bc > ENUMERATE_MAX) break;
      const pats = enumeratePlacements(spec, cells, ENUMERATE_MAX);
      fr.branchLine = li;
      fr.options = orderPlacements(pz, fr, li, pats, rng, jitterAmp);
      fr.probeIdx = 0;
      fr.preProbed = false;
      fr.next = 0;
      return 1;
    }
    const pats = enumeratePlacements(spec, cells, FULL_PROBE_MAX);
    const ordered = orderPlacements(pz, fr, li, pats, rng, jitterAmp);
    const { survivors, exhausted } = probePlacements(pz, fr, li, ordered);
    if (workLeft <= workFloor) return 2;
    if (survivors.length === 0) return exhausted ? 0 : 2;
    if (survivors.length === 1 && exhausted) {
      const st: State = { grid: fr.grid, unknowns: fr.unknowns };
      const changed: number[] = [];
      const status = applyPlacement(pz, st, li, survivors[0], changed);
      fr.unknowns = st.unknowns;
      notePartial(st);
      if (status === 0) return 0;
      if (status === 2) return 2;
      markDirty(pz, fr.bp, changed);
      for (const cellIdx of changed) {
        const y = Math.floor(cellIdx / pz.W);
        fr.dirtyCount[y] = 1;
        fr.dirtyCount[pz.H + (cellIdx - y * pz.W)] = 1;
      }
      if (fr.unknowns === 0) return 1;
      continue;
    }
    fr.branchLine = li;
    fr.options = survivors;
    fr.probeIdx = 0;
    fr.preProbed = true;
    fr.next = 0;
    return 1;
  }
  const st: State = { grid: fr.grid, unknowns: fr.unknowns };
  const { cell, p } = chooseCell(pz, st, fr.bp, rng, jitterAmp);
  if (cell < 0) return 1;
  fr.branchLine = -1;
  fr.branchCell = cell;
  fr.branchP = rng() < flipProb ? 1 - p : p;
  fr.options = [];
  fr.next = 0;
  return 1;
}

// One depth-first dive, capped by node count. Returns the solved grid,
// 'restart' when the cap or the work floor stopped it, or null when the
// whole tree was exhausted (the puzzle has no solution — not expected).
function dive(
  pz: Puzzle,
  nodeCap: number,
  rng: () => number,
  jitterAmp: number,
  flipProb: number,
): Int8Array | 'restart' | null {
  const grid0 = new Int8Array(pz.W * pz.H);
  const st0: State = { grid: grid0, unknowns: pz.W * pz.H };
  const status0 = propagate(pz, st0, allLines(pz));
  if (status0 === 0) return null;
  if (status0 === 2) { notePartial(st0); return 'restart'; }
  if (st0.unknowns === 0) return grid0;
  notePartial(st0);
  const stack: Frame[] = [{
    grid: grid0,
    unknowns: st0.unknowns,
    bp: initBP(pz),
    counts: new Float64Array(pz.H + pz.W),
    dirtyCount: new Uint8Array(pz.H + pz.W).fill(1),
    options: null,
    branchLine: -1,
    branchCell: -1,
    branchP: 0.5,
    next: 0,
    probeIdx: 0,
    preProbed: false,
  }];
  let nodes = 0;
  while (stack.length > 0) {
    const fr = stack[stack.length - 1];
    if (fr.options === null) {
      // Beliefs are computed once, on the clean propagated grid at the
      // root, and then frozen: re-running BP around pinned cells (some of
      // them wrong guesses) sharpens the messages around those guesses
      // and degrades the placement ordering, while the root beliefs stay
      // the honest global evidence for the whole dive.
      if (stack.length === 1 && nodes === 0) bpUpdate(pz, fr.grid, fr.bp, 6000);
      if (workLeft <= workFloor) return 'restart';
      const prep = prepareBranch(pz, fr, rng, jitterAmp, flipProb);
      if (prep === 0) { stack.pop(); continue; }
      if (prep === 2) return 'restart';
      if (fr.unknowns === 0) return fr.grid;
      if (fr.options === null) { stack.pop(); continue; }
    }
    let child: State | null = null;
    let changed: number[] = [];
    if (fr.branchLine >= 0) {
      // Lazy probing: probe placements in likelihood order until one
      // survives; its propagated grid becomes the child. Placements are
      // only probed as backtracking demands them.
      const opts = fr.options as Uint8Array[];
      while (fr.probeIdx < opts.length) {
        if (workLeft <= workFloor) return 'restart';
        const pat = opts[fr.probeIdx++];
        const cand: State = { grid: Int8Array.from(fr.grid), unknowns: fr.unknowns };
        const ch: number[] = [];
        const status = applyPlacement(pz, cand, fr.branchLine, pat, ch);
        if (status === 0) continue;
        if (status === 2) { notePartial(cand); return 'restart'; }
        child = cand;
        changed = ch;
        break;
      }
      if (child === null) {
        stack.pop();
        continue;
      }
    } else {
      if (fr.next >= 2) {
        stack.pop();
        continue;
      }
      const grid = Int8Array.from(fr.grid);
      child = { grid, unknowns: fr.unknowns };
      const first = fr.branchP >= 0.5 ? 1 : 2;
      const v = fr.next === 0 ? first : (first === 1 ? 2 : 1);
      fr.next++;
      grid[fr.branchCell] = v;
      child.unknowns--;
      changed = [fr.branchCell];
      const status = propagate(pz, child, linesOfCell(pz, fr.branchCell), changed);
      if (status === 0) continue;
      if (status === 2) { notePartial(child); return 'restart'; }
    }
    nodes++;
    notePartial(child);
    if (child.unknowns === 0) return child.grid;
    if (nodes > nodeCap) return 'restart';
    const childBP = cloneBP(fr.bp);
    markDirty(pz, childBP, changed);
    const childDirty = Uint8Array.from(fr.dirtyCount);
    for (const cellIdx of changed) {
      const y = Math.floor(cellIdx / pz.W);
      childDirty[y] = 1;
      childDirty[pz.H + (cellIdx - y * pz.W)] = 1;
    }
    stack.push({
      grid: child.grid,
      unknowns: child.unknowns,
      bp: childBP,
      counts: Float64Array.from(fr.counts),
      dirtyCount: childDirty,
      options: null,
      branchLine: -1,
      branchCell: -1,
      branchP: 0.5,
      next: 0,
      probeIdx: 0,
      preProbed: false,
    });
  }
  return null;
}

// ---------------------------------------------------------------- verification

function clueOfLine(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}
function verify(pz: Puzzle, grid: Int8Array): boolean {
  const row: number[] = new Array(pz.W);
  const col: number[] = new Array(pz.H);
  for (let y = 0; y < pz.H; y++) {
    for (let x = 0; x < pz.W; x++) row[x] = grid[y * pz.W + x];
    if (!sameClue(clueOfLine(row), pz.rowClues[y])) return false;
  }
  for (let x = 0; x < pz.W; x++) {
    for (let y = 0; y < pz.H; y++) col[y] = grid[y * pz.W + x];
    if (!sameClue(clueOfLine(col), pz.colClues[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------- driver

interface AttemptResult {
  solved: boolean;
  grid: Int8Array;
  unknowns: number;
}

// Luby restart sequence (1,1,2,1,1,2,4,...): mostly short dives, which
// escape subtrees poisoned by an early wrong placement, with occasional
// long ones for dives that descend cleanly.
function luby(i: number): number {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

function attempt(pz: Puzzle, slice: number): AttemptResult {
  workFloor = Math.max(RESERVE, workLeft - slice);
  bestPartial = { grid: new Int8Array(pz.W * pz.H), unknowns: pz.W * pz.H };
  let restart = 0;
  while (workLeft > workFloor) {
    const seed = (0x9e3779b9 ^ Math.imul(restart + 1, 0x85ebca6b) ^ Math.imul(pz.W * 131 + pz.H * 17, 0x27d4eb2f)) >>> 0;
    const rng = makeRng(seed);
    const jitter = restart === 0 ? 0 : 0.15;
    const flip = restart === 0 ? 0 : 0.04;
    const cap = 250 * luby(restart + 1);
    const r = dive(pz, cap, rng, jitter, flip);
    if (r !== null && r !== 'restart' && verify(pz, r)) {
      return { solved: true, grid: r, unknowns: 0 };
    }
    // A null dive means this dive's search path died (the puzzle is
    // solvable by construction, so a fresh seed is worth more than
    // stopping); the work budget bounds the total effort either way.
    if (restart > 400) break;
    restart++;
  }
  const bp = bestPartial as State;
  return { solved: false, grid: bp.grid, unknowns: bp.unknowns };
}

function writeSolution(pz: Puzzle, grid: Int8Array): void {
  const rows: string[] = [];
  for (let y = 0; y < pz.H; y++) {
    let row = '';
    for (let x = 0; x < pz.W; x++) row += grid[y * pz.W + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, pz.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, pz.id, 'solution.txt'), rows.join('\n') + '\n');
}

function main(): void {
  const ids = readdirSync(INPUT_DIR)
    .sort()
    .filter((id) => existsSync(join(INPUT_DIR, id, 'puzzle.txt')));
  const puzzles: Puzzle[] = [];
  let totalCells = 0;
  for (const id of ids) {
    try {
      const pz = parsePuzzle(id, readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
      puzzles.push(pz);
      totalCells += pz.W * pz.H;
      // Answer every instance in valid format up front, then improve.
      writeSolution(pz, new Int8Array(pz.W * pz.H));
    } catch {
      // Unreadable instance: nothing valid can be written for it.
    }
  }
  const results = new Map<string, AttemptResult>();
  // Round 1 spends about 45% of the budget, split by puzzle size; later
  // rounds triple the per-cell slice for whatever is still unsolved.
  let perCell = Math.max(1, Math.floor((TOTAL_WORK * 0.45) / Math.max(1, totalCells)));
  for (let round = 0; round < 8; round++) {
    let anyUnsolved = false;
    for (const pz of puzzles) {
      const prev = results.get(pz.id);
      if (prev?.solved) continue;
      if (workLeft <= RESERVE) { anyUnsolved = true; break; }
      let r: AttemptResult;
      try {
        r = attempt(pz, pz.W * pz.H * perCell);
      } catch {
        r = prev ?? { solved: false, grid: new Int8Array(pz.W * pz.H), unknowns: pz.W * pz.H };
      }
      if (!prev || r.solved || r.unknowns < prev.unknowns) {
        results.set(pz.id, r);
        try { writeSolution(pz, r.grid); } catch { /* keep the earlier answer */ }
      }
      if (!r.solved) anyUnsolved = true;
    }
    if (!anyUnsolved) break;
    perCell *= 3;
  }
}

main();
