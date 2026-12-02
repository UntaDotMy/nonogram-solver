// Nonogram solver: exact line solving by dynamic programming over block
// placements, propagated to a fixed point, plus deterministic backtracking
// search for puzzles line solving alone cannot finish.
//
// Usage (grader contract): node main.ts with
//   MAKEFUN_INPUT_DIR  (default /input): one subdirectory per instance id,
//                          each holding puzzle.txt
//   MAKEFUN_OUTPUT_DIR (default /output): writes <id>/solution.txt per id
// puzzle.txt: "<width> <height>", then height row clues, then width column
// clues; a clue is block lengths separated by spaces, "0" for an empty line.
// solution.txt: exactly height lines of '#' / '.', one per row.
//
// Deterministic: fixed iteration order, fixed branch order, no clocks, no
// randomness. The search budget is a pure node counter, so two runs write
// identical bytes.
//
// Performance notes: propagation only re-solves lines whose cells changed
// (dirty-line queue), the DP tables live in scratch buffers reused across
// calls, and branching picks the line with the fewest completions and tries
// each of its placements in turn (line branching), which fixes a whole line
// at once and keeps the search tree small on the large dense puzzles.

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Deterministic search budget per puzzle (nodes of the backtracking tree).
const NODE_BUDGET = 8000;
// Deterministic work budget per puzzle, counted in line-solve units
// (one unit per line solve or placement count, two per fill-count pass).
// This is the real bound on a hard puzzle: the per-node cost grows with
// puzzle size, so a node budget alone lets one large puzzle eat the whole
// grading window. Puzzles that yield solve in well under a hundred nodes,
// so this cap costs nothing on the puzzles that do solve.
const WORK_LIMIT = 100000;
// Thrown to unwind the search the moment the work budget is spent.
const WORK_LIMIT_HIT = { workLimit: true };
// Branch on a whole line when it has at most this many completions.
const LINE_BRANCH_MAX = 64;
// Completion counts are capped; anything at the cap is "very many".
const COUNT_CAP = 1000000;

const DEBUG = process.env.NONO_DEBUG === '1';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/).map(Number);
  const width = parts[0];
  const height = parts[1];
  const clue = (line: string): number[] => {
    const t = line.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Scratch buffers, allocated once per puzzle and reused by every line solve.
// pref / suff are (maxK+1) x (maxN+1) boolean tables, cnt the matching
// counting table.
// ---------------------------------------------------------------------------

interface Scratch {
  maxN: number;
  maxK: number;
  stride: number; // maxN + 1
  pref: Uint8Array;
  suff: Uint8Array;
  cnt: Float64Array;
  cntSuff: Float64Array;
  fillCount: Float64Array;
  lineOut: Int8Array;
  diff: Int32Array;
  filledBefore: Int32Array;
  emptyBefore: Int32Array;
  lineBuf: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  queue: Int32Array;
  rowUnknowns: Int32Array;
  colUnknowns: Int32Array;
  work: number;
  workLimit: number;
}

function makeScratch(maxN: number, maxK: number, width: number, height: number): Scratch {
  const stride = maxN + 1;
  return {
    maxN,
    maxK,
    stride,
    pref: new Uint8Array((maxK + 1) * stride),
    suff: new Uint8Array((maxK + 1) * stride),
    cnt: new Float64Array((maxK + 1) * stride),
    cntSuff: new Float64Array((maxK + 1) * stride),
    fillCount: new Float64Array(maxN),
    lineOut: new Int8Array(maxN),
    diff: new Int32Array(maxN + 1),
    filledBefore: new Int32Array(maxN + 1),
    emptyBefore: new Int32Array(maxN + 1),
    lineBuf: new Int8Array(Math.max(width, height)),
    rowDirty: new Uint8Array(height),
    colDirty: new Uint8Array(width),
    queue: new Int32Array(width * height + width + height + 16),
    rowUnknowns: new Int32Array(height),
    colUnknowns: new Int32Array(width),
    work: 0,
    workLimit: WORK_LIMIT,
  };
}

// Charge work units; unwinds the search when the budget is spent.
function charge(sc: Scratch, units: number): void {
  sc.work += units;
  if (sc.work > sc.workLimit) throw WORK_LIMIT_HIT;
}

// ---------------------------------------------------------------------------
// Line DP tables.
//
// pref[i][p]: blocks 0..i-1 can be placed inside cells [0, p).
// suff[i][p]: blocks i..k-1 can be placed inside cells [p, n).
// Fills the prefix sums, pref and suff in scratch. Returns false when no
// placement of the clue agrees with the known cells.
// ---------------------------------------------------------------------------

function computeTables(known: Int8Array, n: number, clue: number[], sc: Scratch): boolean {
  const k = clue.length;
  const S = sc.stride;
  const { pref, suff, filledBefore, emptyBefore } = sc;

  for (let i = 0; i < n; i++) {
    filledBefore[i + 1] = filledBefore[i] + (known[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const canBeEmpty = (l: number, r: number): boolean => filledBefore[r] - filledBefore[l] === 0;
  const canBeFilled = (l: number, r: number): boolean => emptyBefore[r] - emptyBefore[l] === 0;

  for (let p = 0; p <= n; p++) pref[p] = canBeEmpty(0, p) ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const cur = i * S;
    const prev = (i - 1) * S;
    pref[cur] = 0;
    for (let p = 1; p <= n; p++) {
      let ok = 0;
      if (known[p - 1] !== FILLED && pref[cur + p - 1]) ok = 1;
      const s = p - b;
      if (s >= 0 && canBeFilled(s, p) && (s === 0 || known[s - 1] !== FILLED)) {
        if (pref[prev + (s === 0 ? 0 : s - 1)]) ok = 1;
      }
      pref[cur + p] = ok;
    }
  }

  const sK = k * S;
  for (let p = 0; p <= n; p++) suff[sK + p] = canBeEmpty(p, n) ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i];
    const cur = i * S;
    const next = (i + 1) * S;
    suff[cur + n] = 0;
    for (let p = n - 1; p >= 0; p--) {
      let ok = 0;
      if (known[p] !== FILLED && suff[cur + p + 1]) ok = 1;
      const e = p + b;
      if (e <= n && canBeFilled(p, e) && (e === n || known[e] !== FILLED)) {
        if (suff[next + (e === n ? n : e + 1)]) ok = 1;
      }
      suff[cur + p] = ok;
    }
  }

  return pref[k * S + n] === 1;
}

// For one line with a block clue and some cells already known, find every
// cell forced filled or forced empty by some placement of the blocks that
// agrees with the known cells. Returns the solved line in scratch.lineOut,
// or null on contradiction. A cell can be filled iff some block covers it
// in a feasible placement; it can be empty iff some split of the blocks
// puts it in a gap.
function solveLine(known: Int8Array, n: number, clue: number[], sc: Scratch): Int8Array | null {
  charge(sc, 1);
  const k = clue.length;
  const S = sc.stride;
  const { pref, suff, lineOut, diff } = sc;
  if (!computeTables(known, n, clue, sc)) return null;

  diff.fill(0, 0, n + 1);
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    const pre = i * S;
    const post = (i + 1) * S;
    for (let s = 0; s + b <= n; s++) {
      if (sc.emptyBefore[s + b] - sc.emptyBefore[s] !== 0) continue;
      if (s > 0 && known[s - 1] === FILLED) continue;
      const e = s + b;
      if (e < n && known[e] === FILLED) continue;
      if (!pref[pre + (s === 0 ? 0 : s - 1)]) continue;
      if (!suff[post + (e === n ? n : e + 1)]) continue;
      diff[s]++;
      diff[e]--;
    }
  }

  let cover = 0;
  for (let j = 0; j < n; j++) {
    cover += diff[j];
    const filledPossible = cover > 0;
    let emptyPossible = 0;
    if (known[j] !== FILLED) {
      for (let i = 0; i <= k; i++) {
        if (pref[i * S + j] && suff[i * S + j + 1]) {
          emptyPossible = 1;
          break;
        }
      }
    }
    const v = known[j];
    if (v === FILLED) {
      if (!filledPossible) return null;
      lineOut[j] = FILLED;
    } else if (v === EMPTY) {
      if (!emptyPossible) return null;
      lineOut[j] = EMPTY;
    } else if (!filledPossible && !emptyPossible) {
      return null;
    } else if (!emptyPossible) {
      lineOut[j] = FILLED;
    } else if (!filledPossible) {
      lineOut[j] = EMPTY;
    } else {
      lineOut[j] = UNKNOWN;
    }
  }
  return lineOut;
}

// Number of placements of the clue agreeing with the known cells, capped
// at COUNT_CAP. Same recurrence as the prefix table, but counting.
function countPlacements(known: Int8Array, n: number, clue: number[], sc: Scratch): number {
  charge(sc, 1);
  const k = clue.length;
  const S = sc.stride;
  const { cnt, filledBefore, emptyBefore } = sc;
  for (let i = 0; i < n; i++) {
    filledBefore[i + 1] = filledBefore[i] + (known[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const canBeEmpty = (l: number, r: number): boolean => filledBefore[r] - filledBefore[l] === 0;
  const canBeFilled = (l: number, r: number): boolean => emptyBefore[r] - emptyBefore[l] === 0;
  for (let p = 0; p <= n; p++) cnt[p] = canBeEmpty(0, p) ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const cur = i * S;
    const prev = (i - 1) * S;
    cnt[cur] = 0;
    for (let p = 1; p <= n; p++) {
      let total = 0;
      if (known[p - 1] !== FILLED) total += cnt[cur + p - 1];
      const s = p - b;
      if (s >= 0 && canBeFilled(s, p) && (s === 0 || known[s - 1] !== FILLED)) {
        total += cnt[prev + (s === 0 ? 0 : s - 1)];
      }
      cnt[cur + p] = total > COUNT_CAP ? COUNT_CAP : total;
    }
  }
  return cnt[k * S + n];
}

// For each cell of the line, how many placements have it filled, from
// counting prefix / suffix tables. Returns null on contradiction.
// The total is the number of placements; fillCount[j] is the number of
// those with cell j filled. A cell whose filled count is
// near half the total splits the search most evenly.
function cellFillCounts(known: Int8Array, n: number, clue: number[], sc: Scratch): { total: number; filled: Float64Array } | null {
  charge(sc, 2);
  const k = clue.length;
  const S = sc.stride;
  const { cnt, cntSuff, fillCount, filledBefore, emptyBefore } = sc;
  // No cap here: counts stay exact in doubles (placements are at most
  // 2^70, far below the double range), so the filled / total ratios are
  // true single-line marginals.
  for (let i = 0; i < n; i++) {
    filledBefore[i + 1] = filledBefore[i] + (known[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const canBeEmpty = (l: number, r: number): boolean => filledBefore[r] - filledBefore[l] === 0;
  const canBeFilled = (l: number, r: number): boolean => emptyBefore[r] - emptyBefore[l] === 0;
  for (let p = 0; p <= n; p++) cnt[p] = canBeEmpty(0, p) ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const cur = i * S;
    const prev = (i - 1) * S;
    cnt[cur] = 0;
    for (let p = 1; p <= n; p++) {
      let total = 0;
      if (known[p - 1] !== FILLED) total += cnt[cur + p - 1];
      const s = p - b;
      if (s >= 0 && canBeFilled(s, p) && (s === 0 || known[s - 1] !== FILLED)) {
        total += cnt[prev + (s === 0 ? 0 : s - 1)];
      }
      cnt[cur + p] = total;
    }
  }
  const total = cnt[k * S + n];
  if (total === 0) return null;
  for (let p = 0; p <= n; p++) cntSuff[k * S + p] = canBeEmpty(p, n) ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i];
    const cur = i * S;
    const next = (i + 1) * S;
    cntSuff[cur + n] = 0;
    for (let p = n - 1; p >= 0; p--) {
      let ways = 0;
      if (known[p] !== FILLED) ways += cntSuff[cur + p + 1];
      const e = p + b;
      if (e <= n && canBeFilled(p, e) && (e === n || known[e] !== FILLED)) {
        ways += cntSuff[next + (e === n ? n : e + 1)];
      }
      cntSuff[cur + p] = ways;
    }
  }
  fillCount.fill(0, 0, n);
  const diff = new Float64Array(n + 1);
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    const pre = i * S;
    const post = (i + 1) * S;
    for (let s = 0; s + b <= n; s++) {
      if (emptyBefore[s + b] - emptyBefore[s] !== 0) continue;
      if (s > 0 && known[s - 1] === FILLED) continue;
      const e = s + b;
      if (e < n && known[e] === FILLED) continue;
      const ways = cnt[pre + (s === 0 ? 0 : s - 1)] * cntSuff[post + (e === n ? n : e + 1)];
      if (ways === 0) continue;
      diff[s] += ways;
      diff[e] -= ways;
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += diff[j];
    fillCount[j] = run;
  }
  return { total, filled: fillCount };
}

// Every placement of the clue agreeing with the known cells, as full lines
// (FILLED / EMPTY, no unknowns). Returns null when there are more than
// maxCount of them, so the caller can fall back to branching on one cell.
function enumeratePlacements(known: Int8Array, n: number, clue: number[], sc: Scratch, maxCount: number): Int8Array[] | null {
  charge(sc, 1);
  const k = clue.length;
  const S = sc.stride;
  if (!computeTables(known, n, clue, sc)) return [];
  const { filledBefore, emptyBefore, suff } = sc;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n); // starts all EMPTY; blocks are painted in
  let tooMany = false;
  const dfs = (i: number, pos: number): void => {
    if (tooMany) return;
    if (i === k) {
      out.push(new Int8Array(cur));
      if (out.length > maxCount) tooMany = true;
      return;
    }
    const b = clue[i];
    for (let s = pos; s + b <= n; s++) {
      const e = s + b;
      if (filledBefore[s] - filledBefore[pos] !== 0) continue;
      if (s > 0 && known[s - 1] === FILLED) continue;
      if (emptyBefore[e] - emptyBefore[s] !== 0) continue;
      if (e < n && known[e] === FILLED) continue;
      if (!suff[(i + 1) * S + (e === n ? n : e + 1)]) continue;
      for (let j = s; j < e; j++) cur[j] = FILLED;
      dfs(i + 1, e + 1);
      for (let j = s; j < e; j++) cur[j] = EMPTY;
      if (tooMany) return;
    }
  };
  dfs(0, 0);
  return tooMany ? null : out;
}

// Whether a fully known line (no unknown cells) satisfies its clue, by
// reading its block lengths directly. O(n): far cheaper than the DP, and
// the only question a determined line still needs answering.
function lineMatchesClue(line: Int8Array, n: number, clue: number[]): boolean {
  let block = 0;
  let bi = 0;
  for (let j = 0; j < n; j++) {
    if (line[j] === FILLED) {
      block++;
    } else if (block > 0) {
      if (bi >= clue.length || clue[bi] !== block) return false;
      bi++;
      block = 0;
    }
  }
  if (block > 0) {
    if (bi >= clue.length || clue[bi] !== block) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation with a dirty-line queue.
// Lines are numbered 0..height-1 for rows, height..height+width-1 for
// columns. `seed` lists the lines to solve first; solving a line marks the
// perpendicular lines of any cell it changes as dirty. Returns false on
// contradiction. Cells only ever go from unknown to decided, so this
// terminates.
// ---------------------------------------------------------------------------

function propagate(grid: Int8Array, p: Puzzle, sc: Scratch, seed: number[]): boolean {
  const W = p.width;
  const H = p.height;
  const { rowDirty, colDirty, queue, lineBuf } = sc;
  rowDirty.fill(0);
  colDirty.fill(0);
  let tail = 0;
  const markRow = (y: number): void => {
    if (!rowDirty[y]) {
      rowDirty[y] = 1;
      queue[tail++] = y;
    }
  };
  const markCol = (x: number): void => {
    if (!colDirty[x]) {
      colDirty[x] = 1;
      queue[tail++] = H + x;
    }
  };
  for (const line of seed) {
    if (line < H) markRow(line);
    else markCol(line - H);
  }
  let head = 0;
  while (head < tail) {
    const line = queue[head++];
    if (line < H) {
      const y = line;
      rowDirty[y] = 0;
      let unknowns = 0;
      for (let x = 0; x < W; x++) {
        lineBuf[x] = grid[y * W + x];
        if (grid[y * W + x] === UNKNOWN) unknowns++;
      }
      if (unknowns === 0) {
        if (!lineMatchesClue(lineBuf, W, p.rows[y])) return false;
        continue;
      }
      const solved = solveLine(lineBuf, W, p.rows[y], sc);
      if (solved === null) return false;
      for (let x = 0; x < W; x++) {
        if (solved[x] !== grid[y * W + x]) {
          grid[y * W + x] = solved[x];
          markCol(x);
        }
      }
    } else {
      const x = line - H;
      colDirty[x] = 0;
      let unknowns = 0;
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x];
        if (grid[y * W + x] === UNKNOWN) unknowns++;
      }
      if (unknowns === 0) {
        if (!lineMatchesClue(lineBuf, H, p.cols[x])) return false;
        continue;
      }
      const solved = solveLine(lineBuf, H, p.cols[x], sc);
      if (solved === null) return false;
      for (let y = 0; y < H; y++) {
        if (solved[y] !== grid[y * W + x]) {
          grid[y * W + x] = solved[y];
          markRow(y);
        }
      }
    }
  }
  return true;
}

function allLines(p: Puzzle): number[] {
  const out: number[] = [];
  for (let i = 0; i < p.height + p.width; i++) out.push(i);
  return out;
}

interface BranchChoice {
  isRow: boolean;
  index: number; // row y or column x
  count: number; // completions of that line
  cell: number; // flat grid index of the cell to branch on
  tryFilledFirst: boolean; // try the likelier value first
}

// Pick the next branch: among lines that still have unknowns, take the
// ones with nearly the fewest unknown cells, then among those the fewest
// completions, and inside that line branch on the unknown cell whose
// single-line marginal is most extreme (see below).
// Returns null when the grid is complete.
function pickBranch(grid: Int8Array, p: Puzzle, sc: Scratch): BranchChoice | null {
  const W = p.width;
  const H = p.height;
  const { lineBuf, rowUnknowns, colUnknowns } = sc;
  let bestUnknowns = Infinity;
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) u++;
    rowUnknowns[y] = u;
    if (u > 0 && u < bestUnknowns) bestUnknowns = u;
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
    colUnknowns[x] = u;
    if (u > 0 && u < bestUnknowns) bestUnknowns = u;
  }
  if (bestUnknowns === Infinity) return null;
  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIndex = -1;
  for (let y = 0; y < H; y++) {
    if (rowUnknowns[y] !== bestUnknowns) continue;
    for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
    const c = countPlacements(lineBuf, W, p.rows[y], sc);
    if (c < bestCount) {
      bestCount = c;
      bestIsRow = true;
      bestIndex = y;
    }
  }
  for (let x = 0; x < W; x++) {
    if (colUnknowns[x] !== bestUnknowns) continue;
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
    const c = countPlacements(lineBuf, H, p.cols[x], sc);
    if (c < bestCount) {
      bestCount = c;
      bestIsRow = false;
      bestIndex = x;
    }
  }
  // Branch on the unknown cell of the chosen line whose single-line
  // marginal is most extreme (closest to certainly filled or certainly
  // empty): fixing the cells the clues are most sure about first follows
  // the marginals toward a solution, and the likelier value is tried
  // first. (The marginals come from exact placement counts, so a cell
  // the line is sure about is usually right; backtracking corrects it
  // when it is not.)
  if (bestIsRow) {
    for (let x = 0; x < W; x++) lineBuf[x] = grid[bestIndex * W + x];
  } else {
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + bestIndex];
  }
  const n = bestIsRow ? W : H;
  const clue = bestIsRow ? p.rows[bestIndex] : p.cols[bestIndex];
  const counts = cellFillCounts(lineBuf, n, clue, sc);
  let cell = -1;
  let tryFilledFirst = true;
  if (counts !== null && counts.total > 0) {
    let bestScore = -1;
    for (let j = 0; j < n; j++) {
      const v = bestIsRow ? grid[bestIndex * W + j] : grid[j * W + bestIndex];
      if (v !== UNKNOWN) continue;
      const pFill = counts.filled[j] / counts.total;
      const score = Math.abs(pFill - 0.5);
      if (score > bestScore) {
        bestScore = score;
        cell = bestIsRow ? bestIndex * W + j : j * W + bestIndex;
        tryFilledFirst = pFill >= 0.5;
      }
    }
  }
  if (cell === -1) {
    // Fallback: first unknown cell of the chosen line.
    if (bestIsRow) {
      for (let x = 0; x < W; x++) {
        if (grid[bestIndex * W + x] === UNKNOWN) {
          cell = bestIndex * W + x;
          break;
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (grid[y * W + bestIndex] === UNKNOWN) {
          cell = y * W + bestIndex;
          break;
        }
      }
    }
  }
  return { isRow: bestIsRow, index: bestIndex, count: bestCount, cell, tryFilledFirst };
}

interface SearchState {
  nodes: number;
  budgetHit: boolean;
}

// Depth-first search with propagation at every node. Returns a solved grid,
// or null when this branch is contradictory or the node budget ran out
// (state.budgetHit then records which).
function search(grid: Int8Array, p: Puzzle, sc: Scratch, seed: number[], st: SearchState): Int8Array | null {
  if (!propagate(grid, p, sc, seed)) return null;
  const choice = pickBranch(grid, p, sc);
  if (choice === null) return grid;
  st.nodes++;
  if (st.nodes > NODE_BUDGET) {
    st.budgetHit = true;
    return null;
  }
  const W = p.width;
  const H = p.height;
  if (choice.count <= LINE_BRANCH_MAX) {
    // Branch on the whole line: try each of its placements in turn.
    const { lineBuf } = sc;
    if (choice.isRow) {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[choice.index * W + x];
    } else {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + choice.index];
    }
    const clue = choice.isRow ? p.rows[choice.index] : p.cols[choice.index];
    const n = choice.isRow ? W : H;
    const placements = enumeratePlacements(lineBuf, n, clue, sc, LINE_BRANCH_MAX);
    if (placements !== null) {
      const seedLines: number[] = [];
      if (choice.isRow) {
        for (let x = 0; x < W; x++) seedLines.push(H + x);
      } else {
        for (let y = 0; y < H; y++) seedLines.push(y);
      }
      for (const pl of placements) {
        const next = new Int8Array(grid);
        if (choice.isRow) {
          for (let x = 0; x < W; x++) next[choice.index * W + x] = pl[x];
        } else {
          for (let y = 0; y < H; y++) next[y * W + choice.index] = pl[y];
        }
        const solved = search(next, p, sc, seedLines, st);
        if (solved !== null) return solved;
        if (st.budgetHit) return null;
      }
      return null;
    }
    // More placements than the cap after all: fall through to one cell.
  }
  const idx = choice.cell;
  const y = Math.floor(idx / W);
  const x = idx % W;
  const values = choice.tryFilledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const value of values) {
    const next = new Int8Array(grid);
    next[idx] = value;
    const solved = search(next, p, sc, [y, H + x], st);
    if (solved !== null) return solved;
    if (st.budgetHit) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean; nodes: number; budgetHit: boolean } {
  let maxK = 0;
  for (const c of p.rows) maxK = Math.max(maxK, c.length);
  for (const c of p.cols) maxK = Math.max(maxK, c.length);
  const sc = makeScratch(Math.max(p.width, p.height), maxK, p.width, p.height);
  const grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
  const st: SearchState = { nodes: 0, budgetHit: false };
  try {
    const solved = search(grid, p, sc, allLines(p), st);
    if (solved !== null) {
      return { grid: solved, solved: true, nodes: st.nodes, budgetHit: false };
    }
  } catch (e) {
    if (e !== WORK_LIMIT_HIT) throw e;
    st.budgetHit = true;
  }
  // Fall back to the best partial grid we have (propagation from the start,
  // unknowns written as empty) so the output is always a valid-format grid.
  // The fallback propagation runs without the work limit: it is a single
  // pass from scratch and finishes quickly.
  const partial = new Int8Array(p.width * p.height).fill(UNKNOWN);
  sc.work = 0;
  sc.workLimit = Number.POSITIVE_INFINITY;
  propagate(partial, p, sc, allLines(p));
  for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return { grid: partial, solved: false, nodes: st.nodes, budgetHit: st.budgetHit };
}

function gridToText(grid: Int8Array, p: Puzzle): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let ids: string[] = [];
  try {
    ids = readdirSync(inputDir).sort();
  } catch {
    return;
  }
  for (const id of ids) {
    const puzzlePath = join(inputDir, id, 'puzzle.txt');
    if (!existsSync(puzzlePath)) continue;
    try {
      const puzzle = parsePuzzle(readFileSync(puzzlePath, 'utf8'));
      let text: string;
      try {
        const result = solvePuzzle(puzzle);
        if (DEBUG) {
          console.error(`${id}: solved=${result.solved} nodes=${result.nodes} budgetHit=${result.budgetHit}`);
        }
        text = gridToText(result.grid, puzzle);
      } catch {
        // Never crash on one puzzle: emit an empty grid of the right size.
        text = Array.from({ length: puzzle.height }, () => '.'.repeat(puzzle.width)).join('\n') + '\n';
      }
      mkdirSync(join(outputDir, id), { recursive: true });
      writeFileSync(join(outputDir, id, 'solution.txt'), text);
    } catch {
      // If even parsing fails, there is nothing safe to write; move on.
      continue;
    }
  }
}

main();
