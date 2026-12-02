import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const BLACK = 1;
const WHITE = 2;
const OPEN = 0;
const DEAD = -1;
const PAUSED = -2;
const SOLVED = 1;
const PROGRESS = 2;
const MIN_SLICE = 480_000;
const TOTAL_WORK = 3_200_000_000;

type Puzzle = { width: number; height: number; clues: number[][] };
type Line = { cells: Int32Array; blocks: number[]; key: number; cost: number };

function readPuzzle(text: string): Puzzle {
  const rows = text.trim().split(/\r?\n/);
  const [width, height] = rows.shift()!.trim().split(/\s+/).map(Number);
  const clues = rows.map(row => row.trim() === '0' ? [] : row.trim().split(/\s+/).map(Number));
  return { width, height, clues };
}

// F[b,p] counts prefixes of p cells with b blocks. The last transition is
// either a white cell or an entire block with its separator on the left.
// The suffix table mirrors this convention, with its separator on the right.
class LineDP {
  forward = new Float64Array(71 * 36);
  backward = new Float64Array(71 * 36);
  allowWhite = new Uint8Array(71);
  barriers = new Uint8Array(71);
  blackRanges = new Int16Array(71);
  forced = new Uint32Array(6);

  solve(line: Line, grid: Uint8Array): number {
    const { cells, blocks } = line;
    const n = cells.length;
    const stride = n + 1;
    const k = blocks.length;
    const f = this.forward;
    const b = this.backward;
    const white = this.allowWhite;
    const barrier = this.barriers;
    f[0] = 1;
    for (let p = 0; p < n; p++) {
      const value = grid[cells[p]];
      white[p] = Number(value !== BLACK);
      barrier[p + 1] = barrier[p] + Number(value === WHITE);
      f[p + 1] = f[p] * white[p];
    }
    for (let j = 0; j < k; j++) {
      const base = j * stride;
      const next = base + stride;
      const size = blocks[j];
      f.fill(0, next, next + size);
      for (let end = size; end <= n; end++) {
        const start = end - size;
        let count = f[next + end - 1] * white[end - 1];
        if (barrier[end] === barrier[start]) {
          count += start === 0 ? f[base] : f[base + start - 1] * white[start - 1];
        }
        f[next + end] = count;
      }
    }
    const total = f[k * stride + n];
    if (total === 0) return 0;

    const last = k * stride;
    b[last + n] = 1;
    for (let p = n - 1; p >= 0; p--) b[last + p] = b[last + p + 1] * white[p];
    const ranges = this.blackRanges;
    ranges.fill(0, 0, stride);
    for (let j = k - 1; j >= 0; j--) {
      const base = j * stride;
      const next = base + stride;
      const size = blocks[j];
      b.fill(0, base + n - size + 1, base + stride);
      for (let start = n - size; start >= 0; start--) {
        const end = start + size;
        let count = b[base + start + 1] * white[start];
        if (barrier[end] === barrier[start]) {
          const suffix = end === n ? b[next + n] : b[next + end + 1] * white[end];
          count += suffix;
          if (suffix && (start === 0 ? f[base] : f[base + start - 1] * white[start - 1])) {
            ranges[start]++;
            ranges[end]--;
          }
        }
        b[base + start] = count;
      }
    }

    this.forced.fill(0);
    let covered = 0;
    for (let p = 0; p < n; p++) {
      covered += ranges[p];
      if (grid[cells[p]] !== OPEN) continue;
      const word = p >>> 5;
      const bit = 1 << (p & 31);
      if (!covered) {
        this.forced[word + 3] |= bit;
        continue;
      }
      let cut = p;
      for (; cut < last + stride; cut += stride) {
        if (f[cut] && b[cut + 1]) break;
      }
      if (cut >= last + stride) this.forced[word] |= bit;
    }
    return total;
  }
}

// Sum-product on one line. Input and output arrays are the messages in the
// two directions at a crossing. Known colors remain hard constraints.
class Beliefs {
  forward = new Float64Array(71 * 36);
  backward = new Float64Array(71 * 36);
  white = new Uint8Array(71);
  barriers = new Uint8Array(71);
  product = new Float64Array(71);
  inverse = new Float64Array(71);

  send(line: Line, grid: Uint8Array, incoming: Float64Array, outgoing: Float64Array, update: number, clip: number) {
    const { cells, blocks } = line;
    const n = cells.length;
    const stride = n + 1;
    const last = blocks.length * stride;
    const { forward: f, backward: b, white, barriers, product, inverse } = this;
    f[0] = product[0] = inverse[0] = 1;
    for (let p = 0; p < n; p++) {
      const cell = cells[p];
      const color = grid[cell];
      white[p] = Number(color !== BLACK);
      barriers[p + 1] = barriers[p] + Number(color === WHITE);
      product[p + 1] = product[p] * (color === OPEN ? Math.exp(incoming[cell]) : 1);
      inverse[p + 1] = 1 / product[p + 1];
      f[p + 1] = f[p] * white[p];
    }
    for (let j = 0, base = 0; base < last; j++, base += stride) {
      const size = blocks[j];
      const next = base + stride;
      f.fill(0, next, next + size);
      for (let end = size, start = 0; end <= n; end++, start++) {
        let weight = f[next + end - 1] * white[end - 1];
        if (barriers[start] === barriers[end]) {
          const prefix = start ? f[base + start - 1] * white[start - 1] : f[base];
          weight += prefix * product[end] * inverse[start];
        }
        f[next + end] = weight;
      }
    }

    b[last + n] = 1;
    for (let p = n - 1; p >= 0; p--) b[last + p] = b[last + p + 1] * white[p];
    for (let j = blocks.length - 1, next = last; j >= 0; j--, next -= stride) {
      const size = blocks[j];
      const base = next - stride;
      b.fill(0, base + n - size + 1, next);
      for (let start = n - size, end = n; start >= 0; start--, end--) {
        let weight = b[base + start + 1] * white[start];
        if (barriers[start] === barriers[end]) {
          const suffix = end < n ? b[next + end + 1] * white[end] : b[next + n];
          weight += suffix * product[end] * inverse[start];
        }
        b[base + start] = weight;
      }
    }

    const total = f[last + n];
    for (let p = 0; p < n; p++) {
      const cell = cells[p];
      if (grid[cell] !== OPEN) continue;
      let availableWhite = 0;
      for (let i = p; i < last + stride; i += stride) availableWhite += f[i] * b[i + 1];
      const pWhite = Math.min(1 - 1e-12, Math.max(1e-12, availableWhite / total));
      const logOdds = Math.log1p(-pWhite) - Math.log(pWhite) - incoming[cell];
      outgoing[cell] += update * (Math.max(-clip, Math.min(clip, logOdds)) - outgoing[cell]);
    }
  }
}

const CACHE_SIZE = 1 << 16;

class LineCache {
  keys = new Uint32Array(CACHE_SIZE * 7);
  masks = new Uint32Array(CACHE_SIZE * 6);
  counts = new Float64Array(CACHE_SIZE);

  slot(key: number, state: Uint32Array, start: number): number {
    let hash = key;
    for (let w = 0; w < 6; w++) hash = Math.imul(hash ^ state[start + w], 0x85ebca6b);
    return (hash ^ (hash >>> 16)) & (CACHE_SIZE - 1);
  }

  matches(slot: number, key: number, state: Uint32Array, start: number): boolean {
    const base = slot * 7;
    if (this.keys[base] !== key) return false;
    for (let w = 0; w < 6; w++) if (this.keys[base + 1 + w] !== state[start + w]) return false;
    return true;
  }

  save(slot: number, key: number, state: Uint32Array, start: number, count: number, forced: Uint32Array) {
    const base = slot * 7;
    this.keys[base] = key;
    for (let w = 0; w < 6; w++) this.keys[base + 1 + w] = state[start + w];
    this.counts[slot] = count;
    if (count) this.masks.set(forced, slot * 6);
  }
}

// A line implication is justified by the assignments that preceded it in
// that line. Resolve them backwards until the conflict has one literal at
// its highest decision level, which can be flipped after a backjump.
class Explanations {
  level: Uint16Array;
  reason: Int32Array;
  order: Uint16Array;
  seen: Uint8Array;
  watched: (number[] | undefined)[];
  clauses: Int32Array[] = [];
  cursor = 0;

  constructor(size: number) {
    this.level = new Uint16Array(size);
    this.reason = new Int32Array(size);
    this.order = new Uint16Array(size);
    this.seen = new Uint8Array(size);
    this.watched = Array(4 * size);
  }

  learn(clause: Int32Array): number {
    const index = this.clauses.length;
    this.clauses.push(clause);
    if (clause.length > 1) {
      (this.watched[clause[0]] ??= []).push(index);
      (this.watched[clause[1]] ??= []).push(index);
    }
    return -2 - index;
  }

  check(solver: Solver, limit: number): number {
    const { grid, trail } = solver;
    while (this.cursor < solver.size) {
      const cell = trail[this.cursor];
      const disproved = 4 * cell + 3 - grid[cell];
      const watch = this.watched[disproved];
      let cost = 4;
      if (watch) for (const index of watch) cost += this.clauses[index].length + 4;
      if (solver.work + cost > limit) return PAUSED;
      solver.work += cost;
      this.cursor++;
      if (!watch) continue;
      for (let i = 0; i < watch.length;) {
        const index = watch[i];
        const clause = this.clauses[index];
        const bad = clause[0] === disproved ? 0 : 1;
        const other = clause[1 - bad];
        const current = grid[other >>> 2];
        if (current === (other & 3)) {
          i++;
          continue;
        }
        let next = 2;
        for (; next < clause.length; next++) {
          const candidate = clause[next];
          if (grid[candidate >>> 2] !== 3 - (candidate & 3)) break;
        }
        if (next < clause.length) {
          const replacement = clause[next];
          clause[bad] = replacement;
          clause[next] = disproved;
          watch[i] = watch[watch.length - 1];
          watch.pop();
          (this.watched[replacement] ??= []).push(index);
        } else {
          if (current !== OPEN) {
            this.cursor--;
            solver.conflictLine = -2 - index;
            return DEAD;
          }
          solver.set(other >>> 2, other & 3, -2 - index);
          i++;
        }
      }
      if (solver.head < solver.tail) break;
    }
    return OPEN;
  }

  derive(solver: Solver, depth: number): [Int32Array, number] | undefined {
    const { level, reason, order, seen, clauses } = this;
    const { grid, lines, trail } = solver;
    const touched: number[] = [];
    const literals: number[] = [0];
    let target = 0;
    let second = 1;
    let unresolved = 0;
    const include = (cell: number) => {
      if (seen[cell] || !level[cell]) return;
      seen[cell] = 1;
      touched.push(cell);
      if (level[cell] === depth) unresolved++;
      else {
        literals.push(4 * cell + 3 - grid[cell]);
        if (level[cell] > target) {
          target = level[cell];
          second = literals.length - 1;
        }
      }
    };
    if (solver.conflictLine < 0) {
      const conflict = clauses[-2 - solver.conflictLine];
      solver.work += conflict.length;
      for (const literal of conflict) include(literal >>> 2);
    } else {
      const conflict = lines[solver.conflictLine].cells;
      solver.work += conflict.length;
      for (const cell of conflict) if (grid[cell]) include(cell);
    }
    const limit = solver.work + 360_000;
    let found = false;
    for (let index = solver.size - 1; index >= 0 && unresolved > 0 && solver.work < limit; index--) {
      const cell = trail[index];
      if (!seen[cell] || level[cell] !== depth) continue;
      if (--unresolved === 0) {
        literals[0] = 4 * cell + 3 - grid[cell];
        found = true;
        break;
      }
      const cause = reason[cell];
      if (cause >= 0) {
        const earlier = lines[cause].cells;
        solver.work += earlier.length;
        for (const dependency of earlier) {
          if (grid[dependency] && order[dependency] < index) include(dependency);
        }
      } else if (cause < -1) {
        const earlier = clauses[-2 - cause];
        solver.work += earlier.length;
        for (const literal of earlier) {
          const dependency = literal >>> 2;
          if (dependency !== cell) include(dependency);
        }
      } else break;
    }
    solver.work += touched.length + solver.size;
    for (const cell of touched) seen[cell] = 0;
    if (found) {
      if (second > 1) [literals[1], literals[second]] = [literals[second], literals[1]];
      return [Int32Array.from(literals), target];
    }
  }
}

class Solver {
  lines: Line[];
  grid: Uint8Array;
  rowWord: Uint16Array;
  colWord: Uint16Array;
  rowBit: Int32Array;
  colBit: Int32Array;
  states: Uint32Array;
  counts: Float64Array;
  trail: Int32Array;
  countLines: Uint16Array;
  oldCounts: Float64Array;
  firstTrial: Int32Array;
  consequences: Int32Array;
  pending: Uint8Array;
  queue: Uint16Array;
  head = 0;
  tail = 0;
  size = 0;
  countSize = 0;
  work = 0;
  stopAt = 0;
  evaluations = 0;
  hits = 0;
  nodes = 0;
  probes = 0;
  backtracks = 0;
  sweeps = 0;
  deepest = 0;
  restarts = 0;
  jumps = 0;
  level = 0;
  conflictLine = -1;
  explanations?: Explanations;
  rootOpen = 0;
  status = OPEN;
  dp = new LineDP();
  cache = new LineCache();
  beliefs = new Beliefs();
  acrossRow: Float64Array;
  acrossCol: Float64Array;
  search: Generator<void, number>;

  constructor(puzzle: Puzzle, side: number) {
    const { width, height, clues } = puzzle;
    const n = width * height;
    const keys = new Map<string, number>();
    this.lines = clues.map((blocks, line) => {
      const row = line < height;
      const length = row ? width : height;
      const cells = Int32Array.from({ length }, (_, p) => row ? line * width + p : p * width + line - height);
      const pattern = `${length}:${blocks.join(',')}`;
      if (!keys.has(pattern)) keys.set(pattern, keys.size + 1);
      return { cells, blocks, key: keys.get(pattern)!, cost: 3 * (length + 1) * (blocks.length + 1) };
    });
    this.grid = new Uint8Array(n);
    this.acrossRow = new Float64Array(n);
    this.acrossCol = new Float64Array(n);
    this.rowWord = new Uint16Array(n);
    this.colWord = new Uint16Array(n);
    this.rowBit = new Int32Array(n);
    this.colBit = new Int32Array(n);
    for (let y = 0, cell = 0; y < height; y++) {
      for (let x = 0; x < width; x++, cell++) {
        this.rowWord[cell] = 6 * y + (x >>> 5);
        this.colWord[cell] = 6 * (height + x) + (y >>> 5);
        this.rowBit[cell] = 1 << (x & 31);
        this.colBit[cell] = 1 << (y & 31);
      }
    }
    const lineCount = this.lines.length;
    this.states = new Uint32Array(6 * lineCount);
    this.counts = new Float64Array(lineCount);
    this.trail = new Int32Array(n);
    this.countLines = new Uint16Array(2 * n + lineCount);
    this.oldCounts = new Float64Array(this.countLines.length);
    this.firstTrial = new Int32Array(n);
    this.consequences = new Int32Array(n);
    this.pending = new Uint8Array(lineCount);
    this.queue = new Uint16Array(256);
    this.search = this.solve(width, height, side);
  }

  enqueue(line: number) {
    if (this.pending[line]) return;
    this.pending[line] = 1;
    this.queue[this.tail++ & 255] = line;
  }

  set(cell: number, color: number, origin = -1) {
    this.grid[cell] = color;
    const info = this.explanations;
    if (info) {
      info.level[cell] = this.level;
      info.reason[cell] = origin;
      info.order[cell] = this.size;
    }
    this.trail[this.size++] = cell;
    const offset = color === BLACK ? 0 : 3;
    const rowWord = this.rowWord[cell];
    const colWord = this.colWord[cell];
    this.states[rowWord + offset] |= this.rowBit[cell];
    this.states[colWord + offset] |= this.colBit[cell];
    const row = (rowWord / 6) | 0;
    const col = (colWord / 6) | 0;
    if (row !== origin) this.enqueue(row);
    if (col !== origin) this.enqueue(col);
  }

  restore(cells: number, counts: number) {
    if (this.explanations) this.explanations.cursor = Math.min(cells, this.explanations.cursor);
    this.work += 2 * (this.size - cells) + this.countSize - counts;
    while (this.size > cells) {
      const cell = this.trail[--this.size];
      const offset = this.grid[cell] === BLACK ? 0 : 3;
      this.states[this.rowWord[cell] + offset] ^= this.rowBit[cell];
      this.states[this.colWord[cell] + offset] ^= this.colBit[cell];
      this.grid[cell] = OPEN;
    }
    while (this.countSize > counts) {
      const index = --this.countSize;
      this.counts[this.countLines[index]] = this.oldCounts[index];
    }
    while (this.head < this.tail) this.pending[this.queue[this.head++ & 255]] = 0;
    this.head = this.tail = 0;
  }

  propagate(limit: number): number {
    const { cache, dp, states, counts } = this;
    while (this.head < this.tail || (this.explanations && this.explanations.cursor < this.size)) {
      if (this.head === this.tail) {
        const checked = this.explanations!.check(this, limit);
        if (checked !== OPEN) return checked;
        continue;
      }
      const index = this.queue[this.head & 255];
      const line = this.lines[index];
      const state = 6 * index;
      const slot = cache.slot(line.key, states, state);
      const hit = cache.matches(slot, line.key, states, state);
      const cost = 64 + 2 * line.cells.length + (hit ? 0 : line.cost);
      if (this.work + cost > limit) return PAUSED;
      this.work += cost;
      this.evaluations++;
      this.head++;
      this.pending[index] = 0;
      let count: number;
      let forced: Uint32Array;
      let base: number;
      if (hit) {
        this.hits++;
        count = cache.counts[slot];
        forced = cache.masks;
        base = slot * 6;
      } else {
        count = dp.solve(line, this.grid);
        forced = dp.forced;
        base = 0;
        cache.save(slot, line.key, states, state, count, forced);
      }
      if (count === 0) {
        this.conflictLine = index;
        return DEAD;
      }
      if (counts[index] !== count) {
        this.countLines[this.countSize] = index;
        this.oldCounts[this.countSize++] = counts[index];
        counts[index] = count;
      }
      for (let word = 0; word < 6; word++) {
        let bits = forced[base + word];
        while (bits) {
          const position = ((word % 3) << 5) + 31 - Math.clz32(bits & -bits);
          this.set(line.cells[position], word < 3 ? BLACK : WHITE, index);
          bits &= bits - 1;
        }
      }
    }
    this.head = this.tail = 0;
    return this.size === this.grid.length ? SOLVED : OPEN;
  }

  *settle(): Generator<void, number> {
    let result = this.propagate(this.stopAt);
    while (result === PAUSED) {
      yield;
      result = this.propagate(this.stopAt);
    }
    return result;
  }

  // Test each color in the same parent state. A completed branch can supply
  // common consequences, and only a proved contradiction eliminates a color.
  probe(cell: number, limit: number): [number, number] {
    const mark = this.size;
    const countMark = this.countSize;
    this.probes++;
    this.set(cell, BLACK);
    const black = this.propagate(limit);
    if (black === SOLVED) return [SOLVED, 0];
    const blackGain = this.size - mark;
    if (black === OPEN) {
      for (let i = 0; i < blackGain; i++) {
        const c = this.trail[mark + i];
        this.firstTrial[i] = 4 * c + this.grid[c];
      }
    }
    this.restore(mark, countMark);
    this.set(cell, WHITE);
    const white = this.propagate(limit);
    if (white === SOLVED) return [SOLVED, 0];
    const whiteGain = this.size - mark;
    let common = 0;
    if (black === OPEN && white === OPEN) {
      this.work += blackGain;
      for (let i = 0; i < blackGain; i++) {
        const code = this.firstTrial[i];
        if (this.grid[code >>> 2] === (code & 3)) this.consequences[common++] = code;
      }
    }
    this.restore(mark, countMark);
    if (black === DEAD && white === DEAD) return [DEAD, 0];
    if (black === DEAD || white === DEAD) {
      this.set(cell, black === DEAD ? WHITE : BLACK);
      return [PROGRESS, 0];
    }
    if (common) {
      for (let i = 0; i < common; i++) {
        const code = this.consequences[i];
        this.set(code >>> 2, code & 3);
      }
      return [PROGRESS, 0];
    }
    if (black !== OPEN || white !== OPEN) return [OPEN, 0];
    return [OPEN, 100 * Math.min(blackGain, whiteGain) + Math.max(blackGain, whiteGain)];
  }

  rank(cell: number, width: number, height: number): number {
    const row = this.counts[(cell / width) | 0];
    const col = this.counts[height + cell % width];
    return Math.min(row, col) * Math.pow(Math.max(row, col), 0.25);
  }

  choose(width: number, height: number): number {
    let bestLine = -1;
    let least = Infinity;
    for (let i = 0; i < this.counts.length; i++) {
      const count = this.counts[i];
      if (count > 1 && count < least) {
        least = count;
        bestLine = i;
      }
    }
    let bestCell = -1;
    let score = Infinity;
    for (const cell of this.lines[bestLine].cells) {
      if (this.grid[cell] !== OPEN) continue;
      const cross = bestLine < height ? height + cell % width : (cell / width) | 0;
      if (this.counts[cross] < score) {
        score = this.counts[cross];
        bestCell = cell;
      }
    }
    return bestCell;
  }

  resetBeliefs() {
    const mode = this.restarts;
    this.work += 8 * this.grid.length;
    // Give the alternate schedules a stable, cell-index-dependent offset.
    for (let cell = 0; cell < this.grid.length; cell++) {
      const indexMix = Math.imul(mode * 4_917 + cell + 1, 0x9e3779b1);
      const phase = Math.imul(indexMix ^ (indexMix >>> 16), 0x85ebca6b);
      this.acrossRow[cell] = (phase & 255) / 640 - 0.2;
      this.acrossCol[cell] = ((phase >>> 16) & 255) / 640 - 0.2;
    }
  }

  *infer(height: number, sweeps: number): Generator<void, void> {
    const reverse = (this.restarts & 1) === 1;
    const update = [0.55, 0.4, 0.65][this.restarts % 3];
    const clip = [5, 3, 4, 2.5, 5, 3.5][this.restarts % 6];
    for (let sweep = 0; sweep < sweeps; sweep++) {
      for (let order = 0; order < this.lines.length; order++) {
        const i = reverse ? this.lines.length - order - 1 : order;
        if (this.counts[i] < 2) continue;
        const line = this.lines[i];
        const cost = 2 * line.cost + 12 * line.cells.length;
        while (this.work + cost > this.stopAt) yield;
        this.work += cost;
        if (i < height) this.beliefs.send(line, this.grid, this.acrossCol, this.acrossRow, update, clip);
        else this.beliefs.send(line, this.grid, this.acrossRow, this.acrossCol, update, clip);
      }
      this.sweeps++;
    }
  }

  mostCertain(width: number, height: number): number {
    const capacity = 8;
    const cells: number[] = [];
    const confidences: number[] = [];
    this.work += 4 * this.grid.length;
    for (let cell = 0; cell < this.grid.length; cell++) {
      if (this.grid[cell] !== OPEN) continue;
      const value = Math.abs(this.acrossRow[cell] + this.acrossCol[cell]);
      const confidence = Number.isFinite(value) ? value : 0;
      // Equal confidence keeps the earlier (smaller) cell number first.
      this.work += 2;
      if (cells.length === capacity && confidence <= confidences[capacity - 1]) continue;
      let pos = Math.min(cells.length, capacity - 1);
      while (pos > 0) {
        this.work += 2;
        if (confidence <= confidences[pos - 1]) break;
        this.work += 2;
        cells[pos] = cells[pos - 1];
        confidences[pos] = confidences[pos - 1];
        pos--;
      }
      this.work += 2;
      cells[pos] = cell;
      confidences[pos] = confidence;
    }
    let best = -1;
    let score = Infinity;
    for (const cell of cells) {
      this.work += 8;
      const value = this.rank(cell, width, height);
      const rank = Number.isFinite(value) ? value : Infinity;
      // Iteration order supplies confidence, then cell-number tie breaks.
      if (best < 0 || rank < score) {
        score = rank;
        best = cell;
      }
    }
    return best;
  }

  *solve(width: number, height: number, side: number): Generator<void, number> {
    for (let i = 0; i < this.lines.length; i++) this.enqueue(i);
    let result = yield* this.settle();
    if (result !== OPEN) return result;
    this.rootOpen = this.grid.length - this.size;

    const rootBudget = side <= 30 ? 1_000_000 : side <= 50 ? 3_500_000 : 4_500_000;
    const rootLimit = this.work + rootBudget;
    const order: { cell: number; score: number }[] = [];
    for (let cell = 0; cell < this.grid.length; cell++) {
      if (this.grid[cell] === OPEN) order.push({ cell, score: this.rank(cell, width, height) });
    }
    order.sort((a, b) => a.score - b.score || a.cell - b.cell);
    this.work += this.grid.length + 14 * order.length;
    const rounds = Math.min(order.length, side <= 30 ? order.length : side <= 50 ? 64 : 32);
    let pivot = -1;
    let impact = 0;
    for (let i = 0; i < rounds && this.work < rootLimit; i++) {
      const cell = order[i].cell;
      if (this.grid[cell] !== OPEN) continue;
      if (this.stopAt - this.work < 16_000) yield;
      const [status, gain] = this.probe(cell, Math.min(this.stopAt - 12_000, rootLimit, this.work + rootBudget / 12));
      if (status === SOLVED || status === DEAD) return status;
      if (status === PROGRESS) {
        result = yield* this.settle();
        if (result !== OPEN) return result;
        pivot = -1;
        impact = 0;
      } else if (gain > impact) {
        pivot = cell;
        impact = gain;
      }
    }

    const useBeliefs = side > 30;
    const cells = new Int32Array(this.grid.length);
    const colors = new Uint8Array(this.grid.length);
    const marks = new Int32Array(this.grid.length);
    const countMarks = new Int32Array(this.grid.length);
    let rootMark = this.size;
    let rootCountMark = this.countSize;
    let depth = 0;
    let fresh = 0;
    let conflicts = 0;
    for (;;) {
      if (this.stopAt - this.work < MIN_SLICE) yield;
      if (result === DEAD) {
        this.backtracks++;
        if (++conflicts % 8 === 0) fresh = 0;
        if (!depth) return DEAD;
        const forget = (this.explanations?.clauses.length ?? 0) >= 2048;
        if (useBeliefs && (conflicts >= 24 + 64 * this.restarts || forget)) {
          this.restore(rootMark, rootCountMark);
          this.restarts++;
          if (!this.explanations || forget) {
            this.explanations = new Explanations(this.grid.length);
            this.explanations.cursor = rootMark;
          }
          this.level = 0;
          this.resetBeliefs();
          depth = fresh = conflicts = 0;
          result = OPEN;
          continue;
        }
        const info = this.explanations;
        if (info) {
          const jump = info.derive(this, depth);
          if (jump) {
            const [clause, target] = jump;
            this.restore(marks[target], countMarks[target]);
            depth = this.level = target;
            const cause = info.learn(clause);
            this.set(clause[0] >>> 2, clause[0] & 3, cause);
            this.jumps++;
            result = yield* this.settle();
            if (result === SOLVED) return result;
            continue;
          }
        }
        while (depth > 0) {
          const index = depth - 1;
          this.restore(marks[index], countMarks[index]);
          if (cells[index] >= 0) {
            const cell = cells[index];
            cells[index] = ~cell;
            this.level = depth;
            this.set(cell, 3 - colors[index]);
            break;
          }
          depth--;
        }
        if (!depth) return DEAD;
      } else {
        if (!depth) {
          rootMark = this.size;
          rootCountMark = this.countSize;
        }
        if (useBeliefs && fresh === 0) {
          yield* this.infer(height, depth === 0 ? 12 : 3);
          fresh = [6, 6, 6, 8, 12, 6][this.restarts % 6];
          if (this.stopAt - this.work < MIN_SLICE) yield;
        }
        if (useBeliefs) fresh--;
        this.nodes++;
        this.work += width + height + this.lines.length;
        const cell = useBeliefs ? this.mostCertain(width, height) : pivot >= 0 ? pivot : this.choose(width, height);
        const color = useBeliefs && this.acrossRow[cell] + this.acrossCol[cell] < 0 ? WHITE : BLACK;
        pivot = -1;
        if (!this.explanations && this.nodes <= 24 && (depth & 3) === 0) {
          const [status] = this.probe(cell, Math.min(this.stopAt - 12_000, this.work + 36_000));
          if (status === SOLVED) return status;
          if (status === DEAD || status === PROGRESS) {
            result = status === DEAD ? DEAD : yield* this.settle();
            if (result === SOLVED) return result;
            continue;
          }
        }
        marks[depth] = this.size;
        countMarks[depth] = this.countSize;
        colors[depth] = color;
        cells[depth++] = cell;
        this.level = depth;
        this.deepest = Math.max(this.deepest, depth);
        this.set(cell, color);
      }
      result = yield* this.settle();
      if (result === SOLVED) return result;
    }
  }

  advance(quota: number) {
    if (quota < MIN_SLICE || this.status !== OPEN) return;
    this.stopAt = this.work + quota;
    const next = this.search.next();
    if (next.done) this.status = next.value;
  }
}

function verify(puzzle: Puzzle, grid: Uint8Array): boolean {
  if (grid.includes(OPEN)) return false;
  const { width, height, clues } = puzzle;
  for (let line = 0; line < clues.length; line++) {
    const row = line < height;
    const length = row ? width : height;
    let cell = row ? width * line : line - height;
    const step = row ? 1 : width;
    const expected = clues[line];
    let run = 0;
    let block = 0;
    for (let p = 0; p <= length; p++, cell += step) {
      if (p < length && grid[cell] === BLACK) run++;
      else if (run) {
        if (expected[block++] !== run) return false;
        run = 0;
      }
    }
    if (block !== expected.length) return false;
  }
  return true;
}

function answer(puzzle: Puzzle, grid: Uint8Array): string {
  let text = '';
  for (let y = 0; y < puzzle.height; y++) {
    for (let x = 0; x < puzzle.width; x++) text += grid[y * puzzle.width + x] === BLACK ? '#' : '.';
    text += '\n';
  }
  return text;
}

function main() {
  const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const entries = Array.from({ length: 10 }, (_, number) => {
    const id = `i${String(number + 1).padStart(3, '0')}`;
    const puzzle = readPuzzle(readFileSync(join(input, id, 'puzzle.txt'), 'utf8'));
    const directory = join(output, id);
    mkdirSync(directory, { recursive: true });
    const path = join(directory, 'solution.txt');
    writeFileSync(path, ('.'.repeat(puzzle.width) + '\n').repeat(puzzle.height));
    const side = Math.max(puzzle.width, puzzle.height);
    return { id, puzzle, path, side, solver: undefined as Solver | undefined };
  });

  let remaining = TOTAL_WORK;
  const run = (entry: typeof entries[number], quota: number, round: number) => {
    const solver = entry.solver ??= new Solver(entry.puzzle, entry.side);
    const before = solver.work;
    solver.advance(Math.min(remaining, quota));
    remaining -= solver.work - before;
    if (solver.status === SOLVED && verify(entry.puzzle, solver.grid)) {
      writeFileSync(entry.path, answer(entry.puzzle, solver.grid));
    } else if (solver.status === SOLVED) throw new Error(`Invalid completed board for ${entry.id}`);
    console.log(entry.id, round, solver.status, solver.work, solver.evaluations, solver.hits, solver.nodes, solver.probes, solver.rootOpen, solver.sweeps, solver.backtracks, solver.deepest, solver.restarts, solver.jumps);
  };
  for (const entry of entries) {
    const quota = entry.side <= 30 ? 4_000_000 : entry.side <= 50 ? 85_000_000 : 230_000_000;
    run(entry, quota, 0);
  }
  for (let round = 1; remaining >= MIN_SLICE; round++) {
    let unsolved = entries.filter(entry => entry.solver?.status === OPEN);
    if (round >= 2) {
      const focused = unsolved.find(entry => entry.solver!.work < TOTAL_WORK / 2);
      if (focused) unsolved = [focused];
    }
    if (!unsolved.length) break;
    for (const entry of unsolved) {
      if (remaining < MIN_SLICE) break;
      run(entry, 40_000_000, round);
    }
  }
}

main();
