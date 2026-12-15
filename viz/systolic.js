// JavaScript port of systolic/array.py + systolic/driver.py.
// runMatmul() returns exactly the same trace as the Python run_matmul(),
// so the visualizer can run the simulation itself or replay a trace.json
// exported from Python.  tests/test_js_matches_python.py checks both agree.
(function (root) {
  "use strict";

  const A_LOOKAHEAD = 8;

  function makeToken(value, tile, m, last) { return { value, tile, m, last: !!last }; }

  function newPE() {
    return { bank: [null, null], bank_tile: [null, null], bank_free: [true, true],
      w_shift: null, w_shift_tile: null, latched: false, act: null, psum: null, used_bank: null, macs: 0 };
  }
  function copyPE(o) {
    const p = newPE();
    p.bank = o.bank.slice(); p.bank_tile = o.bank_tile.slice(); p.bank_free = o.bank_free.slice();
    p.w_shift = o.w_shift; p.w_shift_tile = o.w_shift_tile; p.latched = o.latched; p.macs = o.macs;
    return p;
  }

  class SystolicArray {
    constructor(rows, cols) {
      if (rows < 1 || cols < 1) throw new Error("array must be at least 1x1");
      this.rows = rows; this.cols = cols; this.reset();
    }
    reset() {
      const R = this.rows, C = this.cols;
      this.cycle = 0;
      this.pes = Array.from({ length: R }, () => Array.from({ length: C }, newPE));
      this.delay = Array.from({ length: R }, (_, k) => new Array(k).fill(null));
      this.chainTile = null; this.chainCount = 0;
      this.leftIn = new Array(R).fill(null); this.topW = null; this.bottomOut = new Array(C).fill(null);
    }
    chainComplete() { return this.chainTile !== null && this.chainCount === this.rows; }
    chainFree() {
      if (this.chainTile === null) return true;
      return this.chainComplete() && this.pes.every(r => r.every(pe => pe.latched));
    }
    tileReadyAtOrigin(tile) { return this.pes[0][0].bank_tile[tile % 2] === tile; }

    step(aRow, wRow, wTile) {
      const R = this.rows, C = this.cols;
      if (wRow != null) {
        if (this.chainTile !== wTile) {
          if (!this.chainFree()) throw new Error("HazardError: new weights pushed before the previous tile was latched");
          this.chainTile = wTile; this.chainCount = 0;
        } else if (this.chainCount >= R) throw new Error("HazardError: pushed more than R weight rows for one tile");
      }
      const leftIn = [], newDelay = [];
      for (let k = 0; k < R; k++) {
        const incoming = aRow == null ? null : aRow[k];
        if (k === 0) { leftIn.push(incoming); newDelay.push([]); }
        else { const line = this.delay[k]; leftIn.push(line[0]); newDelay.push(line.slice(1).concat([incoming])); }
      }
      const old = this.pes;
      const nw = old.map(row => row.map(copyPE));
      const complete = this.chainComplete();
      for (let k = 0; k < R; k++) for (let n = 0; n < C; n++) {
        const o = old[k][n], p = nw[k][n];
        const a = n === 0 ? leftIn[k] : old[k][n - 1].act;
        p.act = a; p.psum = null; p.used_bank = null;
        if (a !== null) {
          const b = a.tile % 2;
          if (o.bank_tile[b] !== a.tile) throw new Error(`HazardError: cycle ${this.cycle}: tile ${a.tile} reached PE(${k},${n}) before its weight was latched`);
          const above = k === 0 ? null : old[k - 1][n].psum;
          if (above !== null && (above.tile !== a.tile || above.m !== a.m)) throw new Error(`HazardError: cycle ${this.cycle}: misaligned partial sum at PE(${k},${n})`);
          const base = above !== null ? above.value : 0;
          p.psum = makeToken(base + a.value * o.bank[b], a.tile, a.m, false);
          p.used_bank = b; p.macs += 1;
          if (a.last) p.bank_free[b] = true;
        }
        if (complete && !o.latched && o.w_shift_tile !== null) {
          const b = o.w_shift_tile % 2;
          if (o.bank_free[b]) {
            p.bank[b] = o.w_shift; p.bank_tile[b] = o.w_shift_tile; p.bank_free[b] = false; p.latched = true;
          }
        }
        if (wRow != null) {
          p.w_shift = k === 0 ? wRow[n] : old[k - 1][n].w_shift;
          p.w_shift_tile = k === 0 ? wTile : old[k - 1][n].w_shift_tile;
          p.latched = false;
        }
      }
      const bottomOut = [];
      for (let n = 0; n < C; n++) bottomOut.push(old[R - 1][n].psum);
      this.pes = nw; this.delay = newDelay;
      if (wRow != null) this.chainCount += 1;
      this.leftIn = leftIn; this.topW = wRow != null ? wRow.slice() : null; this.bottomOut = bottomOut;
      this.cycle += 1;
      return bottomOut;
    }

    snapshot() {
      const t = x => x === null ? null : [x.value, x.tile, x.m];
      return {
        left_in: this.leftIn.map(t), top_w: this.topW, bottom_out: this.bottomOut.map(t),
        delay: this.delay.map(line => line.map(t)),
        pes: this.pes.map(row => row.map(pe => ({
          bank: pe.bank.slice(), bank_tile: pe.bank_tile.slice(),
          w_shift: pe.w_shift, w_shift_tile: pe.w_shift_tile, latched: pe.latched,
          act: t(pe.act), psum: t(pe.psum), used_bank: pe.used_bank,
        }))),
      };
    }
    totalMacs() { let s = 0; for (const r of this.pes) for (const pe of r) s += pe.macs; return s; }
  }

  function planTiles(K, N, rows, cols) {
    const tiles = [];
    for (let nb = 0, n0 = 0; n0 < N; nb++, n0 += cols)
      for (let kb = 0, k0 = 0; k0 < K; kb++, k0 += rows)
        tiles.push({ id: tiles.length, kb, nb, k0, k1: Math.min(k0 + rows, K), n0, n1: Math.min(n0 + cols, N) });
    return tiles;
  }

  function runMatmul(A, W, rows, cols, overlap = true, maxCycles = 100000) {
    const M = A.length, K = W.length, N = K ? W[0].length : 0;
    if (M && A[0].length !== K) throw new Error(`A has ${A[0].length} columns but W has ${K} rows`);
    const sa = new SystolicArray(rows, cols);
    const tiles = M ? planTiles(K, N, rows, cols) : [];
    const T = tiles.length;

    const weightRows = t => {
      const tl = tiles[t], out = [];
      for (let r = rows - 1; r >= 0; r--) {
        const k = tl.k0 + r, row = [];
        for (let n = 0; n < cols; n++) row.push(k < tl.k1 && tl.n0 + n < tl.n1 ? W[k][tl.n0 + n] : 0);
        out.push(row);
      }
      return out;
    };
    const aRow = (t, m) => {
      const tl = tiles[t], out = [];
      for (let k = 0; k < rows; k++) out.push(makeToken(tl.k0 + k < tl.k1 ? A[m][tl.k0 + k] : 0, t, m, m === M - 1));
      return out;
    };

    const Cm = Array.from({ length: M }, () => new Array(N).fill(0));
    const accCount = Array.from({ length: M }, () => new Array(N).fill(0));
    const outputsLeft = tiles.map(() => M * cols);
    let wNext = 0, wPushed = 0, aTile = 0, aM = 0;
    const trace = { rows, cols, A: A.map(r => r.slice()), W: W.map(r => r.slice()), overlap, tiles, cycles: [] };

    while (outputsLeft.some(x => x)) {
      if (sa.cycle >= maxCycles) throw new Error("simulation did not finish");
      let wRow = null, wTile = null;
      if (wNext < T) {
        if (wPushed === 0) {
          let mayStart = sa.chainFree();
          if (!overlap && wNext > 0) mayStart = mayStart && outputsLeft[wNext - 1] === 0;
          if (mayStart) wTile = wNext;
        } else wTile = wNext;
        if (wTile !== null) wRow = weightRows(wTile)[wPushed];
      }
      let issue = null;
      if (aTile < T && sa.tileReadyAtOrigin(aTile)) issue = [aTile, aM];
      let wPending = null;
      if (wNext < T) wPending = { tile: wNext, rows: weightRows(wNext).slice(wPushed + (wRow !== null ? 1 : 0)) };

      const out = sa.step(issue ? aRow(issue[0], issue[1]) : null, wRow, wTile);

      if (wRow !== null) { wPushed += 1; if (wPushed === rows) { wNext += 1; wPushed = 0; } }
      if (issue) { aM += 1; if (aM === M) { aTile += 1; aM = 0; } }
      const done = [];
      out.forEach((tok, n) => {
        if (tok === null) return;
        const tl = tiles[tok.tile];
        outputsLeft[tok.tile] -= 1;
        const col = tl.n0 + n;
        if (col < tl.n1) { Cm[tok.m][col] += tok.value; accCount[tok.m][col] += 1; done.push([tok.m, col]); }
      });

      const snap = sa.snapshot();
      const pendA = [];
      for (let t = aTile, m = aM; t < T && pendA.length < A_LOOKAHEAD;) {
        pendA.push([aRow(t, m).map(v => v.value), t, m]);
        m += 1; if (m === M) { t += 1; m = 0; }
      }
      Object.assign(snap, {
        cycle: sa.cycle - 1, w_tile: wTile, issue: issue ? issue.slice() : null,
        w_pending: wPending, a_pending: pendA, acc_written: done,
        C: Cm.map(r => r.slice()), acc_count: accCount.map(r => r.slice()), macs: sa.totalMacs(),
      });
      trace.cycles.push(snap);
    }
    return { C: Cm, cycles: sa.cycle, macs: sa.totalMacs(),
      utilization: sa.cycle ? sa.totalMacs() / (rows * cols * sa.cycle) : 0, tiles, trace };
  }

  const api = { SystolicArray, planTiles, runMatmul };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Systolic = api;
})(typeof self !== "undefined" ? self : this);
