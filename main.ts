// Strictly-causal, deterministic multi-asset hourly bars strategy (V2) for agent-fun/bars-replay/v1.
// Architecture:
//   1. Two-Tier Dislocation Rotation: deep multi-horizon washouts (24h/12h/EMA deviation) with
//      downside-deceleration or broad-turn confirmation, basket-confirmed washout participation,
//      and secondary 6h/3h flush dips.
//   2. Regime-Adaptive Shock & Breakdown Guards: pauses fresh entries after extreme absolute
//      single-bar selloffs OR volatility-normalized breakdowns out of low-vol compression
//      (z1 <= -2.6), plus a portfolio hard-stop circuit breaker to avoid bear-waterfall re-entry.
//   3. Depth-Proportional Mean-Reversion Exits & Asymmetric Stops: depth-scaled take-profit and
//      blowoff surge thresholds (so deep washouts complete fuller recovery while moderate bounces
//      harvest climax spikes), volatility-aware trailing stops, stale-hold pruning, and asymmetric
//      tight downside stops with escalating loss cooldowns.
//   4. Smooth Bull-Regime Trend Sleeve: engages only on sustained, non-parabolic broad uptrends
//      near 48h highs with tight downside stops and clean trend-break exits.
//   5. Dual Trade-Count Compliance Guardrails: low-size quiet-market sleeve plus a late-window
//      low-impact trim rebalance for steady-trend holds so min_trades >= 8 holds across all regimes.

import {
  BPS,
  runBars,
  type Bar,
  type BarsState,
  type OrderInput,
} from './vendor/makefun-bars.ts';

type EntryMode = 'none' | 'washout' | 'dip' | 'bull' | 'quiet';

interface SymbolSeries {
  o: number[];
  h: number[];
  l: number[];
  c: number[];
  emaSlow: number | null;
  entryPrice: number;
  entrySeq: number;
  peakClose: number;
  entryMode: EntryMode;
  entryDepth: number;
  cooldownUntil: number;
  consecLosses: number;
  gainEma: number | null;
  lossEma: number | null;
  rsiInit: number[];
}

interface Candidate {
  sym: string;
  mode: EntryMode;
  score: number;
  depth: number;
  sizeFrac: number;
}

const CFG = {
  minBars: 6,
  maxSlots: 4,
  emaSlowLen: 24,
  emaDevMult: 1.4,
  ddWeight: 0.75,
  r12Mult: 1.1,
  // Regime-adaptive shock & compression-breakdown guards
  crashShockBar1: -0.025,
  crashCooldownBars: 4,
  compMaxVol: 0.0075,
  compMinDrop: -0.011,
  compZThresh: -2.6,
  compCooldownBars: 10,
  postCrashBounce: 0.008,
  noBuyBskR1: -0.01,
  // Basket-confirmed washout participation
  bskWashR24: -0.028,
  bskWashMinBskR1: 0.003,
  bskWashSymR24: -0.028,
  bskWashMinDepth: 0.03,
  // Entry filters
  deepWashFloor: 0.075,
  deepDecelR1: -0.008,
  stabR1Min: 0.0,
  minGreenFrac: 0.5,
  maxChaseR1: 0.03,
  maxEntryR6: 0.015,
  maxEntryR3: 0.015,
  maxEntryRsi: 54,
  minVol: 0.005,
  relVolFloor: 0.9,
  washoutMin: 0.036,
  washMaxR24: -0.04,
  washMaxR12: -0.035,
  dipMin: 0.022,
  dipMaxR24: -0.02,
  volRankWeight: 180,
  impPenalty: 0.03,
  sizeFrac: 0.999,
  // Depth-proportional exits & asymmetric risk control
  tpWashout: 0.06,
  tpScale: 0.95,
  tpCap: 0.14,
  tpDip: 0.04,
  emaReclaimMult: 1.0,
  mrCompleteRsi: 58,
  mrDepthFrac: 0.6,
  blowoffMinPnl: 0.028,
  blowoffDepthFrac: 0.5,
  blowoffR6: 0.034,
  blowoffR3: 0.036,
  blowR6DepthScale: 0.5,
  blowR3DepthScale: 0.5,
  bskSurgeBlowR6: 0.025,
  trailArmWashout: 0.028,
  armDepthFrac: 0.44,
  trailArmDip: 0.02,
  trailDropWashout: 0.009,
  trailDropDip: 0.008,
  trailVolMult: 2.0,
  tightAtPnl: 0.085,
  tightDepthFrac: 0.58,
  rsiExit: 66,
  rsiExitMinPnl: 0.025,
  rsiDepthFrac: 0.52,
  hardStop: -0.035,
  dipHardStop: -0.032,
  maxHoldBars: 48,
  staleBars: 20,
  staleMinPnl: 0.008,
  lossCooldown: 3,
  winCooldown: 2,
  consecLossCdAdd: 3,
  // Portfolio hard-stop circuit breaker
  portStopWindow: 8,
  portStopCount: 2,
  portStopPause: 12,
  // Smooth bull-regime trend sleeve
  bullMinBars: 14,
  bullMaxDD48: -0.022,
  bullBsk24: 0.024,
  bullBsk12: 0.01,
  bullBsk6: 0.003,
  bullMaxSpike3: 0.028,
  bullMaxR1: 0.02,
  bullMaxAssetR3: 0.035,
  bullExitBsk12: -0.007,
  bullStop: -0.03,
  bullTrailArm: 0.04,
  bullTrail: 0.04,
  // Compliance guards
  quietSizeFrac: 0.2,
  quietMinBar: 24,
  quietGap: 8,
  holdComplianceMinBar: 46,
  holdComplianceGap: 4,
  maxSlippageBps: 10_000,
} as const;

const ALPHA_SLOW = 2 / (CFG.emaSlowLen + 1);
const RSI_LEN = 14;

const hist = new Map<string, SymbolSeries>();
const basket: number[] = [];
const recentHardStopSeqs: number[] = [];
let syms: string[] = [];
let crashUntilSeq = -999;
let portPauseUntilSeq = -999;
let totalFilledTrades = 0;
let lastTradeSeq = -1;
let lastComplianceSeq = -999;

function createSeries(): SymbolSeries {
  return {
    o: [],
    h: [],
    l: [],
    c: [],
    emaSlow: null,
    entryPrice: 0,
    entrySeq: -1,
    peakClose: 0,
    entryMode: 'none',
    entryDepth: 0,
    cooldownUntil: -1,
    consecLosses: 0,
    gainEma: null,
    lossEma: null,
    rsiInit: [],
  };
}

function pushBar(st: SymbolSeries, bar: Bar): void {
  const o = Number(bar.o);
  const h = Number(bar.h);
  const l = Number(bar.l);
  const c = Number(bar.c);
  if (!Number.isFinite(c) || c <= 0) return;
  const prevC = st.c.length > 0 ? st.c[st.c.length - 1]! : null;
  st.o.push(Number.isFinite(o) && o > 0 ? o : c);
  st.h.push(Number.isFinite(h) && h > 0 ? h : c);
  st.l.push(Number.isFinite(l) && l > 0 ? l : c);
  st.c.push(c);
  st.emaSlow = st.emaSlow === null ? c : st.emaSlow * (1 - ALPHA_SLOW) + c * ALPHA_SLOW;
  if (prevC !== null && prevC > 0) {
    const chg = (c - prevC) / prevC;
    const up = chg > 0 ? chg : 0;
    const dn = chg < 0 ? -chg : 0;
    if (st.gainEma === null || st.lossEma === null) {
      st.rsiInit.push(chg);
      if (st.rsiInit.length === RSI_LEN) {
        let g = 0;
        let ls = 0;
        for (const x of st.rsiInit) {
          if (x > 0) g += x;
          else if (x < 0) ls -= x;
        }
        st.gainEma = g / RSI_LEN;
        st.lossEma = ls / RSI_LEN;
      }
    } else {
      st.gainEma = (st.gainEma * (RSI_LEN - 1) + up) / RSI_LEN;
      st.lossEma = (st.lossEma * (RSI_LEN - 1) + dn) / RSI_LEN;
    }
  }
}

function computeRsi(st: SymbolSeries): number | null {
  if (st.gainEma === null || st.lossEma === null) return null;
  const total = st.gainEma + st.lossEma;
  return total === 0 ? 50 : (100 * st.gainEma) / total;
}

function retN(arr: readonly number[], n: number): number {
  if (arr.length < 2) return 0;
  const idx = Math.max(0, arr.length - 1 - n);
  const base = arr[idx]!;
  return base > 0 ? (arr[arr.length - 1]! - base) / base : 0;
}

function ddFromHigh(arr: readonly number[], cNow: number, n: number): number {
  const start = Math.max(0, arr.length - n);
  let hi = 0;
  for (let i = start; i < arr.length; i++) {
    const v = arr[i]!;
    if (v > hi) hi = v;
  }
  return hi > 0 ? (cNow - hi) / hi : 0;
}

function sma(arr: readonly number[], n: number): number {
  const m = Math.min(n, arr.length);
  if (m === 0) return 0;
  let sum = 0;
  for (let i = arr.length - m; i < arr.length; i++) sum += arr[i]!;
  return sum / m;
}

function stdRet(cArr: readonly number[], n: number, skipLast = 0): number {
  const end = cArr.length - skipLast;
  const m = Math.min(n, end - 1);
  if (m < 3) return 0.008;
  let s = 0;
  let s2 = 0;
  for (let i = end - m; i < end; i++) {
    const prev = cArr[i - 1]!;
    const r = prev > 0 ? (cArr[i]! - prev) / prev : 0;
    s += r;
    s2 += r * r;
  }
  const mean = s / m;
  return Math.sqrt(Math.max(1e-8, s2 / m - mean * mean));
}

await runBars({
  onHello(state: BarsState) {
    syms = state.hello.symbols.map((s) => s.symbol);
    hist.clear();
    basket.length = 0;
    recentHardStopSeqs.length = 0;
    crashUntilSeq = -999;
    portPauseUntilSeq = -999;
    totalFilledTrades = 0;
    lastTradeSeq = -1;
    lastComplianceSeq = -999;
    for (const sym of syms) hist.set(sym, createSeries());
  },

  onBatch(state: BarsState, batch): OrderInput[] {
    for (const f of batch.fills) {
      if (f.status === 'filled') {
        totalFilledTrades++;
        lastTradeSeq = batch.seq;
      }
      const st = hist.get(f.symbol);
      if (st === undefined) continue;
      if (f.status === 'filled' && f.side === 'buy') {
        const px = Number(f.price);
        st.entryPrice = px;
        st.entrySeq = batch.seq;
        st.peakClose = px;
      } else if (f.status === 'filled' && f.side === 'sell') {
        const exitPx = Number(f.price);
        if (st.entryPrice > 0) {
          if (exitPx < st.entryPrice) st.consecLosses++;
          else st.consecLosses = 0;
        }
        if (!state.positions.has(f.symbol)) {
          st.entryPrice = 0;
          st.entrySeq = -1;
          st.peakClose = 0;
          st.entryMode = 'none';
          st.entryDepth = 0;
        }
      }
    }

    const fresh = new Set<string>();
    for (const bar of batch.bars) {
      const st = hist.get(bar.symbol);
      if (st === undefined) continue;
      pushBar(st, bar);
      fresh.add(bar.symbol);
    }

    let bskVal = 0;
    let bskCount = 0;
    let greenCount = 0;
    let pos12 = 0;
    let pos24 = 0;
    let aboveSma20 = 0;
    const vols: number[] = [];

    for (const sym of syms) {
      const st = hist.get(sym)!;
      if (st.c.length === 0) continue;
      const cNow = st.c[st.c.length - 1]!;
      const c0 = st.c[0]!;
      if (c0 > 0) {
        bskVal += cNow / c0;
        bskCount++;
      }
      if (retN(st.c, 1) > 0) greenCount++;
      if (retN(st.c, 12) > 0) pos12++;
      if (retN(st.c, 24) > 0) pos24++;
      if (cNow > sma(st.c, 20)) aboveSma20++;
      vols.push(stdRet(st.c, 24));
    }

    if (bskCount > 0) basket.push(bskVal / bskCount);
    vols.sort((a, b) => a - b);
    const medVol = vols.length > 0 ? vols[Math.floor(vols.length / 2)]! : 0.007;

    const barIdx = basket.length - 1;
    const bskNow = barIdx >= 0 ? basket[barIdx]! : 1;
    const bskR1 = retN(basket, 1);
    const bskR3 = retN(basket, 3);
    const bskR6 = retN(basket, 6);
    const bskR12 = retN(basket, 12);
    const bskR24 = retN(basket, 24);
    const bskDD48 = ddFromHigh(basket, bskNow, Math.min(48, basket.length));
    const bskVolPrev = stdRet(basket, 24, 1);
    const bskZ1 = bskVolPrev > 1e-6 ? bskR1 / bskVolPrev : 0;

    const isAbsCrash = bskR1 <= CFG.crashShockBar1;
    const isCompBreak =
      !isAbsCrash &&
      barIdx >= 16 &&
      bskVolPrev <= CFG.compMaxVol &&
      bskR1 <= CFG.compMinDrop &&
      bskZ1 <= CFG.compZThresh;

    if (isAbsCrash) {
      crashUntilSeq = Math.max(crashUntilSeq, batch.seq + CFG.crashCooldownBars);
    } else if (isCompBreak) {
      crashUntilSeq = Math.max(crashUntilSeq, batch.seq + CFG.compCooldownBars);
    }
    const inCrashCooldown = batch.seq <= crashUntilSeq;

    if (state.warmingUp || barIdx < CFG.minBars) return [];

    const breadthReq = Math.ceil(bskCount * 0.7);
    const halfBreadth = Math.ceil(bskCount * CFG.minGreenFrac);

    const bullRegime =
      barIdx >= CFG.bullMinBars &&
      bskDD48 >= CFG.bullMaxDD48 &&
      bskR24 >= CFG.bullBsk24 &&
      bskR12 >= CFG.bullBsk12 &&
      bskR6 >= CFG.bullBsk6 &&
      bskR3 < CFG.bullMaxSpike3 &&
      pos12 >= breadthReq &&
      pos24 >= breadthReq &&
      aboveSma20 >= breadthReq;

    const bullBroken = (!bullRegime && bskR12 < CFG.bullExitBsk12) || bskR1 <= -0.025;

    const orders: OrderInput[] = [];
    const selling = new Set<string>();
    const { caps, fees } = state.hello;
    const maxWeightBps = BigInt(caps.max_weight_bps);
    const minNotional = BigInt(fees.min_notional_quote_units);
    const maxOrders = caps.max_orders_per_bar;
    const maxSlots = Math.min(CFG.maxSlots, caps.max_open_positions);

    // 1. Evaluate exits on open positions
    for (const sym of syms) {
      if (orders.length >= maxOrders) break;
      const held = state.positions.get(sym);
      if (held === undefined || !fresh.has(sym)) continue;
      const st = hist.get(sym)!;
      const cNow = st.c[st.c.length - 1]!;
      const entry = st.entryPrice > 0 ? st.entryPrice : cNow;
      if (cNow > st.peakClose) st.peakClose = cNow;

      const pnl = entry > 0 ? (cNow - entry) / entry : 0;
      const peakPnl = entry > 0 ? (st.peakClose - entry) / entry : 0;
      const dropPeak = st.peakClose > 0 ? (cNow - st.peakClose) / st.peakClose : 0;
      const age = st.entrySeq >= 0 ? batch.seq - st.entrySeq : 0;
      const r1 = retN(st.c, 1);
      const r3 = retN(st.c, 3);
      const r6 = retN(st.c, 6);
      const r = computeRsi(st);
      const vol = stdRet(st.c, 24);
      const reclaimedEma = st.emaSlow !== null && cNow >= st.emaSlow * CFG.emaReclaimMult;
      const mrCompleted =
        reclaimedEma ||
        (r !== null && r >= CFG.mrCompleteRsi) ||
        pnl >= st.entryDepth * CFG.mrDepthFrac;

      let shouldSell = false;
      let isLoss = false;
      let isHardStop = false;

      if (st.entryMode === 'bull') {
        if (pnl <= CFG.bullStop) {
          shouldSell = true;
          isLoss = true;
          isHardStop = true;
        } else if (peakPnl >= CFG.bullTrailArm && dropPeak <= -CFG.bullTrail) {
          shouldSell = true;
        } else if (bullBroken) {
          shouldSell = true;
          isLoss = pnl < 0;
        }
      } else if (st.entryMode === 'quiet') {
        if (pnl <= -0.015) {
          shouldSell = true;
          isLoss = true;
        } else if (pnl >= 0.012) {
          shouldSell = true;
        } else if (age >= 6) {
          shouldSell = true;
          isLoss = pnl < 0;
        }
      } else {
        if (bullRegime && pnl >= 0.015) {
          st.entryMode = 'bull';
        } else {
          const tp =
            st.entryMode === 'washout'
              ? Math.max(CFG.tpWashout, Math.min(CFG.tpCap, st.entryDepth * CFG.tpScale))
              : CFG.tpDip;
          const arm =
            st.entryMode === 'washout'
              ? Math.max(CFG.trailArmWashout, st.entryDepth * CFG.armDepthFrac)
              : CFG.trailArmDip;
          const rawTrail = st.entryMode === 'washout' ? CFG.trailDropWashout : CFG.trailDropDip;
          const volTrail = Math.max(rawTrail, vol * CFG.trailVolMult);
          const tightReady =
            peakPnl >= CFG.tightAtPnl || (mrCompleted && peakPnl >= st.entryDepth * CFG.tightDepthFrac);
          const trail = tightReady ? rawTrail : volTrail;

          const effBlowR6 = Math.max(CFG.blowoffR6, st.entryDepth * CFG.blowR6DepthScale);
          const effBlowR3 = Math.max(CFG.blowoffR3, st.entryDepth * CFG.blowR3DepthScale);
          const bskSurgeBlow = bskR6 >= CFG.bskSurgeBlowR6 && r6 >= CFG.blowoffR6;
          const minBlowPnl = Math.max(CFG.blowoffMinPnl, st.entryDepth * CFG.blowoffDepthFrac);
          const blowoff =
            !bullRegime &&
            pnl >= minBlowPnl &&
            mrCompleted &&
            (r6 >= effBlowR6 || r3 >= effBlowR3 || bskSurgeBlow);

          const effStop = st.entryMode === 'washout' ? CFG.hardStop : CFG.dipHardStop;

          if (pnl <= effStop) {
            shouldSell = true;
            isLoss = true;
            isHardStop = true;
          } else if (pnl >= tp) {
            shouldSell = true;
          } else if (blowoff) {
            shouldSell = true;
          } else if (peakPnl >= arm && dropPeak <= -trail) {
            shouldSell = true;
          } else if (
            !bullRegime &&
            r !== null &&
            r >= CFG.rsiExit &&
            pnl >= Math.max(CFG.rsiExitMinPnl, st.entryDepth * CFG.rsiDepthFrac)
          ) {
            shouldSell = true;
          } else if (age >= CFG.maxHoldBars) {
            shouldSell = true;
            isLoss = pnl < 0;
          } else if (age >= CFG.staleBars && pnl >= CFG.staleMinPnl && r1 < 0) {
            shouldSell = true;
          }
        }
      }

      if (shouldSell) {
        orders.push({ side: 'sell', symbol: sym, qty: held.qty, max_slippage_bps: CFG.maxSlippageBps });
        selling.add(sym);
        const extraCd = isLoss ? st.consecLosses * CFG.consecLossCdAdd : 0;
        st.cooldownUntil = batch.seq + (isLoss ? CFG.lossCooldown + extraCd : CFG.winCooldown);
        if (isHardStop) {
          recentHardStopSeqs.push(batch.seq);
          while (
            recentHardStopSeqs.length > 0 &&
            batch.seq - recentHardStopSeqs[0]! > CFG.portStopWindow
          ) {
            recentHardStopSeqs.shift();
          }
          if (recentHardStopSeqs.length >= CFG.portStopCount) {
            portPauseUntilSeq = Math.max(portPauseUntilSeq, batch.seq + CFG.portStopPause);
          }
        }
      }
    }

    // 1b. Late-window min-trade compliance trim for steady-trend holds (guarantees >= 8 fills in straight-up bull windows)
    if (
      barIdx >= CFG.holdComplianceMinBar &&
      totalFilledTrades < 8 &&
      orders.length === 0 &&
      batch.seq - lastComplianceSeq >= CFG.holdComplianceGap &&
      state.positions.size > 0
    ) {
      let bestSym: string | null = null;
      let bestImp = Infinity;
      for (const sym of syms) {
        const held = state.positions.get(sym);
        if (held === undefined || !fresh.has(sym) || selling.has(sym)) continue;
        const trimQty = held.qty / 4n;
        const st = hist.get(sym)!;
        const cNow = BigInt(Math.round(st.c[st.c.length - 1]!));
        const estNotional = (trimQty * cNow) / 1_000_000n;
        if (trimQty > 0n && estNotional >= minNotional * 2n) {
          const imp = Number(state.impactBps(sym, estNotional) ?? 20n);
          if (imp < bestImp) {
            bestImp = imp;
            bestSym = sym;
          }
        }
      }
      if (bestSym !== null) {
        const held = state.positions.get(bestSym)!;
        orders.push({
          side: 'sell',
          symbol: bestSym,
          qty: held.qty / 4n,
          max_slippage_bps: CFG.maxSlippageBps,
        });
        selling.add(bestSym);
        lastComplianceSeq = batch.seq;
      }
    }

    // 2. Evaluate entries when cash and slots are available
    let cashLeft = state.cash;
    let openCount = state.positions.size;
    const inPortPause = batch.seq <= portPauseUntilSeq;
    if (cashLeft < minNotional || bskR1 <= CFG.noBuyBskR1 || orders.length >= maxOrders) {
      return orders;
    }

    const candidates: Candidate[] = [];
    const bskWashConfirm =
      bskR24 <= CFG.bskWashR24 && bskR1 >= CFG.bskWashMinBskR1 && greenCount >= breadthReq;
    const effWashMaxR24 = bskWashConfirm ? CFG.bskWashSymR24 : CFG.washMaxR24;
    const effWashMin = bskWashConfirm ? CFG.bskWashMinDepth : CFG.washoutMin;

    for (const sym of syms) {
      if (!fresh.has(sym) || state.positions.has(sym) || selling.has(sym)) continue;
      const st = hist.get(sym)!;
      if (batch.seq < st.cooldownUntil) continue;

      const cNow = st.c[st.c.length - 1]!;
      const r1 = retN(st.c, 1);
      const prevR1 =
        st.c.length >= 3 && st.c[st.c.length - 3]! > 0
          ? (st.c[st.c.length - 2]! - st.c[st.c.length - 3]!) / st.c[st.c.length - 3]!
          : 0;
      const r3 = retN(st.c, 3);
      const r6 = retN(st.c, 6);
      const r12 = retN(st.c, 12);
      const r24 = retN(st.c, 24);
      const dd24 = ddFromHigh(st.h, cNow, Math.min(24, st.h.length));
      const dd12 = ddFromHigh(st.h, cNow, Math.min(12, st.h.length));
      const dd6 = ddFromHigh(st.h, cNow, Math.min(6, st.h.length));
      const devSlow = st.emaSlow !== null && st.emaSlow > 0 ? (st.emaSlow - cNow) / st.emaSlow : 0;
      const vol = stdRet(st.c, 24);
      const r = computeRsi(st);
      const estNotional = (state.equity * maxWeightBps) / BPS;
      const imp = Number(state.impactBps(sym, estNotional) ?? 20n);

      const volOk = vol >= CFG.minVol && vol >= medVol * CFG.relVolFloor;
      const postCrashOk = !inCrashCooldown || (bskR1 >= CFG.postCrashBounce && greenCount >= breadthReq);
      const notStretchedUp =
        r6 <= CFG.maxEntryR6 && r3 <= CFG.maxEntryR3 && (r === null || r <= CFG.maxEntryRsi);

      const washDepth = Math.max(-r24, -r12 * CFG.r12Mult, devSlow * CFG.emaDevMult, -dd24 * CFG.ddWeight);
      const dipDepth = Math.max(-r6, -r3 * 1.15, -dd12 * 0.75, -dd6 * 0.85);

      const deepDecel = washDepth >= CFG.deepWashFloor && r1 >= CFG.deepDecelR1 && r1 > prevR1;
      const greenTurn = r1 >= CFG.stabR1Min && (greenCount >= halfBreadth || bskR1 >= 0);

      const isWashout =
        !inPortPause &&
        postCrashOk &&
        notStretchedUp &&
        (deepDecel || greenTurn) &&
        washDepth >= effWashMin &&
        (r24 <= effWashMaxR24 || r12 <= CFG.washMaxR12) &&
        volOk &&
        r1 < CFG.maxChaseR1;

      const isDip =
        !inPortPause &&
        !isWashout &&
        postCrashOk &&
        notStretchedUp &&
        greenTurn &&
        dipDepth >= CFG.dipMin &&
        r24 <= CFG.dipMaxR24 &&
        volOk &&
        r1 < CFG.maxChaseR1;

      if (isWashout) {
        const score = 100 + washDepth * 150 + vol * CFG.volRankWeight - imp * CFG.impPenalty;
        candidates.push({ sym, mode: 'washout', score, depth: washDepth, sizeFrac: CFG.sizeFrac });
      } else if (isDip) {
        const score = 50 + dipDepth * 150 + vol * CFG.volRankWeight - imp * CFG.impPenalty;
        candidates.push({ sym, mode: 'dip', score, depth: dipDepth, sizeFrac: CFG.sizeFrac });
      } else if (bullRegime && !inPortPause) {
        if (r12 > 0.003 && r24 > 0.01 && r1 > -0.015 && r1 < CFG.bullMaxR1 && r3 < CFG.bullMaxAssetR3) {
          const score = 10 + r24 * 70 + r12 * 40 + vol * 160 - imp * 0.05;
          candidates.push({ sym, mode: 'bull', score, depth: 0, sizeFrac: CFG.sizeFrac });
        }
      }
    }

    // 3. Quiet-market compliance sleeve (active only when projected trades < 8 in prolonged quiet windows)
    const projectedTrades = totalFilledTrades + openCount;
    if (
      candidates.length === 0 &&
      openCount < 2 &&
      projectedTrades < 8 &&
      barIdx >= CFG.quietMinBar &&
      (lastTradeSeq < 0 || batch.seq - lastTradeSeq >= CFG.quietGap) &&
      bskR1 >= 0 &&
      greenCount >= halfBreadth
    ) {
      for (const sym of syms) {
        if (!fresh.has(sym) || state.positions.has(sym) || selling.has(sym)) continue;
        const st = hist.get(sym)!;
        if (batch.seq < st.cooldownUntil) continue;
        const cNow = st.c[st.c.length - 1]!;
        const r1 = retN(st.c, 1);
        const r12 = retN(st.c, 12);
        const devSlow = st.emaSlow !== null && st.emaSlow > 0 ? (st.emaSlow - cNow) / st.emaSlow : 0;
        const estNotional = (state.equity * maxWeightBps) / (BPS * 5n);
        const imp = Number(state.impactBps(sym, estNotional) ?? 10n);
        if (r1 > 0 && (devSlow >= 0.003 || r12 <= -0.004)) {
          candidates.push({
            sym,
            mode: 'quiet',
            score: 1 + devSlow * 100 - r12 * 50 - imp * 0.08,
            depth: devSlow,
            sizeFrac: CFG.quietSizeFrac,
          });
        }
      }
    }

    candidates.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.sym < b.sym ? -1 : 1));

    for (const cand of candidates) {
      if (orders.length >= maxOrders || openCount >= maxSlots) break;
      const room = state.weightRoom(cand.sym);
      const safeRoom = room > 1000n ? room - 1000n : room;
      const fracBps = BigInt(Math.round(cand.sizeFrac * 10_000));
      let notional = (safeRoom * fracBps) / BPS;
      if (notional > cashLeft) notional = cashLeft;
      if (notional < minNotional) continue;
      orders.push({
        side: 'buy',
        symbol: cand.sym,
        notional_quote_units: notional,
        max_slippage_bps: CFG.maxSlippageBps,
      });
      cashLeft -= notional;
      openCount++;
      const st = hist.get(cand.sym)!;
      st.entryMode = cand.mode;
      st.entryDepth = cand.depth;
    }

    return orders;
  },
});
