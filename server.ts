import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import dotenv from 'dotenv';
import express, { Request, Response, NextFunction } from 'express';
import { z } from 'zod';
import {
  addCustomAsset,
  alignMultiAssetLosses,
  ensureDataDirs,
  getAssetBySymbol,
  getCoverageReport,
  getFullAssetUniverse,
  loadProcessedSeries,
  refreshAllAssets,
  refreshAsset,
  removeCustomAsset,
  searchOnlineAssets,
  sliceSeriesByDate,
  writeMetadataReports,
} from './server/dataPipeline';
import { runAssistantChat } from './server/geminiAssistant';
import { computeMeanExcessPlot, computeThresholdStability, fitGpdMle, gpdPdf, gpdSurvival } from './server/evtEngine';
import {
  DEFAULT_ADAPTIVE_PARAMS,
  MODEL_CATALOG,
  ModelId,
  forecastFhs,
  forecastGarchT,
  forecastGaussian,
  forecastHistorical,
  forecastStandardPotEvt,
  forecastStudentT,
  fitGarch11T,
  runAdaptivePooledEvt,
} from './server/modelsEngine';
import {
  CRISIS_WINDOWS,
  runAblationSuite,
  runSyntheticStressExperiment,
  runWalkForwardComparison,
} from './server/backtestEngine';
import {
  VERIFIED_CITATIONS,
  getExperimentById,
  getExperimentResults,
  listExperiments,
  saveExperiment,
} from './server/experimentStore';
import { mean, normalInv, quantile, std } from './server/mathUtils';

dotenv.config();
ensureDataDirs();
writeMetadataReports();

const app = express();
app.use(express.json({ limit: '2mb' }));

// Request ID + structured request logging middleware
app.use((req: Request, res: Response, next: NextFunction) => {
  const reqId = crypto.randomBytes(6).toString('hex');
  (req as any).requestId = reqId;
  res.setHeader('X-Request-Id', reqId);
  next();
});

// Cache heavy walk-forward runs in memory per asset+config signature
const wfCache = new Map<string, any>();

function resolveSeriesOr404(symbol: string, res: Response) {
  const asset = getAssetBySymbol(symbol);
  if (!asset) {
    res.status(404).json({ error: `Unknown asset symbol '${symbol}'.` });
    return null;
  }
  const series = loadProcessedSeries(asset.symbol);
  if (!series) {
    res.status(404).json({
      error: `Historical data for '${asset.symbol}' is not available locally. Trigger POST /api/data/refresh.`,
      status: 'unavailable',
    });
    return null;
  }
  return { asset, series };
}

function getPeerLossArrays(targetSymbol: string, endDate?: string, startDate?: string): Record<string, number[]> {
  const peerSyms = ['^NSEI', '^NSEBANK', 'RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS'].filter(
    (s) => s !== targetSymbol
  );
  const out: Record<string, number[]> = {};
  for (const sym of peerSyms) {
    const s = loadProcessedSeries(sym);
    if (!s) continue;
    const sliced = sliceSeriesByDate(s, startDate, endDate);
    if (sliced.losses.length >= 200) out[sym] = sliced.losses;
  }
  return out;
}

// ---------- SYSTEM ----------
app.get('/api/health', (_req, res) => {
  const cov = getCoverageReport();
  const avail = cov.filter((c) => c.status !== 'unavailable').length;
  res.json({
    status: 'ok',
    service: 'TailRisk Lab Quantitative API',
    timestamp: new Date().toISOString(),
    assetsAvailable: avail,
    assetsTotal: cov.length,
  });
});

app.get('/api/version', (_req, res) => {
  res.json({
    platform: 'TailRisk Lab',
    apiVersion: '1.0.0',
    engineVersion: 'evt-ap-1.0.0',
    runtime: `Node.js ${process.version}`,
    randomSeed: 20270101,
  });
});

app.get('/api/config', (_req, res) => {
  res.json({
    splits: {
      initialTraining: { start: '2010-01-01', end: '2018-12-31' },
      validation: { start: '2019-01-01', end: '2020-12-31' },
      finalTest: { start: '2021-01-01', end: 'latest' },
    },
    adaptiveDefaults: DEFAULT_ADAPTIVE_PARAMS,
    crisisWindows: CRISIS_WINDOWS,
    randomSeed: 20270101,
  });
});

app.get('/api/providers', (_req, res) => {
  const metaPath = path.resolve(process.cwd(), 'data', 'metadata', 'data_sources.json');
  if (fs.existsSync(metaPath)) {
    return res.json(JSON.parse(fs.readFileSync(metaPath, 'utf8')));
  }
  res.json({ providers: [] });
});

// ---------- MARKET DATA ----------
app.get('/api/assets', (_req, res) => {
  const cov = getCoverageReport();
  const universe = getFullAssetUniverse();
  res.json({
    assets: universe.map((a) => {
      const c = cov.find((r) => r.symbol === a.symbol);
      return {
        ...a,
        status: c?.status ?? 'unavailable',
        firstDate: c?.firstDate ?? null,
        lastDate: c?.lastDate ?? null,
        observations: c?.observations ?? 0,
      };
    }),
  });
});

app.get('/api/data/search', async (req, res) => {
  const q = String(req.query.q || '').trim();
  if (q.length < 1 || q.length > 64) {
    return res.status(400).json({ error: 'Search query must be between 1 and 64 characters.' });
  }
  try {
    const results = await searchOnlineAssets(q);
    res.json({ query: q, count: results.length, results });
  } catch (err: any) {
    res.status(502).json({ error: err?.message || 'Online ticker search failed.' });
  }
});

const addAssetSchema = z.object({
  symbol: z.string().trim().min(1).max(24),
  name: z.string().trim().max(120).optional(),
  sector: z.string().trim().max(80).optional(),
  exchange: z.string().trim().max(40).optional(),
  startDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
  endDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
});

app.post('/api/data/add', async (req, res) => {
  const parsed = addAssetSchema.safeParse(req.body ?? {});
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid asset payload.', details: parsed.error.issues });
  }
  try {
    const { asset, processed } = await addCustomAsset(parsed.data);
    wfCache.clear();
    const coverageEntry = getCoverageReport().find((c) => c.symbol === asset.symbol) ?? null;
    res.json({
      status: 'ok',
      asset: {
        ...asset,
        status: coverageEntry?.status ?? 'available',
        firstDate: processed.firstDate,
        lastDate: processed.lastDate,
        observations: processed.observations,
      },
      coverageEntry,
    });
  } catch (err: any) {
    res.status(502).json({ error: err?.message || 'Failed to download and add ticker data.' });
  }
});

app.delete('/api/data/custom/:symbol', (req, res) => {
  const removed = removeCustomAsset(req.params.symbol);
  if (!removed) {
    return res.status(404).json({ error: 'Custom asset not found or cannot remove base universe asset.' });
  }
  wfCache.clear();
  res.json({ status: 'ok', removed: req.params.symbol.toUpperCase() });
});

app.get('/api/data/coverage', (_req, res) => {
  res.json({
    generatedAt: new Date().toISOString(),
    survivorshipBiasNotice:
      'Fixed present-day constituent universe introduces potential survivorship bias; indices and individual stocks should be interpreted accordingly.',
    coverage: getCoverageReport(),
  });
});

app.get('/api/data/prices', (req, res) => {
  const symbol = String(req.query.symbol || '^NSEI');
  const startDate = req.query.start ? String(req.query.start) : undefined;
  const endDate = req.query.end ? String(req.query.end) : undefined;
  const found = resolveSeriesOr404(symbol, res);
  if (!found) return;
  const { series } = found;
  const rows = [];
  for (let i = 0; i < series.dates.length; i++) {
    const d = series.dates[i];
    if (startDate && d < startDate) continue;
    if (endDate && d > endDate) continue;
    rows.push({ date: d, adjClose: series.adjClose[i], drawdown: series.drawdowns[i] });
  }
  res.json({
    symbol: series.symbol,
    name: series.name,
    provider: series.provider,
    currency: series.currency,
    firstDate: series.firstDate,
    lastDate: series.lastDate,
    retrievedAt: series.retrievedAt,
    sha256Raw: series.sha256Raw,
    totalPoints: rows.length,
    data: rows,
    corporateActionNote: series.corporateActionNote,
    limitations: series.limitations,
  });
});

app.get('/api/data/returns', (req, res) => {
  const symbol = String(req.query.symbol || '^NSEI');
  const startDate = req.query.start ? String(req.query.start) : undefined;
  const endDate = req.query.end ? String(req.query.end) : undefined;
  const found = resolveSeriesOr404(symbol, res);
  if (!found) return;
  const { series } = found;
  const sliced = sliceSeriesByDate(series, startDate, endDate);
  res.json({
    symbol: series.symbol,
    provider: series.provider,
    convention: 'r_t = log(P_t / P_{t-1})',
    count: sliced.dates.length,
    dates: sliced.dates,
    returns: sliced.returns,
  });
});

app.get('/api/data/losses', (req, res) => {
  const symbol = String(req.query.symbol || '^NSEI');
  const startDate = req.query.start ? String(req.query.start) : undefined;
  const endDate = req.query.end ? String(req.query.end) : undefined;
  const found = resolveSeriesOr404(symbol, res);
  if (!found) return;
  const { series } = found;
  const sliced = sliceSeriesByDate(series, startDate, endDate);
  res.json({
    symbol: series.symbol,
    name: series.name,
    provider: series.provider,
    firstDate: series.firstDate,
    lastDate: series.lastDate,
    retrievedAt: series.retrievedAt,
    convention: 'L_t = -r_t = -log(P_t / P_{t-1}); positive values indicate losses.',
    count: sliced.dates.length,
    stats: series.stats,
    extremeLosses: series.extremeLosses,
    dates: sliced.dates,
    losses: sliced.losses,
    rollingVol20: sliced.vol20,
    missingDatesSample: series.missingDatesSample,
  });
});

const refreshSchema = z.object({
  symbol: z.string().optional(),
  startDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
  endDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
});

app.post('/api/data/refresh', async (req, res) => {
  const parsed = refreshSchema.safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid refresh parameters', details: parsed.error.issues });
  const { symbol, startDate, endDate } = parsed.data;
  try {
    wfCache.clear();
    if (symbol && symbol !== 'ALL') {
      const updated = await refreshAsset(symbol, startDate ?? '2010-01-01', endDate ?? '2026-12-29');
      return res.json({
        status: 'ok',
        refreshed: 1,
        symbol: updated.symbol,
        observations: updated.observations,
        lastDate: updated.lastDate,
      });
    }
    const report = await refreshAllAssets(startDate ?? '2010-01-01', endDate ?? '2026-12-29');
    return res.json({
      status: 'ok',
      refreshed: report.filter((r) => r.status !== 'unavailable').length,
      coverage: report,
    });
  } catch (err: any) {
    res.status(502).json({ error: err?.message || 'Data refresh failed from upstream provider.' });
  }
});

// ---------- OVERVIEW SNAPSHOT ----------
app.get('/api/research/overview', (req, res) => {
  const symbol = String(req.query.symbol || '^NSEI');
  const found = resolveSeriesOr404(symbol, res);
  if (!found) return;
  const { series } = found;
  const windowSize = 500;
  const tailLosses = series.losses.slice(-windowSize);
  const lastDate = series.returnDates[series.returnDates.length - 1];
  const peers = getPeerLossArrays(series.symbol);
  const adaptive = runAdaptivePooledEvt(series.symbol, tailLosses, 'Next trading day', lastDate, peers);

  // Recent 180 trading days risk trend (lightweight GARCH-t / FHS rolling snapshot)
  const histSlice = series.losses.slice(-180);
  const histDates = series.returnDates.slice(-180);
  const garchSub = adaptive.garch.sigmas.slice(-180);
  const z95 = adaptive.forecast.diagnostics.standardizedVar95 ?? 1.65;
  const z99 = adaptive.forecast.diagnostics.standardizedVar99 ?? 2.33;
  const mu = adaptive.forecast.conditionalMu;

  const riskTrend = histDates.map((date, i) => {
    const sig = garchSub[i] ?? series.stats.stdLoss;
    const var95 = mu + sig * z95;
    const var99 = mu + sig * z99;
    return {
      date,
      loss: histSlice[i],
      var95,
      var99,
      exceed95: histSlice[i] > var95,
      exceed99: histSlice[i] > var99,
    };
  });

  const recentExceedances = riskTrend
    .filter((d) => d.exceed95)
    .slice(-12)
    .reverse();

  const cov = getCoverageReport();
  const vix = loadProcessedSeries('^INDIAVIX');
  const latestVix = vix ? { date: vix.lastDate, value: vix.adjClose[vix.adjClose.length - 1] } : null;

  res.json({
    asset: {
      symbol: series.symbol,
      name: series.name,
      sector: series.sector,
      currency: series.currency,
      provider: series.provider,
      firstDate: series.firstDate,
      lastDate: series.lastDate,
      observations: series.observations,
      retrievedAt: series.retrievedAt,
      sha256Raw: series.sha256Raw,
    },
    forecast: adaptive.forecast,
    drift: adaptive.drift,
    stats: series.stats,
    latestVix,
    datasetHealth: {
      assetsAvailable: cov.filter((c) => c.status !== 'unavailable').length,
      assetsTotal: cov.length,
      missingPct: series.missingPct,
      missingObservations: series.missingPrices,
    },
    riskTrend,
    recentExceedances,
  });
});

// ---------- STATISTICAL ANALYSIS ----------
const symbolQuerySchema = z.object({
  symbol: z.string().default('^NSEI'),
  startDate: z.string().optional(),
  endDate: z.string().optional(),
  windowSize: z.number().int().min(100).max(4500).optional(),
});

app.post('/api/analysis/distribution', (req, res) => {
  const parsed = symbolQuerySchema.safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid input' });
  const { symbol, startDate, endDate } = parsed.data;
  const found = resolveSeriesOr404(symbol, res);
  if (!found) return;
  const { series } = found;
  const sliced = sliceSeriesByDate(series, startDate, endDate);
  const losses = sliced.losses;
  if (losses.length < 30) return res.status(400).json({ error: 'Insufficient observations in date range.' });

  const mu = mean(losses);
  const sigma = Math.max(1e-6, std(losses));
  const sorted = [...losses].sort((a, b) => a - b);
  const qMin = Math.max(sorted[0], mu - 5.5 * sigma);
  const qMax = Math.min(sorted[sorted.length - 1], mu + 6.5 * sigma);
  const bins = 48;
  const bw = (qMax - qMin) / bins;
  const histogram = Array.from({ length: bins }, (_, i) => {
    const lo = qMin + i * bw;
    const hi = lo + bw;
    const mid = 0.5 * (lo + hi);
    const count = losses.filter((v) => v >= lo && (i === bins - 1 ? v <= hi : v < hi)).length;
    const density = count / (losses.length * bw);
    const normalDensity = Math.exp(-0.5 * ((mid - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
    return { binStart: lo, binEnd: hi, mid, count, density, normalDensity };
  });

  // ECDF & tail survival points
  const step = Math.max(1, Math.floor(sorted.length / 100));
  const ecdf: Array<{ loss: number; cdf: number; survival: number }> = [];
  for (let i = 0; i < sorted.length; i += step) {
    const cdf = (i + 1) / sorted.length;
    ecdf.push({ loss: sorted[i], cdf, survival: Math.max(1e-5, 1 - cdf) });
  }

  // Normal Q-Q plot
  const qqPoints: Array<{ theoretical: number; empirical: number; isExtreme: boolean }> = [];
  const qqCount = 85;
  for (let i = 1; i <= qqCount; i++) {
    const p = i / (qqCount + 1);
    const theo = mu + sigma * normalInv(p);
    const emp = quantile(sorted, p);
    qqPoints.push({ theoretical: theo, empirical: emp, isExtreme: p >= 0.95 });
  }

  // Return-period plot (in trading years, 252d/yr)
  const returnPeriods: Array<{ returnPeriodYears: number; empiricalLoss: number; gaussianLoss: number }> = [];
  const rpList = [0.25, 0.5, 1, 2, 3, 5, 10, 15];
  for (const yr of rpList) {
    const p = 1 - 1 / (yr * 252);
    if (p <= 0 || p >= 0.9999) continue;
    returnPeriods.push({
      returnPeriodYears: yr,
      empiricalLoss: quantile(sorted, p),
      gaussianLoss: mu + sigma * normalInv(p),
    });
  }

  res.json({
    symbol: series.symbol,
    name: series.name,
    count: losses.length,
    stats: series.stats,
    histogram,
    ecdf,
    qqPoints,
    returnPeriods,
    extremeLosses: series.extremeLosses,
  });
});

app.post('/api/analysis/tail', (req, res) => {
  const parsed = symbolQuerySchema.safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid input' });
  const found = resolveSeriesOr404(parsed.data.symbol, res);
  if (!found) return;
  const { series } = found;
  const q95 = quantile(series.losses, 0.95);
  const exceedances = series.losses
    .map((loss, i) => ({ date: series.returnDates[i], loss, excess: loss - q95 }))
    .filter((x) => x.excess > 0);
  res.json({
    symbol: series.symbol,
    threshold95: q95,
    nTotal: series.losses.length,
    nExceedances: exceedances.length,
    exceedanceRate: exceedances.length / series.losses.length,
    exceedances: exceedances.slice(-200),
    stats: series.stats,
  });
});

const gpdSchema = z.object({
  symbol: z.string().default('^NSEI'),
  thresholdQuantile: z.number().min(0.75).max(0.99).default(0.95),
  fixedThreshold: z.number().optional(),
  minExceedances: z.number().int().min(10).max(200).default(25),
  windowSize: z.number().int().min(150).max(4500).default(1000),
  useVolatilityFiltering: z.boolean().default(false),
  bootstrap: z.boolean().default(true),
  bootstrapReplicates: z.number().int().min(40).max(250).default(120),
});

app.post('/api/analysis/gpd', (req, res) => {
  const parsed = gpdSchema.safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid GPD request', details: parsed.error.issues });
  const p = parsed.data;
  const found = resolveSeriesOr404(p.symbol, res);
  if (!found) return;
  const { series } = found;
  const rawSlice = series.losses.slice(-Math.min(series.losses.length, p.windowSize));
  const data = p.useVolatilityFiltering ? fitGarch11T(rawSlice, true).standardizedResiduals : rawSlice;

  const fit = fitGpdMle(data, p.thresholdQuantile, {
    fixedThreshold: p.fixedThreshold,
    minExceedances: p.minExceedances,
    bootstrap: p.bootstrap,
    bootstrapReplicates: p.bootstrapReplicates,
    blockLength: 10,
  });

  // Fitted density vs empirical exceedance histogram + survival curves
  const exc = fit.exceedances;
  const densityCurve: Array<{ y: number; empirical: number; gpd: number }> = [];
  const survivalCurve: Array<{ y: number; empirical: number; gpd: number }> = [];

  if (exc.length >= 10 && fit.status !== 'insufficient_exceedances' && Number.isFinite(fit.beta)) {
    const sortedExc = [...exc].sort((a, b) => a - b);
    const maxY = Math.max(sortedExc[sortedExc.length - 1], 1e-4);
    const bins = 22;
    const bw = maxY / bins;
    for (let i = 0; i < bins; i++) {
      const lo = i * bw;
      const hi = lo + bw;
      const mid = 0.5 * (lo + hi);
      const cnt = sortedExc.filter((v) => v >= lo && (i === bins - 1 ? v <= hi : v < hi)).length;
      densityCurve.push({
        y: mid,
        empirical: cnt / (sortedExc.length * bw),
        gpd: gpdPdf(mid, fit.xi, fit.beta),
      });
    }
    const step = Math.max(1, Math.floor(sortedExc.length / 45));
    for (let i = 0; i < sortedExc.length; i += step) {
      const empSurv = (sortedExc.length - i) / (sortedExc.length + 1);
      survivalCurve.push({
        y: sortedExc[i],
        empirical: empSurv,
        gpd: Math.max(1e-5, gpdSurvival(sortedExc[i], fit.xi, fit.beta)),
      });
    }
  }

  res.json({
    symbol: series.symbol,
    units: p.useVolatilityFiltering ? 'standardized_residuals' : 'daily_loss',
    windowSize: rawSlice.length,
    fit,
    densityCurve,
    survivalCurve,
  });
});

app.post('/api/analysis/mean-excess', (req, res) => {
  const parsed = z
    .object({
      symbol: z.string().default('^NSEI'),
      windowSize: z.number().int().min(150).max(4500).default(1500),
      useVolatilityFiltering: z.boolean().default(false),
    })
    .safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid input' });
  const found = resolveSeriesOr404(parsed.data.symbol, res);
  if (!found) return;
  const raw = found.series.losses.slice(-Math.min(found.series.losses.length, parsed.data.windowSize));
  const data = parsed.data.useVolatilityFiltering ? fitGarch11T(raw, true).standardizedResiduals : raw;
  res.json({
    symbol: found.series.symbol,
    units: parsed.data.useVolatilityFiltering ? 'standardized_residuals' : 'daily_loss',
    points: computeMeanExcessPlot(data, 30),
  });
});

app.post('/api/analysis/threshold', (req, res) => {
  const parsed = z
    .object({
      symbol: z.string().default('^NSEI'),
      windowSize: z.number().int().min(150).max(4500).default(1500),
      minExceedances: z.number().int().min(10).max(150).default(20),
      useVolatilityFiltering: z.boolean().default(false),
    })
    .safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid input' });
  const found = resolveSeriesOr404(parsed.data.symbol, res);
  if (!found) return;
  const raw = found.series.losses.slice(-Math.min(found.series.losses.length, parsed.data.windowSize));
  const data = parsed.data.useVolatilityFiltering ? fitGarch11T(raw, true).standardizedResiduals : raw;
  res.json({
    symbol: found.series.symbol,
    stability: computeThresholdStability(data, parsed.data.minExceedances),
  });
});

// ---------- MODELS ----------
app.get('/api/models/available', (_req, res) => {
  res.json({ models: MODEL_CATALOG });
});

app.post('/api/models/fit', (req, res) => {
  const parsed = z
    .object({
      symbol: z.string().default('^NSEI'),
      modelId: z.enum(['historical', 'gaussian', 'student_t', 'garch_t', 'fhs', 'pot_evt', 'adaptive_pooled_evt']),
      windowSize: z.number().int().min(150).max(4500).default(500),
      bootstrap: z.boolean().default(false),
    })
    .safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid model fit request' });
  const found = resolveSeriesOr404(parsed.data.symbol, res);
  if (!found) return;
  const { series } = found;
  const slice = series.losses.slice(-Math.min(series.losses.length, parsed.data.windowSize));
  const endDate = series.returnDates[series.returnDates.length - 1];
  const fcDate = 'Next trading day';

  let forecast;
  switch (parsed.data.modelId) {
    case 'historical':
      forecast = forecastHistorical(series.symbol, slice, fcDate, endDate);
      break;
    case 'gaussian':
      forecast = forecastGaussian(series.symbol, slice, fcDate, endDate);
      break;
    case 'student_t':
      forecast = forecastStudentT(series.symbol, slice, fcDate, endDate);
      break;
    case 'garch_t':
      forecast = forecastGarchT(series.symbol, slice, fcDate, endDate);
      break;
    case 'fhs':
      forecast = forecastFhs(series.symbol, slice, fcDate, endDate);
      break;
    case 'pot_evt':
      forecast = forecastStandardPotEvt(series.symbol, slice, fcDate, endDate, 0.95, parsed.data.bootstrap);
      break;
    case 'adaptive_pooled_evt':
      forecast = runAdaptivePooledEvt(series.symbol, slice, fcDate, endDate, getPeerLossArrays(series.symbol), {
        bootstrap: parsed.data.bootstrap,
      }).forecast;
      break;
  }
  res.json({ forecast, provider: series.provider, dataSha256: series.sha256Raw });
});

app.post('/api/models/forecast', (req, res) => {
  const parsed = z
    .object({
      symbol: z.string().default('^NSEI'),
      windowSize: z.number().int().min(150).max(4500).default(500),
    })
    .safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid input' });
  const found = resolveSeriesOr404(parsed.data.symbol, res);
  if (!found) return;
  const { series } = found;
  const slice = series.losses.slice(-Math.min(series.losses.length, parsed.data.windowSize));
  const endDate = series.returnDates[series.returnDates.length - 1];
  const garch = fitGarch11T(slice);
  const peers = getPeerLossArrays(series.symbol);

  const forecasts = [
    forecastHistorical(series.symbol, slice, 'Next trading day', endDate),
    forecastGaussian(series.symbol, slice, 'Next trading day', endDate),
    forecastStudentT(series.symbol, slice, 'Next trading day', endDate),
    forecastGarchT(series.symbol, slice, 'Next trading day', endDate, garch),
    forecastFhs(series.symbol, slice, 'Next trading day', endDate, garch),
    forecastStandardPotEvt(series.symbol, slice, 'Next trading day', endDate, 0.95, false),
    runAdaptivePooledEvt(series.symbol, slice, 'Next trading day', endDate, peers).forecast,
  ];
  res.json({ symbol: series.symbol, trainingEndDate: endDate, windowSize: slice.length, forecasts });
});

app.post('/api/models/adaptive', (req, res) => {
  const parsed = z
    .object({
      symbol: z.string().default('^NSEI'),
      windowSize: z.number().int().min(200).max(3000).default(750),
      useVolatilityFiltering: z.boolean().optional(),
      useAdaptiveThreshold: z.boolean().optional(),
      usePooling: z.boolean().optional(),
      useAdaptiveForgetting: z.boolean().optional(),
      minExceedances: z.number().int().min(15).max(80).optional(),
      poolingShrinkageStrength: z.number().min(0).max(150).optional(),
      decayDrift: z.number().min(0.9).max(0.999).optional(),
      switchPenalty: z.number().min(0).max(0.5).optional(),
      bootstrap: z.boolean().optional(),
    })
    .safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid adaptive model parameters' });
  const p = parsed.data;
  const found = resolveSeriesOr404(p.symbol, res);
  if (!found) return;
  const { series } = found;
  const slice = series.losses.slice(-Math.min(series.losses.length, p.windowSize));
  const dates = series.returnDates.slice(-slice.length);
  const endDate = dates[dates.length - 1];
  const peers = getPeerLossArrays(series.symbol);

  const out = runAdaptivePooledEvt(series.symbol, slice, 'Next trading day', endDate, peers, {
    useVolatilityFiltering: p.useVolatilityFiltering,
    useAdaptiveThreshold: p.useAdaptiveThreshold,
    usePooling: p.usePooling,
    useAdaptiveForgetting: p.useAdaptiveForgetting,
    minExceedances: p.minExceedances,
    poolingShrinkageStrength: p.poolingShrinkageStrength,
    decayDrift: p.decayDrift,
    switchPenalty: p.switchPenalty,
    bootstrap: p.bootstrap ?? false,
  });

  // Compact volatility filtering trajectory (last 180 observations)
  const volSliceLen = Math.min(180, slice.length);
  const start = slice.length - volSliceLen;
  const volatilitySeries = [];
  for (let i = start; i < slice.length; i++) {
    volatilitySeries.push({
      date: dates[i],
      loss: slice[i],
      sigma: out.garch.sigmas[i],
      z: out.garch.standardizedResiduals[i],
    });
  }

  res.json({
    symbol: series.symbol,
    trainingEndDate: endDate,
    windowSize: slice.length,
    forecast: out.forecast,
    drift: out.drift,
    thresholdSelection: {
      selectedQuantile: out.thresholdSelection.selectedQuantile,
      rationale: out.thresholdSelection.rationale,
      candidates: out.thresholdSelection.candidates,
    },
    pooling: out.pooling,
    weightsSummary: out.weightsSummary,
    volatilitySeries,
  });
});

app.get('/api/models/diagnostics', (req, res) => {
  const symbol = String(req.query.symbol || '^NSEI');
  const found = resolveSeriesOr404(symbol, res);
  if (!found) return;
  const { series } = found;
  const slice = series.losses.slice(-500);
  const out = runAdaptivePooledEvt(
    series.symbol,
    slice,
    'Next trading day',
    series.returnDates[series.returnDates.length - 1],
    getPeerLossArrays(series.symbol)
  );
  res.json({
    symbol: series.symbol,
    garchParameters: {
      mu: out.garch.mu,
      omega: out.garch.omega,
      alpha: out.garch.alpha,
      beta: out.garch.beta,
      nu: out.garch.nu,
      persistence: out.garch.persistence,
      converged: out.garch.converged,
    },
    drift: out.drift,
    pooling: out.pooling,
    forecastStatus: out.forecast.status,
    warnings: out.forecast.warnings,
  });
});

// ---------- WALK-FORWARD & BACKTESTING ----------
const backtestSchema = z.object({
  symbol: z.string().default('^NSEI'),
  windowSize: z.number().int().min(250).max(1200).default(500),
  testStartDate: z.string().default('2021-01-01'),
  refitInterval: z.number().int().min(10).max(60).default(20),
  maxTestDays: z.number().int().min(120).max(1600).default(900),
});

function getOrRunWalkForward(params: z.infer<typeof backtestSchema>) {
  const key = `${params.symbol}_${params.windowSize}_${params.testStartDate}_${params.refitInterval}_${params.maxTestDays}`;
  if (wfCache.has(key)) return wfCache.get(key);
  const series = loadProcessedSeries(params.symbol);
  if (!series) return null;
  const peers = alignMultiAssetLosses(
    ['^NSEI', '^NSEBANK', 'RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS'].filter(
      (s) => s !== series.symbol
    )
  ).matrix;
  const t0 = performance.now();
  const wf = runWalkForwardComparison(series.symbol, series.returnDates, series.losses, peers, {
    windowSize: params.windowSize,
    testStartDate: params.testStartDate,
    refitInterval: params.refitInterval,
    maxTestDays: params.maxTestDays,
  });
  const durationMs = performance.now() - t0;
  const payload = { ...wf, totalRuntimeMs: Math.round(durationMs), dataSha256: series.sha256Raw };
  wfCache.set(key, payload);
  return payload;
}

app.post('/api/backtest/run', (req, res) => {
  const parsed = backtestSchema.safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid backtest parameters' });
  const result = getOrRunWalkForward(parsed.data);
  if (!result) return res.status(404).json({ error: 'Asset series not found.' });

  // Save to experiment registry
  const exp = saveExperiment({
    name: `Walk-Forward (${parsed.data.symbol})`,
    type: 'walk_forward',
    symbol: parsed.data.symbol,
    config: parsed.data,
    summary: {
      nObs: result.realized.length,
      splitStart: result.splitStart,
      splitEnd: result.splitEnd,
      bestModelFz0_99: [...result.metrics99]
        .filter((m) => Number.isFinite(m.fz0Score))
        .sort((a, b) => a.fz0Score - b.fz0Score)[0]?.modelName,
    },
    results: result,
    durationMs: result.totalRuntimeMs,
    dataSha256: result.dataSha256,
  });

  res.json({ experimentId: exp.id, ...result });
});

app.get('/api/backtest/results', (req, res) => {
  const symbol = String(req.query.symbol || '^NSEI');
  const testStartDate = String(req.query.testStartDate || '2021-01-01');
  const windowSize = Number(req.query.windowSize || 500);
  const result = getOrRunWalkForward({
    symbol,
    windowSize: Number.isFinite(windowSize) ? Math.min(1200, Math.max(250, windowSize)) : 500,
    testStartDate,
    refitInterval: 20,
    maxTestDays: 900,
  });
  if (!result) return res.status(404).json({ error: 'Asset series not found.' });
  res.json(result);
});

// ---------- EXPERIMENTS ----------
app.get('/api/experiments', (_req, res) => {
  res.json({ experiments: listExperiments() });
});

app.get('/api/experiments/:id', (req, res) => {
  const exp = getExperimentById(req.params.id);
  if (!exp) return res.status(404).json({ error: 'Experiment not found.' });
  res.json(exp);
});

app.get('/api/experiments/:id/results', (req, res) => {
  const results = getExperimentResults(req.params.id);
  if (!results) return res.status(404).json({ error: 'Experiment results not found.' });
  res.json(results);
});

app.post('/api/experiments/run', (req, res) => {
  const parsed = z
    .object({
      kind: z.enum(['walk_forward', 'ablation']).default('ablation'),
      symbol: z.string().default('^NSEI'),
      windowSize: z.number().int().min(250).max(1200).default(500),
      testStartDate: z.string().default('2021-01-01'),
    })
    .safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid experiment request' });
  const found = resolveSeriesOr404(parsed.data.symbol, res);
  if (!found) return;
  const { series } = found;
  const peers = getPeerLossArrays(series.symbol);
  const t0 = performance.now();

  if (parsed.data.kind === 'ablation') {
    const table = runAblationSuite(series.symbol, series.returnDates, series.losses, peers);
    const dur = performance.now() - t0;
    const exp = saveExperiment({
      name: `Ablation Suite A–H (${series.symbol})`,
      type: 'ablation',
      symbol: series.symbol,
      config: parsed.data,
      summary: { variants: table.length, nObs: table[0]?.nObs ?? 0 },
      results: { symbol: series.symbol, ablations: table },
      durationMs: dur,
      dataSha256: series.sha256Raw,
    });
    return res.json({ experiment: exp, ablations: table });
  }

  const wf = getOrRunWalkForward({
    symbol: series.symbol,
    windowSize: parsed.data.windowSize,
    testStartDate: parsed.data.testStartDate,
    refitInterval: 20,
    maxTestDays: 900,
  });
  const exp = saveExperiment({
    name: `Walk-Forward Comparison (${series.symbol})`,
    type: 'walk_forward',
    symbol: series.symbol,
    config: parsed.data,
    summary: { nObs: wf.realized.length, splitStart: wf.splitStart, splitEnd: wf.splitEnd },
    results: wf,
    durationMs: wf.totalRuntimeMs,
    dataSha256: series.sha256Raw,
  });
  res.json({ experiment: exp, walkForward: wf });
});

// ---------- SYNTHETIC STRESS TESTING ----------
app.get('/api/stress/scenarios', (_req, res) => {
  res.json({
    scenarios: [
      {
        id: 'gaussian_baseline',
        name: 'Gaussian Losses (Control)',
        distribution: 'gaussian',
        volatility: 0.012,
        tailDf: 30,
        gpdShape: 0.0,
        shiftMagnitude: 0,
        shiftVolMultiplier: 1.0,
        crossAssetCorr: 0.5,
        windowSize: 500,
      },
      {
        id: 'student_t_heavy',
        name: 'Heavy-Tailed Student-t (df=3.5)',
        distribution: 'student_t',
        volatility: 0.015,
        tailDf: 3.5,
        gpdShape: 0.28,
        shiftMagnitude: 0,
        shiftVolMultiplier: 1.0,
        crossAssetCorr: 0.65,
        windowSize: 500,
      },
      {
        id: 'gpd_extreme',
        name: 'GPD Pareto Tail (ξ=0.38)',
        distribution: 'gpd_heavy',
        volatility: 0.014,
        tailDf: 3.0,
        gpdShape: 0.38,
        shiftMagnitude: 0,
        shiftVolMultiplier: 1.0,
        crossAssetCorr: 0.6,
        windowSize: 500,
      },
      {
        id: 'regime_shock',
        name: 'Mid-Sample Regime & Volatility Shift',
        distribution: 'regime_shift',
        volatility: 0.012,
        tailDf: 4.0,
        gpdShape: 0.25,
        shiftMagnitude: 0.012,
        shiftVolMultiplier: 2.0,
        crossAssetCorr: 0.75,
        windowSize: 450,
      },
    ],
  });
});

const stressSchema = z.object({
  distribution: z.enum(['gaussian', 'student_t', 'gpd_heavy', 'regime_shift']).default('student_t'),
  nObservations: z.number().int().min(400).max(2000).default(1000),
  volatility: z.number().min(0.002).max(0.08).default(0.015),
  tailDf: z.number().min(2.5).max(30).default(3.5),
  gpdShape: z.number().min(0.05).max(0.75).default(0.3),
  shiftMagnitude: z.number().min(0).max(0.05).default(0.008),
  shiftVolMultiplier: z.number().min(1).max(4).default(1.8),
  crossAssetCorr: z.number().min(0).max(0.95).default(0.6),
  windowSize: z.number().int().min(200).max(800).default(450),
  seed: z.number().int().default(20270101),
});

app.post('/api/stress/run', (req, res) => {
  const parsed = stressSchema.safeParse(req.body ?? {});
  if (!parsed.success) return res.status(400).json({ error: 'Invalid stress scenario parameters' });
  const t0 = performance.now();
  const result = runSyntheticStressExperiment(parsed.data);
  const exp = saveExperiment({
    name: `Synthetic Stress (${parsed.data.distribution})`,
    type: 'synthetic',
    symbol: 'SYNTHETIC',
    config: parsed.data,
    summary: { distribution: parsed.data.distribution, nObservations: parsed.data.nObservations },
    results: result,
    durationMs: performance.now() - t0,
    seed: parsed.data.seed,
  });
  res.json({ experimentId: exp.id, ...result });
});

// ---------- EXPORTS ----------
function csvEscape(val: unknown): string {
  const s = val === null || val === undefined ? '' : String(val);
  if (s.includes(',') || s.includes('"') || s.includes('\n')) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

app.get('/api/export/csv', (req, res) => {
  const type = String(req.query.type || 'coverage');
  const symbol = String(req.query.symbol || '^NSEI');

  if (type === 'coverage') {
    const cov = getCoverageReport();
    const header = 'symbol,name,sector,group,provider,status,firstDate,lastDate,observations,missingObservations,missingPct,sha256Raw';
    const rows = cov.map((c) =>
      [c.symbol, c.name, c.sector, c.group, c.provider, c.status, c.firstDate, c.lastDate, c.observations, c.missingObservations, c.missingPct.toFixed(4), c.sha256Raw]
        .map(csvEscape)
        .join(',')
    );
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="tailrisk_coverage_report.csv"');
    return res.send([header, ...rows].join('\n'));
  }

  if (type === 'losses') {
    const found = resolveSeriesOr404(symbol, res);
    if (!found) return;
    const { series } = found;
    const header = 'date,adjClose,logReturn,loss,rollingVol20';
    const rows = series.returnDates.map((d, i) =>
      [d, series.adjClose[i + 1], series.returns[i], series.losses[i], series.rollingVol20[i] ?? '']
        .map(csvEscape)
        .join(',')
    );
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="tailrisk_${series.safeId}_losses.csv"`);
    return res.send([header, ...rows].join('\n'));
  }

  if (type === 'backtest') {
    const wf = getOrRunWalkForward({ symbol, windowSize: 500, testStartDate: '2021-01-01', refitInterval: 20, maxTestDays: 900 });
    if (!wf) return res.status(404).json({ error: 'Series unavailable' });
    const header = 'alpha,modelId,modelName,nObs,exceedances,exceedanceRate,expectedRate,kupiecLr,kupiecPValue,christoffersenCcPValue,quantileLoss,fz0Score,acerbiZ2,forecastStability';
    const rows = [...wf.metrics95, ...wf.metrics99].map((m: any) =>
      [m.alpha, m.modelId, m.modelName, m.nObs, m.exceedances, m.exceedanceRate, m.expectedRate, m.kupiecLr, m.kupiecPValue, m.christoffersenCcPValue, m.quantileLoss, m.fz0Score, m.acerbiZ2, m.forecastStability]
        .map(csvEscape)
        .join(',')
    );
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="tailrisk_${symbol.replace(/[^A-Z0-9]/g, '_')}_backtest.csv"`);
    return res.send([header, ...rows].join('\n'));
  }

  res.status(400).json({ error: `Unknown export type '${type}'.` });
});

app.get('/api/export/report', (req, res) => {
  const symbol = String(req.query.symbol || '^NSEI');
  const format = String(req.query.format || 'markdown');
  const found = resolveSeriesOr404(symbol, res);
  if (!found) return;
  const { series } = found;
  const wf = getOrRunWalkForward({ symbol: series.symbol, windowSize: 500, testStartDate: '2021-01-01', refitInterval: 20, maxTestDays: 900 });
  const lines: string[] = [
    `# TailRisk Lab — Empirical Research Report`,
    ``,
    `**Title:** Adaptive Extreme Value Learning for Tail Risk Estimation in Indian Equity Markets`,
    `**Asset:** ${series.name} (${series.symbol})`,
    `**Provider:** ${series.provider} (Yahoo Finance public chart endpoint; not an official exchange API)`,
    `**Coverage:** ${series.firstDate} to ${series.lastDate} (${series.observations} price observations)`,
    `**Raw Data SHA-256:** \`${series.sha256Raw}\``,
    `**Generated At:** ${new Date().toISOString()}`,
    ``,
    `## Descriptive Loss Statistics`,
    ``,
    `| Metric | Value |`,
    `|---|---:|`,
    `| Mean Daily Loss | ${(series.stats.meanLoss * 100).toFixed(4)}% |`,
    `| Daily Volatility (SD) | ${(series.stats.stdLoss * 100).toFixed(4)}% |`,
    `| Annualized Volatility | ${(series.stats.annualizedVol * 100).toFixed(2)}% |`,
    `| Loss Skewness | ${series.stats.skewnessLoss.toFixed(4)} |`,
    `| Excess Kurtosis | ${series.stats.excessKurtosisLoss.toFixed(4)} |`,
    `| Max Daily Loss | ${(series.stats.maxLoss * 100).toFixed(2)}% |`,
    `| Max Drawdown | ${(series.stats.maxDrawdown * 100).toFixed(2)}% |`,
    `| Empirical 95% Loss | ${(series.stats.q95Loss * 100).toFixed(3)}% |`,
    `| Empirical 99% Loss | ${(series.stats.q99Loss * 100).toFixed(3)}% |`,
    ``,
    `## Out-of-Sample Walk-Forward Evaluation (99% Confidence)`,
    ``,
    `Window: ${wf.windowSize} trading days · Refit interval: ${wf.refitInterval} days · Test period: ${wf.splitStart} to ${wf.splitEnd} (${wf.realized.length} forecast origins)`,
    ``,
    `| Model | Exc. | Exc. Rate | Kupiec p | CC p | Pinball Loss | FZ0 Score |`,
    `|---|---:|---:|---:|---:|---:|---:|`,
    ...wf.metrics99.map(
      (m: any) =>
        `| ${m.modelName} | ${m.exceedances} | ${(m.exceedanceRate * 100).toFixed(2)}% | ${m.kupiecPValue.toFixed(4)} | ${m.christoffersenCcPValue.toFixed(4)} | ${m.quantileLoss.toFixed(5)} | ${Number.isFinite(m.fz0Score) ? m.fz0Score.toFixed(4) : 'N/A'} |`
    ),
    ``,
    `## Methodological Notes & Limitations`,
    ``,
    `- Positive loss convention: $L_t = -\\log(P_t / P_{t-1})$.`,
    `- All models use strictly chronological training windows with zero look-ahead bias.`,
    `- Exponential adaptive forgetting ($w_i = \\lambda^{t-i}$) is distinct from certified machine unlearning.`,
    `- Non-significant Kupiec or Christoffersen p-values fail to reject H0 and do not prove true model specification.`,
    `- Fixed present-day asset universe introduces potential survivorship bias.`,
  ];

  const md = lines.join('\n');
  if (format === 'json') {
    return res.json({ symbol: series.symbol, markdown: md, stats: series.stats, metrics99: wf.metrics99, metrics95: wf.metrics95 });
  }
  res.setHeader('Content-Type', 'text/markdown; charset=utf-8');
  res.setHeader('Content-Disposition', `attachment; filename="tailrisk_${series.safeId}_report.md"`);
  res.send(md);
});

app.get('/api/export/figures', (req, res) => {
  res.json({
    available: ['loss_histogram', 'qq_plot', 'gpd_survival', 'mean_excess', 'var_backtest_timeseries', 'model_comparison_fz0'],
    note: 'Client-side SVG/PNG export available directly on every interactive chart in TailRisk Lab.',
  });
});

// ---------- RESEARCH ASSISTANT ----------
const assistantChatSchema = z.object({
  model: z.enum(['gemini-helium', 'gemini-3.5-flash-lite']).default('gemini-helium'),
  messages: z
    .array(
      z.object({
        role: z.enum(['user', 'assistant']),
        text: z.string().trim().min(1).max(8000),
      })
    )
    .min(1)
    .max(30),
  activeSymbol: z.string().trim().max(32).optional(),
});

app.post('/api/assistant/chat', async (req, res) => {
  const parsed = assistantChatSchema.safeParse(req.body ?? {});
  if (!parsed.success) {
    return res.status(400).json({ error: 'Invalid assistant chat payload.', details: parsed.error.issues });
  }
  try {
    const result = await runAssistantChat(parsed.data);
    if (result.updatedAssets) {
      wfCache.clear();
    }
    res.json(result);
  } catch (err: any) {
    const status = Number(err?.statusCode || err?.status || 502);
    const httpStatus = status >= 400 && status < 600 ? status : 502;
    console.error('[Assistant API Error]', err?.message || err);
    res.status(httpStatus).json({
      error: err?.message || 'Research assistant request failed.',
    });
  }
});

// ---------- LITERATURE, MANUSCRIPT & OPENAPI ----------
app.get('/api/research/citations', (_req, res) => {
  res.json({ citations: VERIFIED_CITATIONS });
});

app.get('/api/research/manuscript', (_req, res) => {
  const manuscriptPath = path.resolve(process.cwd(), 'data', 'metadata', 'manuscript_data.json');
  if (!fs.existsSync(manuscriptPath)) {
    return res.status(404).json({
      error: 'Manuscript bundle not found. Run npx tsx scripts/build_manuscript.ts to generate it.',
    });
  }
  try {
    const raw = fs.readFileSync(manuscriptPath, 'utf8');
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.send(raw);
  } catch (err: any) {
    res.status(500).json({ error: err?.message || 'Failed to read manuscript data.' });
  }
});

app.get('/api/export/manuscript', (req, res) => {
  const format = String(req.query.format || 'latex').toLowerCase();
  const manuscriptPath = path.resolve(process.cwd(), 'data', 'metadata', 'manuscript_data.json');
  if (!fs.existsSync(manuscriptPath)) {
    return res.status(404).json({ error: 'Manuscript bundle not yet generated.' });
  }
  const bundle = JSON.parse(fs.readFileSync(manuscriptPath, 'utf8'));
  const author = String(req.query.author || '').trim().slice(0, 120);
  const affiliation = String(req.query.affiliation || '').trim().slice(0, 160);
  const email = String(req.query.email || '').trim().slice(0, 120);

  if (format === 'markdown' || format === 'md') {
    let md: string = bundle.markdown || '';
    if (author) md = md.replace('[Author Name(s)]', author);
    if (affiliation) md = md.replace('[Department / Institution]', affiliation);
    if (email) md = md.replace('[Email Address]', email);
    res.setHeader('Content-Type', 'text/markdown; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="adaptive_evt_manuscript.md"');
    return res.send(md);
  }

  let tex: string = bundle.latex || '';
  const texEsc = (s: string) => s.replace(/\\/g, '\\textbackslash{}').replace(/([&%$#_{}])/g, '\\$1');
  if (author) tex = tex.replace('[Author Name(s)]', texEsc(author));
  if (affiliation) tex = tex.replace('[Department / Institution]', texEsc(affiliation));
  if (email) tex = tex.replace('[email@domain.edu]', texEsc(email));
  res.setHeader('Content-Type', 'application/x-tex; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="adaptive_evt_manuscript.tex"');
  return res.send(tex);
});

app.get('/api/openapi.json', (_req, res) => {
  res.json({
    openapi: '3.1.0',
    info: {
      title: 'TailRisk Lab Quantitative API',
      version: '1.0.0',
      description: 'REST API for market data pipelines, GPD-EVT diagnostics, Adaptive Pooled EVT forecasting, walk-forward backtesting, and synthetic stress testing.',
    },
    paths: {
      '/api/health': { get: { summary: 'System health and dataset availability' } },
      '/api/assets': { get: { summary: 'List primary, extended, and explanatory Indian market assets' } },
      '/api/data/coverage': { get: { summary: 'Dataset quality and coverage report with SHA-256 hashes' } },
      '/api/data/prices': { get: { summary: 'Adjusted price and drawdown time series' } },
      '/api/data/returns': { get: { summary: 'Daily log returns r_t = log(P_t / P_{t-1})' } },
      '/api/data/losses': { get: { summary: 'Daily loss series L_t = -r_t and summary moments' } },
      '/api/data/search': { get: { summary: 'Search online for equity, ETF, or index tickers via Yahoo Finance' } },
      '/api/data/add': { post: { summary: 'Download historical series for a verified ticker and persist to local universe' } },
      '/api/data/custom/{symbol}': { delete: { summary: 'Remove a custom user-added ticker from the dataset universe' } },
      '/api/data/refresh': { post: { summary: 'Download fresh historical data from Yahoo Finance into data/raw/' } },
      '/api/assistant/chat': { post: { summary: 'Multi-turn research assistant with Google Search grounding and live dataset/EVT tools' } },
      '/api/analysis/distribution': { post: { summary: 'Histogram, ECDF, normal Q-Q, and return-period statistics' } },
      '/api/analysis/gpd': { post: { summary: 'Fit Peaks-Over-Threshold GPD via MLE with block bootstrap CIs' } },
      '/api/analysis/mean-excess': { post: { summary: 'Mean excess diagnostic plot with 95% confidence bands' } },
      '/api/analysis/threshold': { post: { summary: 'Threshold stability curves across quantiles 0.85–0.98' } },
      '/api/models/available': { get: { summary: 'Catalog of 6 baseline models and Adaptive Pooled EVT' } },
      '/api/models/fit': { post: { summary: 'Fit a single risk model and return next-day VaR/ES forecast' } },
      '/api/models/forecast': { post: { summary: 'Compare next-day VaR/ES across all 7 models simultaneously' } },
      '/api/models/adaptive': { post: { summary: 'Full 5-stage Adaptive Pooled EVT diagnostics and rationale' } },
      '/api/backtest/run': { post: { summary: 'Execute zero-look-ahead walk-forward evaluation and persist run' } },
      '/api/backtest/results': { get: { summary: 'Retrieve cached or freshly computed walk-forward metrics' } },
      '/api/experiments': { get: { summary: 'List saved experiment registry entries' } },
      '/api/experiments/run': { post: { summary: 'Run Ablation Suite A–H or walk-forward experiment' } },
      '/api/stress/scenarios': { get: { summary: 'List predefined synthetic ground-truth stress scenarios' } },
      '/api/stress/run': { post: { summary: 'Run synthetic stress experiment with known analytical VaR_99' } },
      '/api/export/csv': { get: { summary: 'Export coverage, losses, or backtest table as CSV' } },
      '/api/export/report': { get: { summary: 'Export reproducible Markdown or JSON research report' } },
      '/api/research/manuscript': { get: { summary: 'Retrieve full verified manuscript JSON bundle with cross-asset tables and figure series' } },
      '/api/export/manuscript': { get: { summary: 'Download submission-ready LaTeX (.tex) or Markdown (.md) manuscript' } },
    },
  });
});

// Express error handler (never leaks stack traces)
app.use((err: Error, _req: Request, res: Response, _next: NextFunction) => {
  console.error('[API Error]', err.message);
  res.status(500).json({ error: 'Internal quantitative engine error.' });
});

async function startServer() {
  const port = Number(process.env.PORT || 3000);
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(`TailRisk Lab server listening on http://localhost:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
