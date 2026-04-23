export interface MetricSet {
  mae: number;
  mse?: number | null;
  rmse?: number | null;
  r2?: number | null;
  correlation?: number | null;
  ssim?: number | null;
  lpips?: number | null;
  psnr?: number | null;
}

export interface HeatmapScale {
  min: number;
  max: number;
  cmap: string;
  label?: string;
}

export interface ChannelScaleSet {
  input?: HeatmapScale;
  output?: HeatmapScale;
  predictionError?: HeatmapScale;
  baselineError?: HeatmapScale;
}

export interface ChannelDescriptor {
  id: string;
  label: string;
}

export interface SampleViewDescriptor {
  id: string;
  label: string;
  filename: string;
}

export interface SampleResult {
  id: string;
  label: string;
  rank: number;
  sourceIndex: number;
  metrics: MetricSet;
  baselineMetrics?: MetricSet;
  channelMetrics?: Record<string, MetricSet>;
  channelBaselineMetrics?: Record<string, MetricSet>;
  channelScales?: Record<string, ChannelScaleSet>;
  sampleDirectory: string;
  notes?: string[];
}

export interface ResultBundle {
  runId: string;
  label: string;
  featureSet: string;
  model: string;
  predictionMode?: string;
  generatedAt?: string | null;
  modelFile?: string;
  statsFile?: string | null;
  sourceDataset?: string;
  grid: {
    height: number;
    width: number;
  };
  temporalWindowHours: number;
  preferredChannel?: string;
  channels: ChannelDescriptor[];
  sampleViews: SampleViewDescriptor[];
  baselineLabel?: string;
  errorFilename: string;
  baselineErrorFilename?: string;
  summary?: {
    selectionRule?: string;
    totalTestSamples?: number;
    exportedSamples?: number;
    overallMetrics?: MetricSet;
    baselineMetrics?: MetricSet;
    notes?: string[];
  };
  samples: SampleResult[];
}

export interface ResultManifestRun {
  id: string;
  label: string;
  featureSet: string;
  model: string;
  resultsPath: string;
}

export interface ResultManifest {
  generatedAt?: string | null;
  runs: ResultManifestRun[];
}

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(path, {
    headers: {
      "Cache-Control": "no-cache",
    },
  });

  if (!response.ok) {
    throw new Error(`Failed to load ${path} (${response.status})`);
  }

  return response.json() as Promise<T>;
}

export async function fetchManifest() {
  const candidatePaths = [
    "/model-results/manifest.json",
    "/models/manifest.json",
  ];

  let lastError: Error | null = null;

  for (const path of candidatePaths) {
    try {
      return await fetchJson<ResultManifest>(path);
    } catch (error) {
      lastError = error instanceof Error ? error : new Error(String(error));
    }
  }

  throw (
    lastError ??
    new Error("Failed to load manifest from /model-results/manifest.json or /models/manifest.json.")
  );
}

export async function fetchResultBundle(run: ResultManifestRun) {
  return fetchJson<ResultBundle>(run.resultsPath);
}

export function getHeatmapImagePath(
  sample: SampleResult,
  channelId: string,
  filename: string,
  cacheKey?: string | null,
) {
  const basePath = `${sample.sampleDirectory}/${channelId}/${filename}`;
  return cacheKey ? `${basePath}?v=${encodeURIComponent(cacheKey)}` : basePath;
}

export function getErrorImagePath(
  sample: SampleResult,
  channelId: string,
  errorFilename: string,
  cacheKey?: string | null,
) {
  return getHeatmapImagePath(sample, channelId, errorFilename, cacheKey);
}

export function getChannelLabel(
  channels: ChannelDescriptor[],
  channelId: string | undefined,
) {
  return channels.find((channel) => channel.id === channelId)?.label ?? channelId ?? "-";
}

export function getChannelMetrics(
  sample: SampleResult | undefined,
  channelId: string | undefined,
) {
  if (!sample || !channelId || !sample.channelMetrics) {
    return undefined;
  }

  return sample.channelMetrics[channelId];
}

export function getChannelScales(
  sample: SampleResult | undefined,
  channelId: string | undefined,
) {
  if (!sample || !channelId || !sample.channelScales) {
    return undefined;
  }

  return sample.channelScales[channelId];
}

export function formatMetric(value: number | null | undefined, digits = 4) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "-";
  }

  return value.toFixed(digits);
}

export function formatModelName(value: string | null | undefined) {
  if (!value) {
    return "Model";
  }

  const normalizedValue = value.trim().toLowerCase();

  if (normalizedValue === "convlstm") {
    return "ConvLSTM";
  }

  if (normalizedValue === "transformer") {
    return "Transformer";
  }

  if (normalizedValue === "unet" || normalizedValue === "u-net") {
    return "U-Net";
  }

  if (normalizedValue === "swin-unet" || normalizedValue === "swin_unet") {
    return "Swin-UNet";
  }

  return value
    .replace(/[-_]+/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}
