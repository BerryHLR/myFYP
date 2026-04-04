export interface MetricSet {
  mae: number;
  mse?: number | null;
  rmse?: number | null;
  r2?: number | null;
  correlation?: number | null;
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
  channelMetrics?: Record<string, MetricSet>;
  sampleDirectory: string;
  notes?: string[];
}

export interface ResultBundle {
  runId: string;
  label: string;
  featureSet: string;
  model: string;
  generatedAt?: string | null;
  modelFile?: string;
  sourceDataset?: string;
  grid: {
    height: number;
    width: number;
  };
  temporalWindowHours: number;
  preferredChannel?: string;
  channels: ChannelDescriptor[];
  sampleViews: SampleViewDescriptor[];
  errorFilename: string;
  summary?: {
    selectionRule?: string;
    totalTestSamples?: number;
    exportedSamples?: number;
    overallMetrics?: MetricSet;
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
  return fetchJson<ResultManifest>("/model-results/manifest.json");
}

export async function fetchResultBundle(run: ResultManifestRun) {
  return fetchJson<ResultBundle>(run.resultsPath);
}

export function getHeatmapImagePath(
  sample: SampleResult,
  channelId: string,
  filename: string,
) {
  return `${sample.sampleDirectory}/${channelId}/${filename}`;
}

export function getErrorImagePath(
  sample: SampleResult,
  channelId: string,
  errorFilename: string,
) {
  return getHeatmapImagePath(sample, channelId, errorFilename);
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

export function formatMetric(value: number | null | undefined, digits = 4) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "-";
  }

  return value.toFixed(digits);
}
