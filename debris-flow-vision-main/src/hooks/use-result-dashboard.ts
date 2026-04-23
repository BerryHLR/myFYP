import { useEffect, useMemo, useState } from "react";
import {
  fetchManifest,
  fetchResultBundle,
  formatModelName,
  getChannelLabel,
  getChannelMetrics,
  getChannelScales,
  type MetricSet,
  type ResultBundle,
  type ResultManifest,
} from "@/lib/model-results";

export interface RunComparisonRow {
  runId: string;
  label: string;
  model: string;
  featureSet: string;
  generatedAt?: string | null;
  overallMetrics?: MetricSet;
}

const FEATURE_SET_ORDER = ["feature-33", "feature-19"];
const MODEL_LABEL_PRIORITY = [
  "baseline convlstm",
  "residual convlstm",
  "residual transformer",
  "residual u-net",
  "residual swin-unet",
  "simple convlstm",
  "interesting convlstm",
];
const PRIMARY_RUN_IDS = [
  "baseline-convlstm-33",
  "residual-convlstm-33",
  "residual-transformer-33",
  "residual-unet-33",
  "residual-swin-unet-33",
];

export function useResultDashboard() {
  const [manifest, setManifest] = useState<ResultManifest | null>(null);
  const [bundle, setBundle] = useState<ResultBundle | null>(null);
  const [sample, setSample] = useState("");
  const [featureSet, setFeatureSet] = useState("");
  const [runId, setRunId] = useState("");
  const [channel, setChannel] = useState("");
  const [comparisonRows, setComparisonRows] = useState<RunComparisonRow[]>([]);
  const [isLoadingManifest, setIsLoadingManifest] = useState(true);
  const [isLoadingBundle, setIsLoadingBundle] = useState(false);
  const [isLoadingComparisons, setIsLoadingComparisons] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let isActive = true;

    async function loadManifestData() {
      setIsLoadingManifest(true);
      setError(null);

      try {
        const nextManifest = normalizeManifest(await fetchManifest());
        if (!isActive) {
          return;
        }

        setManifest(nextManifest);

        if (nextManifest.runs.length > 0) {
          const preferredFeatureSet = pickPreferredFeatureSet(nextManifest.runs.map((run) => run.featureSet));
          setFeatureSet(preferredFeatureSet);
          setRunId((currentValue) =>
            nextManifest.runs.some((run) => run.id === currentValue)
              ? currentValue
              : nextManifest.runs.find((run) => run.featureSet === preferredFeatureSet)?.id ?? nextManifest.runs[0].id,
          );
        } else {
          setFeatureSet("");
          setRunId("");
        }
      } catch (loadError) {
        if (isActive) {
          setError(loadError instanceof Error ? loadError.message : "Failed to load the results manifest.");
        }
      } finally {
        if (isActive) {
          setIsLoadingManifest(false);
        }
      }
    }

    loadManifestData();

    return () => {
      isActive = false;
    };
  }, []);

  const featureSetOptions = useMemo(() => {
    if (!manifest?.runs.length) {
      return [];
    }

    const uniqueFeatureSets = Array.from(new Set(manifest.runs.map((run) => run.featureSet)));
    uniqueFeatureSets.sort(compareFeatureSets);

    return uniqueFeatureSets.map((id) => ({
      id,
      label: formatFeatureSetLabel(id),
    }));
  }, [manifest]);

  const runsForFeatureSet = useMemo(() => {
    const runs = manifest?.runs.filter((run) => run.featureSet === featureSet) ?? [];
    return [...runs].sort(compareRuns);
  }, [manifest, featureSet]);

  useEffect(() => {
    if (!runsForFeatureSet.length) {
      return;
    }

    if (!runsForFeatureSet.some((run) => run.id === runId)) {
      setRunId(runsForFeatureSet[0].id);
    }
  }, [runsForFeatureSet, runId]);

  const selectedRun =
    runsForFeatureSet.find((run) => run.id === runId) ??
    runsForFeatureSet[0] ??
    manifest?.runs[0] ??
    null;

  useEffect(() => {
    let isActive = true;

    async function loadRunBundle() {
      if (!selectedRun) {
        setBundle(null);
        return;
      }

      setIsLoadingBundle(true);
      setError(null);

      try {
        const nextBundle = await fetchResultBundle(selectedRun);
        if (!isActive) {
          return;
        }

        setBundle(nextBundle);
      } catch (loadError) {
        if (isActive) {
          setBundle(null);
          setError(loadError instanceof Error ? loadError.message : "Failed to load the selected result bundle.");
        }
      } finally {
        if (isActive) {
          setIsLoadingBundle(false);
        }
      }
    }

    loadRunBundle();

    return () => {
      isActive = false;
    };
  }, [selectedRun]);

  useEffect(() => {
    let isActive = true;

    async function loadComparisonRows() {
      if (!runsForFeatureSet.length) {
        setComparisonRows([]);
        return;
      }

      setIsLoadingComparisons(true);

      try {
        const settledBundles = await Promise.allSettled(
          runsForFeatureSet.map(async (run) => ({
            run,
            bundle: await fetchResultBundle(run),
          })),
        );

        if (!isActive) {
          return;
        }

        const rows: RunComparisonRow[] = settledBundles.map((item, index) => {
          const fallbackRun = runsForFeatureSet[index];

          if (item.status === "fulfilled") {
            const run = item.value.run;
            const loadedBundle = item.value.bundle;
            return {
              runId: run.id,
              label: run.label,
              model: run.model,
              featureSet: run.featureSet,
              generatedAt: loadedBundle.generatedAt,
              overallMetrics: loadedBundle.summary?.overallMetrics,
            };
          }

          return {
            runId: fallbackRun.id,
            label: fallbackRun.label,
            model: fallbackRun.model,
            featureSet: fallbackRun.featureSet,
          };
        });

        setComparisonRows(rows.sort(compareComparisonRows));
      } finally {
        if (isActive) {
          setIsLoadingComparisons(false);
        }
      }
    }

    loadComparisonRows();

    return () => {
      isActive = false;
    };
  }, [runsForFeatureSet]);

  useEffect(() => {
    if (!bundle) {
      setSample("");
      setChannel("");
      return;
    }

    if (!bundle.samples.some((item) => item.id === sample)) {
      setSample(bundle.samples[0]?.id ?? "");
    }

    const preferredChannel = bundle.preferredChannel ?? bundle.channels[0]?.id ?? "";
    if (!bundle.channels.some((item) => item.id === channel)) {
      setChannel(preferredChannel);
    }
  }, [bundle, sample, channel]);

  const selectedSample =
    bundle?.samples.find((item) => item.id === sample) ?? bundle?.samples[0];
  const selectedChannel =
    bundle?.channels.find((item) => item.id === channel)?.id ??
    bundle?.preferredChannel ??
    bundle?.channels[0]?.id;
  const selectedChannelLabel = getChannelLabel(bundle?.channels ?? [], selectedChannel);
  const selectedChannelMetrics = getChannelMetrics(selectedSample, selectedChannel);
  const selectedChannelScales = getChannelScales(selectedSample, selectedChannel);
  const imageCacheKey = bundle?.generatedAt ?? manifest?.generatedAt ?? null;
  const modelOptions = runsForFeatureSet.map((run) => ({
    id: run.id,
    label: formatModelOptionLabel(run),
  }));
  const isLoading = isLoadingManifest || isLoadingBundle;
  const hasSamples = Boolean(bundle?.samples.length);
  return {
    manifest,
    bundle,
    sample,
    setSample,
    featureSet,
    setFeatureSet,
    runId,
    setRunId,
    channel,
    setChannel,
    comparisonRows,
    isLoadingManifest,
    isLoadingBundle,
    isLoadingComparisons,
    isLoading,
    error,
    selectedRun,
    selectedSample,
    selectedChannel,
    selectedChannelLabel,
    selectedChannelMetrics,
    selectedChannelScales,
    imageCacheKey,
    featureSetOptions,
    modelOptions,
    hasSamples,
  };
}

function formatFeatureSetLabel(featureSet: string) {
  if (featureSet === "feature-33") {
    return "Debris Flow";
  }

  return featureSet.replace("feature-", "Feature ").replace(/-/g, " ");
}

function formatModelOptionLabel(run: ResultManifest["runs"][number]) {
  return run.label?.trim() || formatModelName(run.model);
}

function normalizeManifest(manifest: ResultManifest): ResultManifest {
  const dedupedRuns = Array.from(
    new Map(manifest.runs.map((run) => [run.id, run])).values(),
  );
  const availableRunIds = new Set(dedupedRuns.map((run) => run.id));
  const hasFullPrimaryRunSet = PRIMARY_RUN_IDS.every((runId) => availableRunIds.has(runId));

  const filteredRuns = hasFullPrimaryRunSet
    ? dedupedRuns.filter((run) => PRIMARY_RUN_IDS.includes(run.id))
    : dedupedRuns;

  return {
    ...manifest,
    runs: filteredRuns.sort(compareRuns),
  };
}

function compareFeatureSets(left: string, right: string) {
  const leftIndex = FEATURE_SET_ORDER.indexOf(left);
  const rightIndex = FEATURE_SET_ORDER.indexOf(right);

  const normalizedLeftIndex = leftIndex === -1 ? FEATURE_SET_ORDER.length : leftIndex;
  const normalizedRightIndex = rightIndex === -1 ? FEATURE_SET_ORDER.length : rightIndex;

  if (normalizedLeftIndex !== normalizedRightIndex) {
    return normalizedLeftIndex - normalizedRightIndex;
  }

  return left.localeCompare(right);
}

function pickPreferredFeatureSet(featureSets: string[]) {
  const uniqueFeatureSets = Array.from(new Set(featureSets));
  uniqueFeatureSets.sort(compareFeatureSets);
  return uniqueFeatureSets[0] ?? "";
}

function compareRuns(
  left: ResultManifest["runs"][number],
  right: ResultManifest["runs"][number],
) {
  const featureSetComparison = compareFeatureSets(left.featureSet, right.featureSet);
  if (featureSetComparison !== 0) {
    return featureSetComparison;
  }

  const leftPriority = getRunPriority(left);
  const rightPriority = getRunPriority(right);

  if (leftPriority !== rightPriority) {
    return leftPriority - rightPriority;
  }

  return left.label.localeCompare(right.label) || left.id.localeCompare(right.id);
}

function compareComparisonRows(left: RunComparisonRow, right: RunComparisonRow) {
  const leftRun: ResultManifest["runs"][number] = {
    id: left.runId,
    label: left.label,
    model: left.model,
    featureSet: left.featureSet,
    resultsPath: "",
  };
  const rightRun: ResultManifest["runs"][number] = {
    id: right.runId,
    label: right.label,
    model: right.model,
    featureSet: right.featureSet,
    resultsPath: "",
  };

  return compareRuns(leftRun, rightRun);
}

function getRunPriority(run: ResultManifest["runs"][number]) {
  const normalizedLabel = run.label.trim().toLowerCase();
  const priority = MODEL_LABEL_PRIORITY.findIndex((label) => normalizedLabel.includes(label));
  return priority === -1 ? MODEL_LABEL_PRIORITY.length : priority;
}
