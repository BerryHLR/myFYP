import { useEffect, useMemo, useState } from "react";
import {
  fetchManifest,
  fetchResultBundle,
  formatModelName,
  getChannelBaselineMetrics,
  getChannelLabel,
  getChannelMetrics,
  getChannelScales,
  type DistributionSampleResult,
  type ResultBundle,
  type ResultManifest,
} from "@/lib/model-results";

export function useResultDashboard() {
  const [manifest, setManifest] = useState<ResultManifest | null>(null);
  const [bundle, setBundle] = useState<ResultBundle | null>(null);
  const [sample, setSample] = useState("");
  const [featureSet, setFeatureSet] = useState("");
  const [runId, setRunId] = useState("");
  const [channel, setChannel] = useState("");
  const [isLoadingManifest, setIsLoadingManifest] = useState(true);
  const [isLoadingBundle, setIsLoadingBundle] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let isActive = true;

    async function loadManifestData() {
      setIsLoadingManifest(true);
      setError(null);

      try {
        const nextManifest = await fetchManifest();
        if (!isActive) {
          return;
        }

        setManifest(nextManifest);
        if (nextManifest.runs.length > 0) {
          setFeatureSet((currentValue) => currentValue || nextManifest.runs[0].featureSet);
          setRunId((currentValue) => currentValue || nextManifest.runs[0].id);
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

  const runsForFeatureSet = useMemo(
    () => manifest?.runs.filter((run) => run.featureSet === featureSet) ?? [],
    [manifest, featureSet],
  );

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
  const selectedChannelBaselineMetrics = getChannelBaselineMetrics(selectedSample, selectedChannel);
  const selectedChannelScales = getChannelScales(selectedSample, selectedChannel);
  const imageCacheKey = bundle?.generatedAt ?? manifest?.generatedAt ?? null;
  const featureSetOptions = useMemo(() => {
    if (!manifest) {
      return [];
    }

    const seen = new Set<string>();

    return manifest.runs.flatMap((run) => {
      if (seen.has(run.featureSet)) {
        return [];
      }

      seen.add(run.featureSet);
      return [{
        id: run.featureSet,
        label: formatFeatureSetLabel(run.featureSet),
      }];
    });
  }, [manifest]);
  const modelOptions = runsForFeatureSet.map((run) => ({
    id: run.id,
    label: formatModelOptionLabel(run),
  }));
  const isLoading = isLoadingManifest || isLoadingBundle;
  const hasSamples = Boolean(bundle?.samples.length);
  const distributionSamples: DistributionSampleResult[] = useMemo(
    () => bundle?.distributionSamples ?? bundle?.samples ?? [],
    [bundle],
  );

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
    isLoadingManifest,
    isLoadingBundle,
    isLoading,
    error,
    selectedRun,
    selectedSample,
    selectedChannel,
    selectedChannelLabel,
    selectedChannelMetrics,
    selectedChannelBaselineMetrics,
    selectedChannelScales,
    imageCacheKey,
    featureSetOptions,
    modelOptions,
    hasSamples,
    distributionSamples,
  };
}

function formatFeatureSetLabel(featureSet: string) {
  return featureSet.replace("feature-", "Features ").replace(/-/g, " ");
}

function formatModelOptionLabel(run: ResultManifest["runs"][number]) {
  const modelLabel = formatModelName(run.model);

  if (!run.label) {
    return modelLabel;
  }

  const normalizedLabel = run.label.trim().toLowerCase();
  const normalizedModelLabel = modelLabel.toLowerCase();

  if (normalizedLabel.includes(normalizedModelLabel)) {
    return run.label;
  }

  return `${modelLabel} - ${run.label}`;
}
