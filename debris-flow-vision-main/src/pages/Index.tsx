import { useEffect, useState } from "react";
import ControlSidebar from "@/components/ControlSidebar";
import SampleSummaryBanner from "@/components/SampleSummaryBanner";
import HeatmapCanvas from "@/components/HeatmapCanvas";
import MetricsPanel from "@/components/MetricsPanel";
import {
  fetchManifest,
  fetchResultBundle,
  formatMetric,
  getChannelLabel,
  getChannelMetrics,
  getErrorImagePath,
  getHeatmapImagePath,
  type ResultBundle,
  type ResultManifest,
} from "@/lib/model-results";

export default function Index() {
  const [manifest, setManifest] = useState<ResultManifest | null>(null);
  const [bundle, setBundle] = useState<ResultBundle | null>(null);
  const [sample, setSample] = useState("");
  const [featureSet, setFeatureSet] = useState("");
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

  const selectedRun =
    manifest?.runs.find((run) => run.featureSet === featureSet) ??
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
  const featureSetOptions = manifest?.runs.map((run) => ({
    id: run.featureSet,
    label: run.label,
  })) ?? [];
  const isLoading = isLoadingManifest || isLoadingBundle;
  const hasSamples = Boolean(bundle?.samples.length);

  return (
    <div className="flex min-h-screen">
      <ControlSidebar
        sample={sample}
        setSample={setSample}
        featureSet={featureSet}
        setFeatureSet={setFeatureSet}
        channel={channel}
        setChannel={setChannel}
        featureSetOptions={featureSetOptions}
        samples={bundle?.samples ?? []}
        channels={bundle?.channels ?? []}
        gridHeight={bundle?.grid.height}
        gridWidth={bundle?.grid.width}
        temporalWindowHours={bundle?.temporalWindowHours}
        generatedAt={bundle?.generatedAt ?? manifest?.generatedAt}
      />

      <main className="flex-1 flex flex-col min-w-0 overflow-y-auto">
        <header className="border-b border-border bg-card px-6 py-4 flex items-center justify-between shrink-0">
          <div>
            <h1 className="text-lg font-semibold text-foreground tracking-tight">
              Extreme Weather Prediction Vision
            </h1>
            <p className="text-xs text-muted-foreground font-mono mt-0.5">
              Debris Flow Analysis - Exported ConvLSTM Forecast Dashboard
            </p>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-[10px] font-mono text-muted-foreground bg-muted px-2.5 py-1 rounded-full uppercase tracking-wider">
              ConvLSTM
            </span>
            <span className="text-[10px] font-mono text-muted-foreground bg-muted px-2.5 py-1 rounded-full uppercase tracking-wider">
              {selectedRun?.label ?? "No Run Loaded"}
            </span>
          </div>
        </header>

        <div className="flex-1 p-6 flex flex-col gap-6">
          <SampleSummaryBanner
            sample={selectedSample}
            runLabel={bundle?.label}
            overallMetrics={bundle?.summary?.overallMetrics}
            selectionRule={bundle?.summary?.selectionRule}
          />

          {error ? (
            <StatusCard
              title="Result bundle could not be loaded"
              description={error}
            />
          ) : null}

          {isLoading ? (
            <StatusCard
              title="Loading ConvLSTM results"
              description="Reading the exported manifest and sample bundle now."
            />
          ) : null}

          {!isLoading && !hasSamples ? (
            <StatusCard
              title="No exported samples found"
              description="Run scripts/export_convlstm_results.py after placing your .h5 model and processed dataset files. The frontend now expects real exported results instead of seeded fake data."
            />
          ) : null}

          <section>
            <h2 className="text-xs font-mono text-muted-foreground uppercase tracking-widest mb-3">
              Spatiotemporal Heatmap Sequence
            </h2>
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              {(bundle?.sampleViews ?? []).map((panel) => (
                <div key={panel.label} className="bg-card rounded-lg border border-border p-3">
                  <HeatmapCanvas
                    src={
                      selectedSample && selectedChannel
                        ? getHeatmapImagePath(selectedSample, selectedChannel, panel.filename)
                        : undefined
                    }
                    label={panel.label}
                    alt={`${selectedSample?.label ?? "Sample"} ${selectedChannelLabel} ${panel.label}`}
                    emptyMessage="Export this sample to view the real heatmap."
                  />
                </div>
              ))}
            </div>
          </section>

          <section>
            <h2 className="text-xs font-mono text-muted-foreground uppercase tracking-widest mb-3">
              Prediction Error Analysis
            </h2>
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="lg:col-span-2 bg-card rounded-lg border border-border p-4">
                <HeatmapCanvas
                  src={
                    selectedSample && selectedChannel
                      ? getErrorImagePath(
                          selectedSample,
                          selectedChannel,
                          bundle?.errorFilename ?? "absolute_error.png",
                        )
                      : undefined
                  }
                  label="Absolute Spatial Error (Prediction vs. Ground Truth)"
                  alt={`${selectedSample?.label ?? "Sample"} ${selectedChannelLabel} absolute error`}
                  emptyMessage="Export the absolute error heatmap to view this panel."
                />
                <div className="flex justify-center mt-3 gap-4">
                  <LegendItem color="hsl(55, 90%, 65%)" label="Low Error" />
                  <LegendItem color="hsl(24, 90%, 60%)" label="Medium Error" />
                  <LegendItem color="hsl(0, 70%, 45%)" label="High Error" />
                </div>
              </div>
              <div className="bg-card rounded-lg border border-border p-4">
                <MetricsPanel
                  overallMetrics={selectedSample?.metrics}
                  channelMetrics={selectedChannelMetrics}
                  channelLabel={selectedChannelLabel}
                  footer={
                    bundle?.summary?.selectionRule
                      ? `${bundle.summary.selectionRule} Current sample MAE: ${formatMetric(selectedSample?.metrics.mae)}.`
                      : undefined
                  }
                />
              </div>
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}

function LegendItem({ color, label }: { color: string; label: string }) {
  return (
    <div className="flex items-center gap-1.5">
      <div className="w-3 h-3 rounded-sm" style={{ backgroundColor: color }} />
      <span className="text-[10px] font-mono text-muted-foreground">{label}</span>
    </div>
  );
}

function StatusCard({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <div className="rounded-lg border border-border bg-card p-4">
      <p className="text-sm font-semibold text-foreground">{title}</p>
      <p className="text-xs text-muted-foreground mt-1">{description}</p>
    </div>
  );
}
