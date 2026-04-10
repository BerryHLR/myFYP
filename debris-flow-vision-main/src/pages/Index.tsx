import { useEffect, useState } from "react";
import ControlSidebar from "@/components/ControlSidebar";
import SampleSummaryBanner from "@/components/SampleSummaryBanner";
import HeatmapCanvas from "@/components/HeatmapCanvas";
import MetricsPanel from "@/components/MetricsPanel";
import { useResultDashboard } from "@/hooks/use-result-dashboard";
import {
  calculateImprovement,
  formatMetric,
  formatModelName,
  getErrorImagePath,
  getHeatmapImagePath,
} from "@/lib/model-results";

export default function Index() {
  const {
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
  } = useResultDashboard();
  const overallImprovement = calculateImprovement(
    selectedSample?.metrics.mae,
    selectedSample?.baselineMetrics?.mae,
  );
  const selectedModelLabel = formatModelName(bundle?.model ?? selectedRun?.model);

  return (
    <div className="flex min-h-screen">
      <ControlSidebar
        sample={sample}
        setSample={setSample}
        featureSet={featureSet}
        setFeatureSet={setFeatureSet}
        runId={runId}
        setRunId={setRunId}
        channel={channel}
        setChannel={setChannel}
        featureSetOptions={featureSetOptions}
        modelOptions={modelOptions}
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
              Debris Flow Analysis - Exported Forecast Dashboard
            </p>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-[10px] font-mono text-muted-foreground bg-muted px-2.5 py-1 rounded-full uppercase tracking-wider">
              {selectedModelLabel}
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
              title="Loading model results"
              description="Reading the exported manifest and sample bundle now."
            />
          ) : null}

          {!isLoading && !hasSamples ? (
            <StatusCard
              title="No exported samples found"
              description="Run scripts/export_convlstm_results.py after placing your model and processed dataset files. The frontend now expects real exported results instead of seeded fake data."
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
                        ? getHeatmapImagePath(
                            selectedSample,
                            selectedChannel,
                            panel.filename,
                            imageCacheKey,
                          )
                        : undefined
                    }
                    label={panel.label}
                    alt={`${selectedSample?.label ?? "Sample"} ${selectedChannelLabel} ${panel.label}`}
                    emptyMessage="Export this sample to view the real heatmap."
                    scale={
                      panel.id === "input_tminus2" || panel.id === "input_tminus1"
                        ? selectedChannelScales?.input
                        : selectedChannelScales?.output
                    }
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
              <div className="lg:col-span-2 grid grid-cols-1 xl:grid-cols-2 gap-4">
                <div className="bg-card rounded-lg border border-border p-4">
                  <HeatmapCanvas
                    src={
                      selectedSample && selectedChannel
                        ? getErrorImagePath(
                            selectedSample,
                            selectedChannel,
                            bundle?.errorFilename ?? "absolute_error.png",
                            imageCacheKey,
                          )
                        : undefined
                    }
                    label="Absolute Spatial Error (Prediction vs. Ground Truth)"
                    alt={`${selectedSample?.label ?? "Sample"} ${selectedChannelLabel} absolute error`}
                    emptyMessage="Export the absolute error heatmap to view this panel."
                    scale={selectedChannelScales?.predictionError}
                  />
                </div>
                <div className="bg-card rounded-lg border border-border p-4">
                  <HeatmapCanvas
                    src={
                      selectedSample && selectedChannel
                        ? getErrorImagePath(
                            selectedSample,
                            selectedChannel,
                            bundle?.baselineErrorFilename ?? "baseline_error.png",
                            imageCacheKey,
                          )
                        : undefined
                    }
                    label={`${bundle?.baselineLabel ?? "T-1 Persistence Baseline"} Error`}
                    alt={`${selectedSample?.label ?? "Sample"} ${selectedChannelLabel} baseline absolute error`}
                    emptyMessage="Export the baseline error heatmap to compare against T-1."
                    scale={selectedChannelScales?.baselineError}
                  />
                  <p className="mt-3 text-[10px] font-mono text-muted-foreground">
                    {overallImprovement
                      ? overallImprovement.isBetter
                        ? `Model MAE is lower than T-1 by ${formatMetric(overallImprovement.absolute)} (${overallImprovement.percent?.toFixed(1)}%).`
                        : `Model MAE is higher than T-1 by ${formatMetric(Math.abs(overallImprovement.absolute))} (${Math.abs(overallImprovement.percent ?? 0).toFixed(1)}%).`
                      : "Baseline comparison will appear after the bundle exports T-1 metrics."}
                  </p>
                </div>
              </div>
              <div className="bg-card rounded-lg border border-border p-4">
                <MetricsPanel
                  overallMetrics={selectedSample?.metrics}
                  baselineOverallMetrics={selectedSample?.baselineMetrics}
                  channelMetrics={selectedChannelMetrics}
                  channelBaselineMetrics={selectedChannelBaselineMetrics}
                  channelLabel={selectedChannelLabel}
                  baselineLabel={bundle?.baselineLabel}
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
