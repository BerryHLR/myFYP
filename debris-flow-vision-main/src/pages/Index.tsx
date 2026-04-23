import { useEffect, useState } from "react";
import ControlSidebar from "@/components/ControlSidebar";
import SampleSummaryBanner from "@/components/SampleSummaryBanner";
import HeatmapCanvas from "@/components/HeatmapCanvas";
import MetricsPanel from "@/components/MetricsPanel";
import { useResultDashboard } from "@/hooks/use-result-dashboard";
import { ChevronDown } from "lucide-react";
import {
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
    selectedChannelScales,
    imageCacheKey,
    featureSetOptions,
    modelOptions,
    hasSamples,
    comparisonRows,
    isLoadingComparisons,
  } = useResultDashboard();
  const [isComparisonOpen, setIsComparisonOpen] = useState(true);
  const selectedModelLabel = formatModelName(bundle?.model ?? selectedRun?.model);
  const selectedWeatherEvent =
    featureSetOptions.find((option) => option.id === featureSet)?.label ?? "Weather Event";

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
              {selectedWeatherEvent} Feature Prediction
            </h1>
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
          <section>
            <div className="rounded-lg border border-border bg-card">
              <button
                type="button"
                onClick={() => setIsComparisonOpen((currentValue) => !currentValue)}
                className="flex w-full items-center justify-between px-4 py-4 text-left"
                aria-expanded={isComparisonOpen}
                aria-controls="model-comparison-overview"
              >
                <h2 className="text-xs font-mono text-muted-foreground uppercase tracking-widest">
                  Model Comparison Overview
                </h2>
                <ChevronDown
                  className={`h-4 w-4 text-muted-foreground transition-transform ${
                    isComparisonOpen ? "rotate-0" : "-rotate-90"
                  }`}
                />
              </button>

              <div
                id="model-comparison-overview"
                className={`${isComparisonOpen ? "block" : "hidden"} overflow-x-auto border-t border-border`}
              >
                <table className="min-w-full text-sm">
                  <thead className="bg-muted/40 border-b border-border">
                    <tr className="text-left text-xs uppercase tracking-wider text-muted-foreground">
                      <th className="px-4 py-3">Model</th>
                      <th className="px-4 py-3">MAE</th>
                      <th className="px-4 py-3">RMSE</th>
                      <th className="px-4 py-3">SSIM</th>
                      <th className="px-4 py-3">LPIPS</th>
                    </tr>
                  </thead>
                  <tbody>
                    {isLoadingComparisons ? (
                      <tr>
                        <td className="px-4 py-4 text-muted-foreground" colSpan={5}>
                          Loading model comparison rows...
                        </td>
                      </tr>
                    ) : comparisonRows.length === 0 ? (
                      <tr>
                        <td className="px-4 py-4 text-muted-foreground" colSpan={5}>
                          No model comparison rows found for this feature set.
                        </td>
                      </tr>
                    ) : (
                      comparisonRows.map((row) => {
                        return (
                          <tr
                            key={row.runId}
                            className={`border-b border-border/60 ${
                              row.runId === runId ? "bg-primary/5" : "bg-transparent"
                            }`}
                          >
                            <td className="px-4 py-3">
                              <div className="font-medium text-foreground">
                                {row.label || formatModelName(row.model)}
                              </div>
                              <div className="text-xs text-muted-foreground font-mono">
                                {row.runId}
                              </div>
                            </td>
                            <td className="px-4 py-3 font-mono">{formatMetric(row.overallMetrics?.mae)}</td>
                            <td className="px-4 py-3 font-mono">{formatMetric(row.overallMetrics?.rmse)}</td>
                            <td className="px-4 py-3 font-mono">{formatMetric(row.overallMetrics?.ssim)}</td>
                            <td className="px-4 py-3 font-mono">{formatMetric(row.overallMetrics?.lpips)}</td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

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
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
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
