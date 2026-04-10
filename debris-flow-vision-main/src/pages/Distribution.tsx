import ControlSidebar from "@/components/ControlSidebar";
import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import { useResultDashboard } from "@/hooks/use-result-dashboard";
import { calculateImprovement, formatMetric, formatModelName } from "@/lib/model-results";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  Scatter,
  ScatterChart,
  XAxis,
  YAxis,
} from "recharts";

export default function Distribution() {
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
    selectedChannel,
    selectedChannelLabel,
    featureSetOptions,
    modelOptions,
    hasSamples,
    distributionSamples,
  } = useResultDashboard();
  const selectedModelLabel = formatModelName(bundle?.model ?? selectedRun?.model);

  const sortedSamples = [...distributionSamples].sort((left, right) => left.rank - right.rank);
  const sampleRows = sortedSamples.map((item) => {
    const channelMetrics = selectedChannel ? item.channelMetrics?.[selectedChannel] : undefined;
    const channelBaselineMetrics = selectedChannel
      ? item.channelBaselineMetrics?.[selectedChannel]
      : undefined;
    const overallImprovement = calculateImprovement(item.metrics.mae, item.baselineMetrics?.mae);
    const channelImprovement = calculateImprovement(channelMetrics?.mae, channelBaselineMetrics?.mae);

    return {
      sampleLabel: `#${item.rank}`,
      fullLabel: `${item.label} (idx ${item.sourceIndex})`,
      modelMae: item.metrics.mae,
      baselineMae: item.baselineMetrics?.mae ?? null,
      maeGain: overallImprovement?.absolute ?? null,
      maeImprovementPct: overallImprovement?.percent ?? null,
      channelMae: channelMetrics?.mae ?? null,
      channelBaselineMae: channelBaselineMetrics?.mae ?? null,
      channelGain: channelImprovement?.absolute ?? null,
      scatterColor:
        typeof item.baselineMetrics?.mae === "number" && item.metrics.mae > item.baselineMetrics.mae
          ? "#dc2626"
          : "#2563eb",
    };
  });

  const scatterValues = sampleRows.flatMap((row) => [row.baselineMae, row.modelMae]).filter(
    (value): value is number => typeof value === "number" && !Number.isNaN(value),
  );
  const scatterMin = scatterValues.length ? Math.min(...scatterValues) : 0;
  const scatterMax = scatterValues.length ? Math.max(...scatterValues) : 1;
  const scatterPadding = Math.max((scatterMax - scatterMin) * 0.08, 0.005);
  const scatterDomainMin = Math.max(0, scatterMin - scatterPadding);
  const scatterDomainMax = scatterMax + scatterPadding;

  const gains = sampleRows
    .map((row) => row.maeGain)
    .filter((value): value is number => typeof value === "number" && !Number.isNaN(value));
  const improvementPercentages = sampleRows
    .map((row) => row.maeImprovementPct)
    .filter((value): value is number => typeof value === "number" && !Number.isNaN(value));
  const modelWins = gains.filter((value) => value > 0).length;
  const averageGain = gains.length ? gains.reduce((sum, value) => sum + value, 0) / gains.length : undefined;
  const averageImprovementPct = improvementPercentages.length
    ? improvementPercentages.reduce((sum, value) => sum + value, 0) / improvementPercentages.length
    : undefined;
  const sortedGains = [...gains].sort((left, right) => left - right);
  const medianGain = sortedGains.length
    ? sortedGains[Math.floor(sortedGains.length / 2)]
    : undefined;
  const bestGain = sortedGains.length ? sortedGains[sortedGains.length - 1] : undefined;
  const worstGain = sortedGains.length ? sortedGains[0] : undefined;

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
              Forecast Metric Distribution
            </h1>
            <p className="text-xs text-muted-foreground font-mono mt-0.5">
              Sample-level metric spread and T-1 baseline comparison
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
          {error ? <StatusCard title="Result bundle could not be loaded" description={error} /> : null}

          {isLoading ? (
            <StatusCard
              title="Loading Distribution View"
              description="Reading all exported sample metrics and baseline comparisons now."
            />
          ) : null}

          {!isLoading && !hasSamples ? (
            <StatusCard
              title="No exported samples found"
              description="Run the export script after placing your model and dataset files."
            />
          ) : null}

          {!isLoading && hasSamples ? (
            <>
              <section className="grid grid-cols-2 xl:grid-cols-6 gap-4">
                <SummaryCard label="Test Samples" value={`${sampleRows.length}`} />
                <SummaryCard label="Model Wins" value={`${modelWins}/${sampleRows.length}`} />
                <SummaryCard label="Mean MAE Gain" value={formatSignedMetric(averageGain)} tone={gainTone(averageGain)} />
                <SummaryCard label="Avg Improvement %" value={formatPercent(averageImprovementPct)} tone={gainTone(averageImprovementPct)} />
                <SummaryCard label="Median MAE Gain" value={formatSignedMetric(medianGain)} tone={gainTone(medianGain)} />
                <SummaryCard label="Best / Worst" value={`${formatSignedMetric(bestGain)} / ${formatSignedMetric(worstGain)}`} />
              </section>

              <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                <ChartPanel
                  title="Overall Sample MAE"
                  description={`Lower bars are better. Model bars should sit below ${bundle?.baselineLabel ?? "T-1"} to show improvement.`}
                >
                  <ChartContainer
                    config={{
                      modelMae: { label: "Model MAE", color: "#2563eb" },
                      baselineMae: { label: "Baseline MAE", color: "#94a3b8" },
                    }}
                    className="h-80"
                  >
                    <BarChart data={sampleRows}>
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey="sampleLabel" />
                      <YAxis />
                      <ChartTooltip content={<ChartTooltipContent />} />
                      <Bar dataKey="baselineMae" fill="var(--color-baselineMae)" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="modelMae" fill="var(--color-modelMae)" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ChartContainer>
                </ChartPanel>

                <ChartPanel
                  title="Model vs T-1 Baseline"
                  description="Points below the diagonal mean the model MAE is lower than T-1 for that sample. Red points are above the diagonal (worse than T-1), while blue points are below it (better than T-1)."
                >
                  <ChartContainer
                    config={{
                      scatter: { label: "Sample", color: "#2563eb" },
                    }}
                    className="h-80"
                  >
                    <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 0 }}>
                      <CartesianGrid />
                      <XAxis
                        type="number"
                        dataKey="baselineMae"
                        name="Baseline MAE"
                        domain={[scatterDomainMin, scatterDomainMax]}
                      />
                      <YAxis
                        type="number"
                        dataKey="modelMae"
                        name="Model MAE"
                        domain={[scatterDomainMin, scatterDomainMax]}
                      />
                      <ChartTooltip
                        cursor={false}
                        content={<ChartTooltipContent hideIndicator />}
                      />
                      <ReferenceLine
                        segment={[
                          { x: scatterDomainMin, y: scatterDomainMin },
                          { x: scatterDomainMax, y: scatterDomainMax },
                        ]}
                        stroke="#94a3b8"
                        strokeDasharray="4 4"
                      />
                      <Scatter data={sampleRows} fill="var(--color-scatter)">
                        {sampleRows.map((row) => (
                          <Cell key={row.sampleLabel} fill={row.scatterColor} />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ChartContainer>
                </ChartPanel>
              </section>

              <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                <ChartPanel
                  title="Overall MAE Gain by Sample"
                  description="Positive values mean the model beats the T-1 baseline. Negative values mean T-1 is still better."
                >
                  <ChartContainer
                    config={{
                      maeGain: { label: "MAE Gain", color: "#0f766e" },
                    }}
                    className="h-80"
                  >
                    <BarChart data={sampleRows}>
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey="sampleLabel" />
                      <YAxis />
                      <ChartTooltip content={<ChartTooltipContent />} />
                      <ReferenceLine y={0} stroke="#94a3b8" />
                      <Bar dataKey="maeGain" radius={[4, 4, 0, 0]}>
                        {sampleRows.map((row) => (
                          <Cell
                            key={row.sampleLabel}
                            fill={typeof row.maeGain === "number" && row.maeGain >= 0 ? "#059669" : "#dc2626"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ChartContainer>
                </ChartPanel>

                <ChartPanel
                  title={`Selected Channel MAE (${selectedChannelLabel})`}
                  description="This compares your chosen feature channel across all test samples."
                >
                  <ChartContainer
                    config={{
                      channelBaselineMae: { label: "T-1 MAE", color: "#a78bfa" },
                      channelMae: { label: "Model Channel MAE", color: "#0f766e" },
                    }}
                    className="h-80"
                  >
                    <BarChart data={sampleRows}>
                      <CartesianGrid vertical={false} />
                      <XAxis dataKey="sampleLabel" />
                      <YAxis />
                      <ChartTooltip content={<ChartTooltipContent />} />
                      <Bar dataKey="channelBaselineMae" fill="var(--color-channelBaselineMae)" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="channelMae" fill="var(--color-channelMae)" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ChartContainer>
                </ChartPanel>
              </section>
            </>
          ) : null}
        </div>
      </main>
    </div>
  );
}

function ChartPanel({
  title,
  description,
  children,
}: {
  title: string;
  description: string;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-lg border border-border bg-card p-4">
      <p className="text-sm font-semibold text-foreground">{title}</p>
      <p className="text-xs text-muted-foreground mt-1 mb-4">{description}</p>
      {children}
    </div>
  );
}

function SummaryCard({
  label,
  value,
  tone = "default",
}: {
  label: string;
  value: string;
  tone?: "default" | "positive" | "negative";
}) {
  const valueClass =
    tone === "positive"
      ? "text-emerald-600"
      : tone === "negative"
        ? "text-rose-600"
        : "text-foreground";

  return (
    <div className="rounded-lg border border-border bg-card p-4">
      <p className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">{label}</p>
      <p className={`text-xl font-mono font-bold mt-2 ${valueClass}`}>{value}</p>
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

function formatSignedMetric(value: number | undefined) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "-";
  }

  const prefix = value > 0 ? "+" : "";
  return `${prefix}${formatMetric(value)}`;
}

function gainTone(value: number | undefined) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "default" as const;
  }

  return value >= 0 ? ("positive" as const) : ("negative" as const);
}

function formatPercent(value: number | undefined) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "-";
  }

  const prefix = value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(2)}%`;
}
