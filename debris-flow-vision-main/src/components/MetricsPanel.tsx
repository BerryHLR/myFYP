import type { MetricSet } from "@/lib/model-results";
import { calculateImprovement, formatMetric } from "@/lib/model-results";

interface MetricsPanelProps {
  overallMetrics?: MetricSet;
  baselineOverallMetrics?: MetricSet;
  channelMetrics?: MetricSet;
  channelBaselineMetrics?: MetricSet;
  channelLabel?: string;
  baselineLabel?: string;
  footer?: string;
}

export default function MetricsPanel({
  overallMetrics,
  baselineOverallMetrics,
  channelMetrics,
  channelBaselineMetrics,
  channelLabel,
  baselineLabel,
  footer,
}: MetricsPanelProps) {
  if (!overallMetrics) {
    return (
      <div className="flex flex-col gap-4 h-full">
        <h3 className="text-xs font-mono text-muted-foreground uppercase tracking-widest">
          Error Metrics
        </h3>
        <div className="rounded-md border border-dashed border-border bg-surface-sunken p-4">
          <p className="text-sm text-muted-foreground">
            Exported sample metrics will appear here after the selected model bundle is generated.
          </p>
        </div>
      </div>
    );
  }

  const overallImprovement = calculateImprovement(overallMetrics.mae, baselineOverallMetrics?.mae);
  const channelImprovement = calculateImprovement(channelMetrics?.mae, channelBaselineMetrics?.mae);

  return (
    <div className="flex flex-col gap-4 h-full">
      <h3 className="text-xs font-mono text-muted-foreground uppercase tracking-widest">
        Error Metrics
      </h3>

      <div className="grid grid-cols-2 gap-3">
        <MetricCard label="Sample MAE" value={formatMetric(overallMetrics.mae)} />
        <MetricCard label="Sample MSE" value={formatMetric(overallMetrics.mse)} />
        <MetricCard label="Sample RMSE" value={formatMetric(overallMetrics.rmse)} />
        <MetricCard label="Sample R2" value={formatMetric(overallMetrics.r2)} />
      </div>

      <div className="rounded-md border border-border bg-surface-sunken p-4">
        <p className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">
          Baseline Comparison
        </p>
        <p className="text-sm font-semibold text-foreground mt-1">
          {baselineLabel ?? "T-1 Persistence Baseline"}
        </p>

        <div className="grid grid-cols-2 gap-3 mt-4">
          <MetricCard label="Model MAE" value={formatMetric(overallMetrics.mae)} />
          <MetricCard label="Baseline MAE" value={formatMetric(baselineOverallMetrics?.mae)} />
          <MetricCard
            label="MAE Gain"
            value={formatSignedMetric(overallImprovement?.absolute)}
            tone={overallImprovement ? (overallImprovement.isBetter ? "positive" : "negative") : "default"}
          />
          <MetricCard
            label="Improvement"
            value={formatPercent(overallImprovement?.percent)}
            tone={overallImprovement ? (overallImprovement.isBetter ? "positive" : "negative") : "default"}
          />
        </div>
      </div>

      <div className="rounded-md border border-border bg-surface-sunken p-4">
        <p className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">
          Selected Channel
        </p>
        <p className="text-sm font-semibold text-foreground mt-1">
          {channelLabel ?? "-"}
        </p>

        <div className="grid grid-cols-2 gap-3 mt-4">
          <MetricCard label="Channel MAE" value={formatMetric(channelMetrics?.mae)} />
          <MetricCard label="T-1 MAE" value={formatMetric(channelBaselineMetrics?.mae)} />
          <MetricCard label="Channel RMSE" value={formatMetric(channelMetrics?.rmse)} />
          <MetricCard
            label="MAE Gain"
            value={formatSignedMetric(channelImprovement?.absolute)}
            tone={channelImprovement ? (channelImprovement.isBetter ? "positive" : "negative") : "default"}
          />
          <MetricCard label="Channel R2" value={formatMetric(channelMetrics?.r2)} />
          <MetricCard
            label="Correlation"
            value={formatMetric(channelMetrics?.correlation)}
          />
        </div>
      </div>

      <p className="text-[10px] font-mono text-muted-foreground">
        {footer ?? "Metrics are computed from the exported prediction bundle."}
      </p>
    </div>
  );
}

function MetricCard({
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
    <div className="rounded-md border border-border bg-surface-sunken p-3 text-center">
      <p className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">{label}</p>
      <p className={`text-lg font-mono font-bold mt-1 ${valueClass}`}>{value}</p>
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

function formatPercent(value: number | undefined) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "-";
  }

  const prefix = value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(1)}%`;
}
