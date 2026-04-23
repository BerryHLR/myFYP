import type { MetricSet } from "@/lib/model-results";
import { formatMetric } from "@/lib/model-results";

interface MetricsPanelProps {
  overallMetrics?: MetricSet;
  channelMetrics?: MetricSet;
  channelLabel?: string;
  footer?: string;
}

export default function MetricsPanel({
  overallMetrics,
  channelMetrics,
  channelLabel,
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

  return (
    <div className="flex flex-col gap-4 h-full">
      <h3 className="text-xs font-mono text-muted-foreground uppercase tracking-widest">
        Error Metrics
      </h3>

      <div className="rounded-md border border-border bg-surface-sunken p-4">
        <p className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">
          Selected Channel
        </p>
        <p className="text-sm font-semibold text-foreground mt-1">{channelLabel ?? "-"}</p>
      </div>

      <div className="rounded-md border border-border bg-surface-sunken p-4">
        <p className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">
          Micro Metrics (Pixel-wise)
        </p>
        <div className="grid grid-cols-2 gap-3 mt-4">
          <MetricCard label="Sample MAE" value={formatMetric(overallMetrics.mae)} />
          <MetricCard label="Sample RMSE" value={formatMetric(overallMetrics.rmse)} />
          <MetricCard label="Channel MAE" value={formatMetric(channelMetrics?.mae)} />
          <MetricCard label="Channel RMSE" value={formatMetric(channelMetrics?.rmse)} />
        </div>
      </div>

      <div className="rounded-md border border-border bg-surface-sunken p-4">
        <p className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">
          Macro Metrics (Perception)
        </p>
        <div className="grid grid-cols-2 gap-3 mt-4">
          <MetricCard label="Sample SSIM" value={formatMetric(overallMetrics.ssim)} />
          <MetricCard label="Sample LPIPS" value={formatMetric(overallMetrics.lpips)} />
          <MetricCard label="Channel SSIM" value={formatMetric(channelMetrics?.ssim)} />
          <MetricCard label="Channel LPIPS" value={formatMetric(channelMetrics?.lpips)} />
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
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-md border border-border bg-surface-sunken p-3 text-center">
      <p className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">{label}</p>
      <p className="text-lg font-mono font-bold mt-1 text-foreground">{value}</p>
    </div>
  );
}
