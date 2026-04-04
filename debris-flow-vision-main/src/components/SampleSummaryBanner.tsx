import { Activity, Database, Layers } from "lucide-react";
import type { MetricSet, SampleResult } from "@/lib/model-results";
import { formatMetric } from "@/lib/model-results";

interface SampleSummaryBannerProps {
  sample?: SampleResult;
  runLabel?: string;
  overallMetrics?: MetricSet;
  selectionRule?: string;
}

export default function SampleSummaryBanner({
  sample,
  runLabel,
  overallMetrics,
  selectionRule,
}: SampleSummaryBannerProps) {
  if (!sample) {
    return (
      <div className="rounded-lg border border-border bg-card px-5 py-4">
        <p className="text-sm font-semibold text-foreground">
          No exported ConvLSTM samples found yet
        </p>
        <p className="text-xs text-muted-foreground mt-1">
          Run the export script to generate the top-5 ranked samples and their
          heatmaps for the frontend.
        </p>
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-border bg-card px-5 py-4 flex flex-col gap-4 lg:flex-row lg:items-center">
      <div className="flex-1 min-w-0">
        <p className="text-sm font-semibold text-foreground">
          Selected Forecast Sample
        </p>
        <p className="text-xs text-muted-foreground mt-1">
          {runLabel ?? "ConvLSTM run"} | Rank #{sample.rank} | Source test sample{" "}
          {sample.sourceIndex}
        </p>
        <p className="text-xs text-muted-foreground mt-1">
          {selectionRule ?? "Top-ranked samples are ordered by overall MAE."}
        </p>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <InfoStat icon={Layers} label="Sample" value={sample.label} />
        <InfoStat
          icon={Activity}
          label="Sample MAE"
          value={formatMetric(sample.metrics.mae)}
        />
        <InfoStat
          icon={Database}
          label="Run MAE"
          value={formatMetric(overallMetrics?.mae)}
        />
      </div>
    </div>
  );
}

function InfoStat({
  icon: Icon,
  label,
  value,
}: {
  icon: typeof Activity;
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-md border border-border bg-surface-sunken px-3 py-2 min-w-[132px]">
      <div className="flex items-center gap-2 text-muted-foreground">
        <Icon className="w-3.5 h-3.5" />
        <span className="text-[10px] font-mono uppercase tracking-wider">{label}</span>
      </div>
      <p className="text-sm font-semibold text-foreground mt-2 truncate">{value}</p>
    </div>
  );
}
