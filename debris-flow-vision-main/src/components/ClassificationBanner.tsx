import { AlertTriangle } from "lucide-react";

export default function ClassificationBanner() {
  return (
    <div className="rounded-lg border border-warning-border bg-warning-muted px-5 py-4 flex items-center gap-4">
      <div className="flex items-center justify-center w-10 h-10 rounded-full bg-warning/10 shrink-0">
        <AlertTriangle className="w-5 h-5 text-warning" />
      </div>
      <div className="flex-1 min-w-0">
        <p className="text-sm font-semibold text-warning-foreground">
          Event Classification:{" "}
          <span className="text-warning">Debris Flow Detected</span>
        </p>
        <p className="text-xs text-muted-foreground mt-0.5">
          Binary classification output from the spatiotemporal encoder head
        </p>
      </div>
      <div className="text-right shrink-0">
        <p className="text-2xl font-mono font-bold text-warning">87%</p>
        <p className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">
          Confidence
        </p>
      </div>
    </div>
  );
}
