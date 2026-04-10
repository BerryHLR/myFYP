import { useEffect, useState } from "react";
import { formatMetric, type HeatmapScale } from "@/lib/model-results";

interface HeatmapCanvasProps {
  src?: string;
  label?: string;
  alt?: string;
  emptyMessage?: string;
  scale?: HeatmapScale;
}

export default function HeatmapCanvas({
  src,
  label,
  alt,
  emptyMessage = "No heatmap exported for this selection.",
  scale,
}: HeatmapCanvasProps) {
  const [hasError, setHasError] = useState(false);

  useEffect(() => {
    setHasError(false);
  }, [src]);

  return (
    <div className="flex flex-col items-center gap-2">
      {label && (
        <span className="text-xs font-mono text-muted-foreground tracking-wide uppercase">
          {label}
        </span>
      )}
      {src && !hasError ? (
        <div className="flex w-full items-stretch gap-3">
          <img
            src={src}
            alt={alt ?? label ?? "Heatmap"}
            className="min-w-0 flex-1 aspect-square rounded-md border border-border bg-surface-sunken object-contain"
            style={{ imageRendering: "pixelated" }}
            onError={() => setHasError(true)}
          />
          {scale ? <ScaleBar scale={scale} /> : null}
        </div>
      ) : (
        <div className="w-full aspect-square rounded-md border border-dashed border-border bg-surface-sunken flex items-center justify-center p-4 text-center">
          <p className="text-xs text-muted-foreground">{emptyMessage}</p>
        </div>
      )}
    </div>
  );
}

function ScaleBar({ scale }: { scale: HeatmapScale }) {
  const midpoint = scale.min + (scale.max - scale.min) / 2;

  return (
    <div className="w-12 shrink-0 flex flex-col items-center justify-between gap-2">
      <span className="text-[10px] font-mono text-muted-foreground leading-none">
        {formatScaleValue(scale.max)}
      </span>
      <div
        className="w-3 flex-1 min-h-40 rounded-full border border-border"
        style={{ background: getScaleGradient(scale.cmap) }}
        aria-hidden="true"
      />
      <span className="text-[10px] font-mono text-muted-foreground leading-none">
        {formatScaleValue(midpoint)}
      </span>
      <span className="text-[10px] font-mono text-muted-foreground leading-none">
        {formatScaleValue(scale.min)}
      </span>
      <span className="text-[9px] font-mono text-muted-foreground uppercase tracking-wider text-center">
        {scale.label ?? "Scale"}
      </span>
    </div>
  );
}

function formatScaleValue(value: number) {
  const digits = Math.abs(value) >= 10 ? 1 : 3;
  return formatMetric(value, digits);
}

function getScaleGradient(cmap: string) {
  switch (cmap) {
    case "cividis":
      return "linear-gradient(to top, #00204c 0%, #334e7c 30%, #7d7c78 60%, #c6b86b 82%, #fee838 100%)";
    case "viridis":
      return "linear-gradient(to top, #440154 0%, #414487 20%, #2a788e 40%, #22a884 65%, #7ad151 82%, #fde725 100%)";
    default:
      return "linear-gradient(to top, #1f2937 0%, #6b7280 50%, #f3f4f6 100%)";
  }
}
