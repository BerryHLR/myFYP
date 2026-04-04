import { useEffect, useState } from "react";

interface HeatmapCanvasProps {
  src?: string;
  label?: string;
  alt?: string;
  emptyMessage?: string;
}

export default function HeatmapCanvas({
  src,
  label,
  alt,
  emptyMessage = "No heatmap exported for this selection.",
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
        <img
          src={src}
          alt={alt ?? label ?? "Heatmap"}
          className="w-full aspect-square rounded-md border border-border bg-surface-sunken object-contain"
          style={{ imageRendering: "pixelated" }}
          onError={() => setHasError(true)}
        />
      ) : (
        <div className="w-full aspect-square rounded-md border border-dashed border-border bg-surface-sunken flex items-center justify-center p-4 text-center">
          <p className="text-xs text-muted-foreground">{emptyMessage}</p>
        </div>
      )}
    </div>
  );
}
