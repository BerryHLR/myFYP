import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { ChannelDescriptor, SampleResult } from "@/lib/model-results";
import { NavLink } from "@/components/NavLink";
import { BarChart3, LayoutDashboard } from "lucide-react";

interface ControlSidebarProps {
  sample: string;
  setSample: (v: string) => void;
  featureSet: string;
  setFeatureSet: (v: string) => void;
  runId: string;
  setRunId: (v: string) => void;
  channel: string;
  setChannel: (v: string) => void;
  featureSetOptions: Array<{
    id: string;
    label: string;
  }>;
  modelOptions: Array<{
    id: string;
    label: string;
  }>;
  samples: SampleResult[];
  channels: ChannelDescriptor[];
  gridHeight?: number;
  gridWidth?: number;
  temporalWindowHours?: number;
  generatedAt?: string | null;
}

export default function ControlSidebar({
  sample,
  setSample,
  featureSet,
  setFeatureSet,
  runId,
  setRunId,
  channel,
  setChannel,
  featureSetOptions,
  modelOptions,
  samples,
  channels,
  gridHeight = 320,
  gridWidth = 320,
  temporalWindowHours = 3,
  generatedAt,
}: ControlSidebarProps) {
  return (
    <aside className="w-64 shrink-0 bg-sidebar text-sidebar-foreground border-r border-sidebar-border p-5 flex flex-col gap-6 overflow-y-auto">
      <div>
        <div className="flex items-center gap-2 mb-6">
          <div className="w-2 h-2 rounded-full bg-sidebar-primary animate-pulse-soft" />
          <span className="text-xs font-mono text-sidebar-muted uppercase tracking-widest">
            Control Panel
          </span>
        </div>

        <div className="grid gap-2 mb-6">
          <SidebarNavLink to="/" label="Overview" icon={<LayoutDashboard className="h-4 w-4" />} />
          <SidebarNavLink to="/distribution" label="Distribution" icon={<BarChart3 className="h-4 w-4" />} />
        </div>
      </div>

      <ControlGroup label="Select Sample">
        <Select value={sample} onValueChange={setSample}>
          <SelectTrigger className="bg-sidebar-accent border-sidebar-border text-sidebar-accent-foreground">
            <SelectValue placeholder="No samples exported" />
          </SelectTrigger>
          <SelectContent>
            {samples.map((item) => (
              <SelectItem key={item.id} value={item.id}>
                #{item.rank} - {item.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </ControlGroup>

      <ControlGroup label="Feature Set">
        <Select value={featureSet} onValueChange={setFeatureSet}>
          <SelectTrigger className="bg-sidebar-accent border-sidebar-border text-sidebar-accent-foreground">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {featureSetOptions.map((option) => (
              <SelectItem key={option.id} value={option.id}>
                {option.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </ControlGroup>

      <ControlGroup label="Model Architecture">
        <Select value={runId} onValueChange={setRunId}>
          <SelectTrigger className="bg-sidebar-accent border-sidebar-border text-sidebar-accent-foreground">
            <SelectValue placeholder="No model run exported" />
          </SelectTrigger>
          <SelectContent>
            {modelOptions.map((option) => (
              <SelectItem key={option.id} value={option.id}>
                {option.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </ControlGroup>

      <ControlGroup label="View Feature Channel">
        <Select value={channel} onValueChange={setChannel}>
          <SelectTrigger className="bg-sidebar-accent border-sidebar-border text-sidebar-accent-foreground">
            <SelectValue placeholder="No channels exported" />
          </SelectTrigger>
          <SelectContent>
            {channels.map((item) => (
              <SelectItem key={item.id} value={item.id}>
                {item.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </ControlGroup>

      <div className="mt-auto pt-6 border-t border-sidebar-border">
        <p className="text-[10px] font-mono text-sidebar-muted leading-relaxed">
          Grid Resolution: {gridWidth}x{gridHeight}<br />
          Temporal Window: {temporalWindowHours}h<br />
          Last Updated: {formatGeneratedAt(generatedAt)}
        </p>
      </div>
    </aside>
  );
}

function ControlGroup({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <label className="text-[11px] font-medium text-sidebar-foreground uppercase tracking-wider">
        {label}
      </label>
      {children}
    </div>
  );
}

function SidebarNavLink({
  to,
  label,
  icon,
}: {
  to: string;
  label: string;
  icon: React.ReactNode;
}) {
  return (
    <NavLink
      to={to}
      end={to === "/"}
      className="flex items-center gap-2 rounded-md border border-sidebar-border bg-sidebar-accent px-3 py-2 text-sm text-sidebar-accent-foreground transition-colors"
      activeClassName="border-sidebar-primary bg-sidebar-primary/15 text-white"
    >
      {icon}
      <span>{label}</span>
    </NavLink>
  );
}

function formatGeneratedAt(value: string | null | undefined) {
  if (!value) {
    return "Awaiting export";
  }

  return value.replace("T", " ").replace("Z", " UTC");
}
