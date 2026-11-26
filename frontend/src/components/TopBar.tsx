import { GitBranchPlus, Loader2, Play, RotateCcw, Square } from "lucide-react";
import { cn } from "@/lib/utils";
import { fmtInt, formatTime } from "@/lib/format";
import { Button } from "@/components/ui/button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";

export type View = "configure" | "explore" | "tracker";

const TABS: { id: View; label: string }[] = [
  { id: "configure", label: "Setup" },
  { id: "explore", label: "Analyze" },
  { id: "tracker", label: "Tracker" },
];

export default function TopBar({
  view,
  onView,
  connected,
  frozen,
  onRestart,
  restarting,
  compiling,
  running,
  starting,
  sessionActive,
  displayIterations,
  actualIterations,
  stoppedBy,
  settled,
  elapsed,
  autoContinue,
  onAutoContinue,
  canStart,
  onStart,
  onStop,
  canContinue,
  battleOver,
  onContinue,
}: {
  view: View;
  onView: (v: View) => void;
  connected: boolean;
  frozen: boolean; // the socket is open but the backend stopped answering
  onRestart?: () => void; // the Electron app only
  restarting: boolean;
  compiling: boolean;
  running: boolean;
  starting: boolean;
  sessionActive: boolean;
  displayIterations: number;
  actualIterations: number;
  stoppedBy?: "converged" | "memory" | null;
  settled: boolean; // the best move and its value stopped changing
  elapsed: number;
  autoContinue: boolean;
  onAutoContinue: (on: boolean) => void;
  canStart: boolean;
  onStart: () => void;
  onStop: () => void;
  canContinue: boolean;
  battleOver: boolean;
  onContinue: () => void;
}) {
  return (
    <header className="relative z-20 flex h-12 shrink-0 items-center gap-5 border-b bg-card/70 px-4 backdrop-blur select-none">
      {/* Brand */}
      <div className="flex items-center gap-2.5">
        <div className="leading-tight">
          <div className="text-[13px] font-semibold tracking-tight">
            Nuzlocke Optimizer
          </div>
          <div className="text-[10px] text-subtle-foreground">
            Renegade Platinum · Gen IV
          </div>
        </div>
      </div>

      {/* View switch */}
      <nav className="flex rounded-lg bg-background/60 p-0.5 ring-1 ring-border">
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => onView(t.id)}
            className={cn(
              "h-7 rounded-md px-3.5 text-xs font-medium transition-colors cursor-pointer",
              view === t.id
                ? "bg-elevated text-foreground shadow-sm ring-1 ring-foreground/10"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {/* Run status + controls */}
      <div className="ml-auto flex items-center gap-4">
        <Tooltip>
          <TooltipTrigger asChild>
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <span className="relative flex size-2">
                {connected && running && (
                  <span className="absolute inline-flex size-full animate-ping rounded-full bg-good opacity-60" />
                )}
                <span
                  className={cn(
                    "relative inline-flex size-2 rounded-full",
                    connected ? "bg-good" : "bg-bad",
                  )}
                />
              </span>
              <span className="num">
                {frozen ? (
                  <span className="text-bad">Backend not responding</span>
                ) : running ? (
                  <>
                    {settled && (
                      <>
                        <span className="text-good">Settled</span> ·{" "}
                      </>
                    )}
                    <span className="text-foreground">
                      {fmtInt(displayIterations)}
                    </span>{" "}
                    iterations
                  </>
                ) : connected && compiling ? (
                  <span className="flex items-center gap-1.5 text-warn">
                    <Loader2 className="size-3 animate-spin" /> Compiling
                    engine…
                  </span>
                ) : actualIterations > 0 ? (
                  <>
                    {stoppedBy === "memory" ? (
                      <span className="text-warn">Memory limit</span>
                    ) : (
                      "Done"
                    )}{" "}
                    ·{" "}
                    <span className="text-foreground">
                      {fmtInt(actualIterations)}
                    </span>{" "}
                    iterations
                  </>
                ) : connected ? (
                  "Idle"
                ) : (
                  "Backend offline"
                )}
              </span>
              {(running || actualIterations > 0) && (
                <span className="num rounded bg-foreground/6 px-1.5 py-0.5 text-[11px] text-muted-foreground">
                  {formatTime(elapsed)}
                </span>
              )}
            </div>
          </TooltipTrigger>
          <TooltipContent>
            {frozen
              ? onRestart
                ? "The backend stopped answering. Restart it to go on: the search and its tree are lost, the box and the Tracker are saved"
                : "The backend stopped answering. Restart it from its window (dev.bat)"
              : !connected
              ? "Can't reach the backend, retrying…"
              : compiling
                ? "First start after a code change: compiling the engine (about 3 minutes). A search started now waits for it."
                : !running && stoppedBy === "memory"
                  ? "The search stopped to leave the computer enough free memory"
                  : running && settled
                    ? "The best move and its value have stopped changing, so you can act on it. The search goes on, and the label goes away if that changes"
                    : "Connected to the backend"}
          </TooltipContent>
        </Tooltip>

        {frozen && onRestart && (
          <Button variant="outline" size="sm" onClick={onRestart} disabled={restarting}>
            {restarting ? <Loader2 className="animate-spin" /> : <RotateCcw />}
            Restart backend
          </Button>
        )}

        {(view !== "tracker" || running) && <div className="h-5 w-px bg-border" />}

        {view !== "tracker" && (
          <label
            className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground"
            title="Picking an outcome starts the search again from it. Off: it only opens the outcome"
          >
            Auto-continue
            <button
              type="button"
              role="switch"
              aria-checked={autoContinue}
              onClick={() => onAutoContinue(!autoContinue)}
              className={cn(
                "relative h-5 w-9 cursor-pointer rounded-full outline-none transition-colors focus-visible:ring-3 focus-visible:ring-ring/50",
                autoContinue ? "bg-primary" : "bg-foreground/15",
              )}
            >
              <span
                className={cn(
                  "absolute top-0.5 left-0.5 size-4 rounded-full bg-white shadow transition-transform",
                  autoContinue && "translate-x-4",
                )}
              />
            </button>
          </label>
        )}

        {running && (
          <Button variant="outline" size="sm" onClick={onStop} className="w-28">
            <Square className="fill-current" />
            Stop
          </Button>
        )}

        {/* Works during a run too: the backend stops the old search first */}
        {view === "explore" && (
          <Tooltip>
            <TooltipTrigger asChild>
              {/* span wrapper: a disabled button doesn't fire hover events */}
              <span>
                <Button
                  size="sm"
                  onClick={onContinue}
                  disabled={!canContinue || !connected}
                  className="shadow-[0_0_20px_-6px_var(--primary)]"
                >
                  <GitBranchPlus />
                  Continue from here
                </Button>
              </span>
            </TooltipTrigger>
            <TooltipContent>
              {!connected
                ? "Waiting for the backend"
                : battleOver
                  ? "The battle is over at this point"
                  : !canContinue
                    ? "Start a search in Setup first"
                    : "Search again from this position, with your real HP"}
            </TooltipContent>
          </Tooltip>
        )}

        {!running && view === "configure" && (
          <Tooltip>
            <TooltipTrigger asChild>
              {/* span wrapper: a disabled button doesn't fire hover events */}
              <span>
                <Button
                  size="sm"
                  onClick={onStart}
                  disabled={!canStart || starting || !connected}
                  className="w-28 shadow-[0_0_20px_-6px_var(--primary)]"
                >
                  {starting ? (
                    <Loader2 className="animate-spin" />
                  ) : (
                    <Play className="fill-current" />
                  )}
                  {starting
                    ? "Starting…"
                    : sessionActive
                      ? "Start new"
                      : "Start search"}
                </Button>
              </span>
            </TooltipTrigger>
            <TooltipContent>
              {!connected
                ? "Waiting for the backend"
                : !canStart
                  ? "Configure both teams to start"
                  : "Start a new search from the battle's first turn"}
            </TooltipContent>
          </Tooltip>
        )}
      </div>

      {/* Search progress */}
      {(running || actualIterations > 0) && (
        <div className="absolute inset-x-0 -bottom-px h-0.5 bg-transparent">
          <div
            className={cn(
              "h-full",
              running
                ? "animate-pulse bg-primary shadow-[0_0_8px_var(--primary)]"
                : "bg-primary/40",
            )}
          />
        </div>
      )}
    </header>
  );
}
