import { useCallback, useState, useEffect, useRef } from "react";
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Loader2,
  MapPin,
  Plus,
  Scale,
  Undo2,
  Users,
  Wand2,
} from "lucide-react";
import BoxView from "./BoxView";
import BestPartyDialog from "./BestPartyDialog";
import type {
  BestPartyResult,
  BestPartyStatus,
  BoxEntry,
  Evolution,
  NuzlockeRun,
  PokemonConfig,
  PokemonData,
  TrainerDB,
  WorthResult,
  WorthStatus,
} from "../types";
import { MyTeamSlot, OpponentSlot } from "./PokemonSlots";
import { OPPONENT_MIN_HEIGHT, teamCardFit } from "@/lib/cardFit";
import {
  boxAfterPartyEdit,
  partyAfterEdit,
  partyItems,
  trainerPickable,
  trainerVisible,
} from "@/lib/nuzlocke";
import { applyBestParty, STAGE_NAMES, type PartyChoices } from "@/lib/bestParty";
import { cn } from "@/lib/utils";
import {
  Combobox,
  ComboboxCollection,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxGroup,
  ComboboxInput,
  ComboboxItem,
  ComboboxLabel,
  ComboboxList,
} from "./ui/combobox";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "./ui/dropdown-menu";
import { displayName, splitColor } from "@/lib/format";
import { trainerSprite } from "@/lib/sprites";
import type { BoxState } from "@/lib/useBox";
import { Sprite } from "./common/Sprite";
import { ItemIcon } from "./common/ItemIcon";
import { Chip } from "./common/Badges";
import { Button } from "./ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "./ui/tooltip";

function PanelTitle({
  children,
  count,
}: {
  children: React.ReactNode;
  count?: string;
}) {
  return (
    <div className="flex items-center gap-2">
      <h2 className="text-[11px] font-medium tracking-wider text-subtle-foreground uppercase">
        {children}
      </h2>
      {count && (
        <span className="num text-[11px] text-subtle-foreground/70">
          {count}
        </span>
      )}
    </div>
  );
}

// An element's content size, kept up to date. Hidden (another tab) it reads 0 × 0.
function useSize() {
  const [size, setSize] = useState({ width: 0, height: 0 });
  const measure = useCallback((element: HTMLElement | null) => {
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize((prev) =>
        prev.width === width && prev.height === height
          ? prev
          : { width, height },
      );
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [size, measure] as const;
}

// ─── Party layout: the fewer Pokémon, the bigger their cards ──────────────────

const CARD_GAP = 12;
const MIN_CARD_WIDTH = 280;
const MIN_CARD_HEIGHT = 250;
const PARTY_ROWS = [[], [1], [2], [3], [2, 2], [2, 3], [3, 3]]; // cards per row, by party size

// A window too narrow for that shape gets as many per row as fit
function partyRows(count: number, width: number): number[] {
  const fit = Math.max(
    1,
    Math.floor((width + CARD_GAP) / (MIN_CARD_WIDTH + CARD_GAP)),
  );
  const rows = PARTY_ROWS[count];
  if (rows.every((perRow) => perRow <= fit)) return rows;
  const wrapped: number[] = [];
  for (let left = count; left > 0; left -= fit)
    wrapped.push(Math.min(left, fit));
  return wrapped;
}

function PartyGrid({
  team,
  pokemonData,
  bag,
  emptyHint,
  onChange,
  onRemove,
  onMakeLead,
  worthResult,
}: {
  team: PokemonConfig[];
  pokemonData: PokemonData;
  bag: Record<string, number>;
  emptyHint: string;
  onChange: (idx: number, updated: PokemonConfig) => void;
  onRemove: (idx: number) => void;
  onMakeLead: (idx: number) => void;
  worthResult: Record<string, WorthResult> | null;
}) {
  const [size, measure] = useSize();
  const rows = partyRows(team.length, size.width);
  const cardHeight = Math.max(
    MIN_CARD_HEIGHT,
    (size.height - CARD_GAP * (rows.length - 1)) / rows.length,
  );
  const perRowOf = rows.flatMap((perRow) => Array<number>(perRow).fill(perRow)); // by party slot
  const items = partyItems(bag, team);

  return (
    <div ref={measure} className="min-h-0 flex-1 overflow-y-auto p-4">
      {team.length === 0 ? (
        <div className="flex h-full flex-col items-center justify-center gap-3 rounded-xl border border-dashed p-6 text-center">
          <div className="flex size-14 items-center justify-center rounded-full bg-foreground/5">
            <Plus className="size-6 text-muted-foreground" />
          </div>
          <p className="text-lg text-muted-foreground">Build your team</p>
          <p className="text-sm text-subtle-foreground">{emptyHint}</p>
        </div>
      ) : (
        <div
          className="grid min-h-full grid-cols-6"
          style={{
            gap: CARD_GAP,
            gridTemplateRows: `repeat(${rows.length}, minmax(${MIN_CARD_HEIGHT}px, 1fr))`,
          }}
        >
          {team.map((config, idx) => {
            const perRow = perRowOf[idx];
            const width = (size.width - CARD_GAP * (perRow - 1)) / perRow;
            return (
              <div
                key={idx}
                className="min-w-0"
                style={{ gridColumn: `span ${6 / perRow}` }}
              >
                <MyTeamSlot
                  config={config}
                  nameToId={pokemonData.nameToId}
                  onChange={(updated) => onChange(idx, updated)}
                  onRemove={() => onRemove(idx)}
                  onMakeLead={() => onMakeLead(idx)}
                  isLead={idx === 0}
                  fit={teamCardFit(width, cardHeight)}
                  pokemonData={pokemonData}
                  items={items[idx]}
                  computedWorth={worthResult?.[config.name]}
                />
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

// ─── Compute worth: what each party member's death costs, from the rest of the run ───

const WORTH_SETTLE_MS = 1500; // edits this close together start one computation

function WorthButton({
  status,
  blocked,
  onCompute,
}: {
  status: WorthStatus | null;
  blocked: string | null; // why it can't run now, null when it can
  onCompute: () => void;
}) {
  const busy = !!status?.running;
  const percent = busy && status.total ? Math.floor((100 * status.done) / status.total) : 0;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        {/* a span, so the tooltip still shows on a disabled button */}
        <span className="shrink-0">
          <Button variant="outline" size="xs" disabled={busy || !!blocked} onClick={onCompute}>
            <Scale />
            {busy ? <span className="num">Computing worth {percent}%</span> : "Recompute worth"}
          </Button>
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-72">
        {blocked ??
          "Worth computes by itself when the party or trainer changes: short searches of three of yours against three of each boss Pokemon left in the run. The first time for a party takes several minutes, later ones reuse what was played. A search stops it, and it picks up after. A worth typed by hand stays until you clear it."}
      </TooltipContent>
    </Tooltip>
  );
}

// ─── Best party: the six to bring from the box, with their items, levels and moves ───

function BestPartyButton({
  status,
  blocked,
  onStart,
  onStop,
  className,
}: {
  status: BestPartyStatus | null;
  blocked: string | null; // why it can't run now, null when it can
  onStart: () => void;
  onStop: () => void;
  className?: string;
}) {
  const busy = !!status?.running;
  const stage = busy && status.stage ? (STAGE_NAMES[status.stage] ?? status.stage) : "starting";
  const percent = busy && status.total ? ` ${Math.floor((100 * status.done) / status.total)}%` : "";
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        {/* a span, so the tooltip still shows on a disabled button */}
        <span className={cn("shrink-0", className)}>
          <Button variant="outline" size="xs" disabled={!busy && !!blocked} onClick={busy ? onStop : onStart}>
            {busy ? <Loader2 className="animate-spin" /> : <Wand2 />}
            {busy ? (
              <span className="num">
                Best party: {stage}
                {percent}
              </span>
            ) : (
              "Best party"
            )}
          </Button>
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-72">
        {busy
          ? "Click to stop it."
          : (blocked ??
            "Picks the six to bring from your box for this trainer: who leads, their held items, their levels and the level-up moves to learn. It takes up to 5 minutes, and a search stops it. Apply asks before each evolution and each doubtful move.")}
      </TooltipContent>
    </Tooltip>
  );
}

// ─── The box's place until the real box has loaded: nothing to edit or save ───

function BoxUnavailable({
  error,
  onRetry,
}: {
  error: string | null;
  onRetry: () => void;
}) {
  return (
    <aside className="flex min-h-0 flex-col border-r bg-card/40">
      <div className="flex h-11 shrink-0 items-center border-b px-3">
        <PanelTitle>PC Box</PanelTitle>
      </div>
      <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-3 p-4 text-center">
        <p className="text-xs break-words text-muted-foreground">
          {error
            ? `Couldn't load the box, so saving is off: ${error}`
            : "Loading the box…"}
        </p>
        {error && (
          <Button variant="outline" size="sm" onClick={onRetry}>
            Try again
          </Button>
        )}
      </div>
    </aside>
  );
}

// ─── Opponent side: trainer picker, items, read-only team ─────────────────────

type TrainerGroup = { value: string; items: string[] };

// Trainers under a header per split, in the file's story order. One the engine can't run yet is greyed
// out with what it lacks on a second line (a disabled item gets no hover, so no tooltip)
function TrainerSelect({
  trainerDB,
  trainers,
  value,
  onChange,
  placeholder,
}: {
  trainerDB: TrainerDB;
  trainers: string[];
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
}) {
  const groups: TrainerGroup[] = [];
  for (const t of trainers) {
    const last = groups[groups.length - 1];
    if (last?.value === trainerDB[t].split) last.items.push(t);
    else groups.push({ value: trainerDB[t].split, items: [t] });
  }
  return (
    <Combobox
      value={value}
      onValueChange={(v) => onChange((v as string | null) ?? "")}
      items={groups}
    >
      <ComboboxInput
        className="h-8 w-full min-w-0"
        placeholder={placeholder}
        showClear={!!value}
        onFocus={(e) => e.currentTarget.select()}
      />
      <ComboboxContent className="min-w-72">
        <ComboboxEmpty>No results</ComboboxEmpty>
        <ComboboxList>
          {(group: TrainerGroup) => (
            <ComboboxGroup key={group.value} items={group.items}>
              <ComboboxLabel>{group.value} split</ComboboxLabel>
              <ComboboxCollection>
                {(t: string) => {
                  const lacks = trainerDB[t].lacks;
                  return (
                    <ComboboxItem key={t} value={t} disabled={!!lacks}>
                      <span className="min-w-0">
                        <span className="block truncate">{t}</span>
                        {lacks && (
                          <span className="block text-[11px] text-muted-foreground">
                            Lacks {lacks.join(", ")}
                          </span>
                        )}
                      </span>
                    </ComboboxItem>
                  );
                }}
              </ComboboxCollection>
            </ComboboxGroup>
          )}
        </ComboboxList>
      </ComboboxContent>
    </Combobox>
  );
}

// The split whose trainers the panel lists, where the party count used to be
function SplitSelect({
  splits,
  value,
  onChange,
}: {
  splits: string[];
  value: string;
  onChange: (split: string) => void;
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        title="Choose the split"
        className="flex h-7 cursor-pointer items-center gap-1.5 rounded-md px-2 text-xs font-medium ring-1 ring-foreground/10 transition-colors hover:bg-foreground/10"
        style={{
          background: `color-mix(in oklab, ${splitColor(value)} 18%, transparent)`,
        }}
      >
        <span
          className="size-2 rounded-full"
          style={{ background: splitColor(value) }}
        />
        {value} split
        <ChevronDown className="size-3.5 text-subtle-foreground" />
      </DropdownMenuTrigger>
      <DropdownMenuContent className="min-w-40">
        <DropdownMenuRadioGroup value={value} onValueChange={onChange}>
          {splits.map((split) => (
            <DropdownMenuRadioItem key={split} value={split}>
              <span
                className="size-2 rounded-full"
                style={{ background: splitColor(split) }}
              />
              {split}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function OpponentPanel({
  trainerDB,
  run,
  selectedTrainer,
  onSelectTrainer,
  team,
  locked,
  trainerItems,
  terrain,
  pokemonData,
  onAddSlot,
}: {
  trainerDB: TrainerDB;
  run: NuzlockeRun | null;
  selectedTrainer: string;
  onSelectTrainer: (trainer: string | null) => void;
  team: PokemonConfig[];
  locked: boolean;
  trainerItems: string[];
  terrain: string;
  pokemonData: PokemonData;
  onAddSlot: () => void;
}) {
  const visible = Object.keys(trainerDB).filter((t) =>
    trainerVisible(trainerDB[t], run),
  );
  const options = visible.filter((t) => !trainerDB[t].lacks); // ‹ › skip what the engine can't run
  // The split follows the trainer, so ‹ › roll over into the next one. With no trainer it's the one
  // picked last.
  const splits = [...new Set(visible.map((t) => trainerDB[t].split))];
  const [pickedSplit, setPickedSplit] = useState("");
  const split =
    trainerDB[selectedTrainer]?.split ??
    (splits.includes(pickedSplit) ? pickedSplit : (splits[0] ?? ""));
  const inSplit = visible.filter((t) => trainerDB[t].split === split);
  const color = splitColor(split);

  function pickSplit(next: string) {
    setPickedSplit(next);
    onSelectTrainer(
      options.find((t) => trainerDB[t].split === next) ?? null,
    );
  }
  const position = options.indexOf(selectedTrainer); // -1 with none selected: › goes to the first
  const sprite = trainerDB[selectedTrainer]?.sprite;
  const items = trainerItems.filter(Boolean);
  const [teamSize, measureTeam] = useSize();
  const slotGap = 8;
  const slotHeight =
    (teamSize.height - slotGap * (team.length - 1)) / Math.max(1, team.length);

  return (
    <aside
      className="flex min-h-0 flex-col border-l bg-card/40"
      style={{
        backgroundImage: `linear-gradient(to bottom, color-mix(in oklab, ${color} 16%, transparent), color-mix(in oklab, ${color} 5%, transparent))`,
      }}
    >
      <div className="flex h-11 shrink-0 items-center gap-2 border-b px-3">
        <PanelTitle>Opponent</PanelTitle>
        {split && (
          <SplitSelect splits={splits} value={split} onChange={pickSplit} />
        )}
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3">
        {/* trainer card */}
        <div
          className="relative shrink-0 overflow-hidden rounded-xl border p-3"
          style={{
            background:
              `radial-gradient(ellipse 70% 90% at 85% 50%, color-mix(in oklab, ${color} 22%, transparent), transparent 70%), var(--card)`,
          }}
        >
          <div className="flex items-center gap-3">
            <div className="flex size-16 shrink-0 items-center justify-center roomy:size-20">
              {sprite ? (
                <Sprite
                  srcs={trainerSprite(sprite)}
                  alt={selectedTrainer}
                  width={64}
                  height={64}
                  className="roomy:size-20"
                />
              ) : (
                <Users className="size-6 text-subtle-foreground" />
              )}
            </div>
            <div className="min-w-0 flex-1">
              <div className="mb-1 flex items-center justify-between text-[11px] text-subtle-foreground">
                Trainer
                <div className="flex gap-0.5">
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    onClick={() => onSelectTrainer(options[position - 1])}
                    disabled={position <= 0}
                    title="Previous trainer"
                    aria-label="Previous trainer"
                  >
                    <ChevronLeft />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    onClick={() => onSelectTrainer(options[position + 1])}
                    disabled={position >= options.length - 1}
                    title="Next trainer"
                    aria-label="Next trainer"
                  >
                    <ChevronRight />
                  </Button>
                </div>
              </div>
              <TrainerSelect
                trainerDB={trainerDB}
                trainers={inSplit}
                value={selectedTrainer}
                onChange={(v) => {
                  setPickedSplit(split); // clearing the trainer stays in its split
                  onSelectTrainer(v || null);
                }}
                placeholder={inSplit.find((t) => !trainerDB[t].lacks)}
              />
            </div>
          </div>
          {(selectedTrainer || items.length > 0) && (
            <div className="mt-3 flex flex-wrap items-center gap-1.5">
              <Chip title="Nature Power's battle terrain">
                <MapPin className="size-3" />
                <span className="capitalize">{terrain}</span>
              </Chip>
              {items.map((item, i) => (
                <Chip key={i}>
                  <ItemIcon name={item} size={16} />
                  {item}
                </Chip>
              ))}
            </div>
          )}
        </div>

        {team.length === 0 ? (
          <p className="rounded-xl border border-dashed px-4 py-8 text-center text-xs text-muted-foreground">
            Pick a trainer to load their team.
          </p>
        ) : (
          <div
            ref={measureTeam}
            className="grid flex-1"
            style={{
              gap: slotGap,
              minHeight:
                OPPONENT_MIN_HEIGHT * team.length + slotGap * (team.length - 1),
              gridTemplateRows: `repeat(${team.length}, minmax(0, 1fr))`,
            }}
          >
            {team.map((config, idx) => (
              <div key={idx} className="min-h-0 min-w-0">
                <OpponentSlot
                  config={config}
                  nameToId={pokemonData.nameToId}
                  pokemonData={pokemonData}
                  height={slotHeight}
                />
              </div>
            ))}
          </div>
        )}

        {!locked && team.length < 6 && (
          <button
            onClick={onAddSlot}
            className="flex w-full shrink-0 items-center justify-center gap-1.5 rounded-xl border border-dashed py-2 text-sm text-muted-foreground transition-colors hover:border-foreground/20 hover:text-foreground cursor-pointer"
          >
            <Plus className="size-4" /> Add Pokémon
          </button>
        )}
      </div>
    </aside>
  );
}

interface Props {
  pokemonData: PokemonData | null;
  trainerDB: TrainerDB;
  myTeam: PokemonConfig[];
  setMyTeam: (team: PokemonConfig[]) => void;
  oppTeam: PokemonConfig[];
  setOppTeam: (team: PokemonConfig[]) => void;
  trainerItems: string[];
  setTrainerItems: (items: string[]) => void;
  terrain: string;
  setTerrain: (terrain: string) => void;
  run: NuzlockeRun | null;
  onRunChange: (run: NuzlockeRun) => void;
  boxState: BoxState;
  onSetDead: (entry: BoxEntry, dead: boolean) => void;
  onImportSave: (file: File) => void;
  evolutions?: Record<string, Evolution[]>;
  worthStatus: WorthStatus | null;
  searchRunning: boolean;
  onComputeWorth: (trainer: string) => void;
  bestPartyStatus: BestPartyStatus | null;
  bestParty: { result: BestPartyResult; trainer: string } | null; // a pick this page started, to show
  onBestParty: (trainer: string) => void;
  onStopBestParty: () => void;
  onBestPartyClose: () => void;
}

export default function ConfigureView({
  pokemonData,
  trainerDB,
  myTeam,
  setMyTeam,
  oppTeam,
  setOppTeam,
  trainerItems,
  setTrainerItems,
  terrain,
  setTerrain,
  run,
  onRunChange,
  boxState,
  onSetDead,
  onImportSave,
  evolutions,
  worthStatus,
  searchRunning,
  onComputeWorth,
  bestPartyStatus,
  bestParty,
  onBestParty,
  onStopBestParty,
  onBestPartyClose,
}: Props) {
  const { box } = boxState;
  const [oppLocked, setOppLocked] = useState(false);
  const [selectedTrainer, setSelectedTrainer] = useState("");
  // Who just left the party and from which slot, so adding them straight back undoes it
  const [lastRemoved, setLastRemoved] = useState<{
    name: string;
    index: number;
  } | null>(null);
  const savedTrainer = run?.last_trainer; // undefined until the run has loaded

  // Worth computes by itself once the party, trainer, starter or player settles, and again after a search
  // (which stopped it; the backend's cache makes the rerun quick). Worths don't count as a change
  const picking = !!bestPartyStatus?.running;
  const worthBlocked = searchRunning
    ? "Stop the search first"
    : picking
      ? "Wait for the best party"
      : !selectedTrainer
      ? "Pick a trainer first"
      : !run?.starter.species || !run.player
        ? "Choose your starter and player on the Tracker first"
        : null;
  const worthInput = JSON.stringify([
    selectedTrainer,
    run?.starter.species,
    run?.player,
    myTeam.map((m) => ({ ...m, worth: undefined, worth_manual: undefined })), // undefined drops out
  ]);
  const worthSentRef = useRef<string | null>(null);
  useEffect(() => {
    if (searchRunning || picking) worthSentRef.current = null; // either one stops worth
  }, [searchRunning, picking]);
  const partyBlocked = searchRunning
    ? "Stop the search first"
    : !selectedTrainer
      ? "Pick a trainer first"
      : !run?.starter.species || !run.player
        ? "Choose your starter and player on the Tracker first"
        : !box?.some((entry) => !entry.dead)
          ? "Your box has nobody to bring"
          : null;
  useEffect(() => {
    if (worthBlocked || myTeam.length === 0 || worthInput === worthSentRef.current) return;
    const id = window.setTimeout(() => {
      worthSentRef.current = worthInput;
      onComputeWorth(selectedTrainer);
    }, WORTH_SETTLE_MS);
    return () => window.clearTimeout(id);
  }, [worthInput, worthBlocked]);

  // Helper: pad a trainer_items array to always have exactly 4 slots
  function padItems(items: string[] = []): string[] {
    return [...items, "", "", "", ""].slice(0, 4);
  }

  // The run's trainer once both have loaded, or the first one it can meet. A new run empties it, so this
  // also goes back to the start. A pick made here is already selected when its save comes back.
  useEffect(() => {
    if (savedTrainer === undefined || Object.keys(trainerDB).length === 0)
      return;
    if (savedTrainer && savedTrainer === selectedTrainer) return;
    const first = Object.keys(trainerDB).find((t) =>
      trainerPickable(trainerDB[t], run),
    );
    const saved = trainerDB[savedTrainer] && !trainerDB[savedTrainer].lacks;
    loadTrainer(saved ? savedTrainer : (first ?? null));
  }, [trainerDB, savedTrainer]);

  // A starter or gender choice (or the run loading) hid the selected rival variant
  useEffect(() => {
    const selected = trainerDB[selectedTrainer];
    if (selected && !trainerVisible(selected, run)) {
      const first = Object.keys(trainerDB).find((t) =>
        trainerPickable(trainerDB[t], run),
      );
      handleSelectTrainer(first ?? null);
    }
  }, [trainerDB, selectedTrainer, run]);

  function clearBox() {
    setMyTeam([]);
    boxState.commit([]);
  }

  function loadTrainer(trainer: string | null) {
    if (trainer === null) {
      setOppLocked(false);
      setSelectedTrainer("");
      setTrainerItems(["", "", "", ""]);
      setTerrain("plain");
      return;
    }
    setSelectedTrainer(trainer);
    setOppTeam(trainerDB[trainer]?.team ?? []);
    setTrainerItems(padItems(trainerDB[trainer]?.trainer_items));
    setTerrain(trainerDB[trainer]?.terrain ?? "plain");
    setOppLocked(true);
  }

  // Clearing isn't saved: the app reopens on the last real trainer
  function handleSelectTrainer(trainer: string | null) {
    loadTrainer(trainer);
    if (trainer && run) onRunChange({ ...run, last_trainer: trainer });
  }

  if (!pokemonData) {
    return (
      <div className="grid h-full grid-cols-[292px_minmax(0,1fr)_360px] gap-px">
        {[0, 1, 2].map((i) => (
          <div key={i} className="space-y-3 p-4">
            {[0, 1, 2].map((j) => (
              <div
                key={j}
                className="h-24 animate-pulse rounded-xl bg-foreground/5"
              />
            ))}
          </div>
        ))}
      </div>
    );
  }

  const { pokemon } = pokemonData;

  function update(idx: number, updated: PokemonConfig) {
    const next = [...myTeam];
    next[idx] = updated;
    setMyTeam(next);
    // The box follows, unsaved until a search starts or its Save button
    const nextBox = box && boxAfterPartyEdit(box, updated);
    if (nextBox && nextBox !== box) boxState.edit(nextBox);
  }

  function addFromBox(entry: BoxEntry) {
    if (
      entry.dead ||
      myTeam.length >= 6 ||
      myTeam.some((t) => t.name === entry.name)
    )
      return;
    const slot =
      lastRemoved?.name === entry.name ? lastRemoved.index : myTeam.length;
    setLastRemoved(null);
    setMyTeam([
      ...myTeam.slice(0, slot),
      {
        name: entry.name,
        gender: entry.gender,
        level: entry.level,
        ability: entry.ability,
        nature: entry.nature,
        moves: [...entry.moves],
        ivs: { ...entry.ivs },
        item: entry.item ?? undefined,
        friendship: entry.friendship,
        exp: entry.exp,
      },
      ...myTeam.slice(slot),
    ]);
  }

  function removeFromParty(idx: number) {
    setLastRemoved({ name: myTeam[idx].name, index: idx });
    setMyTeam(myTeam.filter((_, i) => i !== idx));
  }

  // Clicking a box slot: in the party it leaves, otherwise it joins (dead or a full party: nothing)
  function toggleFromBox(entry: BoxEntry) {
    if (entry.dead) return;
    const idx = myTeam.findIndex((t) => t.name === entry.name);
    if (idx >= 0) removeFromParty(idx);
    else addFromBox(entry);
  }

  function makeLead(idx: number) {
    setLastRemoved(null);
    setMyTeam([myTeam[idx], ...myTeam.filter((_, i) => i !== idx)]);
  }

  // Apply: the party and the box take the pick, with what the pop-up chose
  function applyPick(choices: PartyChoices) {
    if (!bestParty || !box) return;
    const next = applyBestParty(bestParty.result, choices, box, myTeam, run?.bag ?? {});
    setLastRemoved(null);
    setMyTeam(next.team);
    boxState.edit(next.box);
    onBestPartyClose();
  }

  // Gone if it died or left the box in the meantime
  const putBack =
    lastRemoved && !myTeam.some((t) => t.name === lastRemoved.name)
      ? box?.find((entry) => !entry.dead && entry.name === lastRemoved.name)
      : undefined;

  function addOppSlot() {
    if (oppTeam.length >= 6) return;
    setOppTeam([
      ...oppTeam,
      {
        name: pokemon[0] ?? "",
        gender: "Male",
        level: 5,
        ability: "",
        nature: "Hardy",
        moves: ["", "", "", ""],
      },
    ]);
  }

  return (
    <div className="grid h-full grid-cols-[292px_minmax(0,1fr)_360px] 2xl:grid-cols-[320px_minmax(0,1fr)_420px] roomy:grid-cols-[380px_minmax(0,1fr)_420px]">
      {box === null ? (
        <BoxUnavailable error={boxState.error} onRetry={boxState.retry} />
      ) : (
        <BoxView
          box={box}
          pokemonData={pokemonData}
          onBoxChange={boxState.edit}
          onEdited={(before, after) =>
            setMyTeam(partyAfterEdit(myTeam, before.name, after))
          }
          onSave={() => boxState.save()}
          onClear={clearBox}
          onSetDead={onSetDead}
          onDelete={(entry) =>
            boxState.commit(box.filter((e) => e.id !== entry.id))
          }
          onImportSave={onImportSave}
          dirty={boxState.dirty}
          saved={boxState.saved}
          team={myTeam}
          onToggle={toggleFromBox}
          evolutions={evolutions}
        />
      )}

      {/* My team */}
      <section className="flex min-h-0 flex-col">
        <div className="flex h-11 shrink-0 items-center gap-3 border-b px-4">
          <PanelTitle count={`${myTeam.length}/6`}>Your team</PanelTitle>
          {putBack && (
            <Button
              variant="outline"
              size="xs"
              onClick={() => addFromBox(putBack)}
            >
              <Undo2 />
              Put {displayName(putBack.name)} back
            </Button>
          )}
          {myTeam.length > 0 && (
            <span className="ml-auto truncate text-xs text-subtle-foreground">
              Click a Pokémon in the box to add or remove it · hover a sprite
              for stats
            </span>
          )}
          <BestPartyButton
            status={bestPartyStatus}
            blocked={partyBlocked}
            onStart={() => onBestParty(selectedTrainer)}
            onStop={onStopBestParty}
            className={myTeam.length === 0 ? "ml-auto" : undefined}
          />
          {myTeam.length > 0 && (
            <WorthButton
              status={worthStatus}
              blocked={worthBlocked}
              onCompute={() => {
                worthSentRef.current = worthInput;
                onComputeWorth(selectedTrainer);
              }}
            />
          )}
        </div>
        <PartyGrid
          team={myTeam}
          pokemonData={pokemonData}
          bag={run?.bag ?? {}}
          emptyHint={
            box === null
              ? "Your PC box isn't loaded."
              : box.some((entry) => !entry.dead)
                ? "Click a Pokémon in your PC box to add it."
                : "Your box is empty: use + in the box to add one."
          }
          onChange={update}
          onRemove={removeFromParty}
          onMakeLead={makeLead}
          worthResult={worthStatus?.result ?? null}
        />
      </section>

      <OpponentPanel
        trainerDB={trainerDB}
        run={run}
        selectedTrainer={selectedTrainer}
        onSelectTrainer={handleSelectTrainer}
        team={oppTeam}
        locked={oppLocked}
        trainerItems={trainerItems}
        terrain={terrain}
        pokemonData={pokemonData}
        onAddSlot={addOppSlot}
      />
      {bestParty && (
        <BestPartyDialog
          key={JSON.stringify(bestParty.result.party.map((m) => m.id))}
          result={bestParty.result}
          trainer={bestParty.trainer}
          pokemonData={pokemonData}
          onApply={applyPick}
          onClose={onBestPartyClose}
        />
      )}
    </div>
  );
}
