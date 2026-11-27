import { useState } from "react";
import { AlertTriangle, ArrowRight, Check } from "lucide-react";
import { cn } from "@/lib/utils";
import { pokIcon } from "@/lib/sprites";
import { displayName, fmtPct } from "@/lib/format";
import {
  chosenMember,
  defaultChoices,
  evolutionKey,
  hasQuestions,
  heldEvolution,
  moveKey,
  STAGE_NAMES,
  type PartyChoices,
} from "@/lib/bestParty";
import type {
  BestPartyResult,
  HeldOff,
  PartyMember,
  PartyOdds,
  PokemonData,
} from "../types";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "./ui/dialog";
import { Button } from "./ui/button";
import { Sprite } from "./common/Sprite";
import { ItemIcon } from "./common/ItemIcon";
import { Chip } from "./common/Badges";

const names = (list: string[]) => list.map(displayName).join(", ");

function Odds({ odds }: { odds: PartyOdds | null }) {
  if (!odds) return <span className="text-subtle-foreground">not measured (out of time)</span>;
  // Deaths count in a win only, so with no win there's nothing to show
  return (
    <span className="num">
      {fmtPct(odds.win)} wins{odds.win > 0 && ` · ${odds.dead.toFixed(2)} deaths`}
    </span>
  );
}

function MemberRow({
  member,
  lead,
  pokemonData,
}: {
  member: PartyMember;
  lead: boolean;
  pokemonData: PokemonData;
}) {
  const id = pokemonData.nameToId[member.name];
  const { was } = member;
  const itemChanged = (was.item ?? null) !== (member.item ?? null);
  const learned = new Map(member.learns.map((learn) => [learn.move, learn]));
  return (
    <li className="flex items-start gap-3 py-2">
      <div className="flex h-[30px] w-10 shrink-0 items-center justify-center">
        {id && (
          <Sprite srcs={pokIcon(id)} alt={member.name} width={40} height={30} className="max-w-none" />
        )}
      </div>
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex items-center gap-2">
          <span className="truncate font-medium">
            {was.name !== member.name && `${displayName(was.name)} → `}
            {displayName(member.name)}
          </span>
          <span className="num shrink-0 text-xs text-muted-foreground">
            Lv. {was.level !== member.level && `${was.level} → `}
            {member.level}
          </span>
          {lead && <Chip tone="primary">Lead</Chip>}
          <span className="ml-auto flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
            {itemChanged && was.item && (
              <>
                <ItemIcon name={was.item} size={18} />
                <ArrowRight className="size-3" />
              </>
            )}
            {member.item ? <ItemIcon name={member.item} size={18} /> : itemChanged && "No item"}
          </span>
        </div>
        <div className="flex flex-wrap gap-1">
          {member.moves.map((move) => {
            const learn = learned.get(move);
            const doubtful = !!learn?.doubt.length;
            return (
              <Chip key={move} tone={doubtful ? "warn" : learn ? "good" : "neutral"}>
                {doubtful && <AlertTriangle className="size-3" />}
                {move}
              </Chip>
            );
          })}
        </div>
        {member.learns.length > 0 && (
          <p className="text-xs text-muted-foreground">
            {member.learns
              .map(
                (learn) =>
                  `Learns ${learn.move}${learn.at ? ` at ${learn.at}` : ""}` +
                  (learn.replaces ? ` in place of ${learn.replaces}` : ""),
              )
              .join(" · ")}
          </p>
        )}
        {member.evolves.map((evo) => (
          <p key={evo.at} className="text-xs text-muted-foreground">
            Evolves into {displayName(evo.into)} at {evo.at}
          </p>
        ))}
        {(member.beats.length > 0 || member.first.length > 0) && (
          <p className="text-xs text-subtle-foreground">
            {member.beats.length > 0 && `Beats ${names(member.beats)}`}
            {member.beats.length > 0 && member.first.length > 0 && " · "}
            {member.first.length > 0 && `moves first against ${names(member.first)}`}
          </p>
        )}
      </div>
    </li>
  );
}

// What the pick adds up to, and what it left out
function Notes({ result }: { result: BestPartyResult }) {
  const byId = new Map(result.party.map((m) => [m.id, displayName(m.name)]));
  const notes: { text: string; tone?: "warn" }[] = [];
  if (result.keep_current) notes.push({ text: "Your party does at least as well: you can keep it." });
  if (result.before_the_boss)
    notes.push({
      text: "Before the Gym Leader: only the level-ups that still win cleanly, so everyone stays under the cap for the Gym Leader.",
    });
  if (result.kept_back.length > 0)
    notes.push({
      text: `Kept back: ${names(result.kept_back.map((n) => n.name))}. This fight's exp could take them past the level cap.`,
    });
  if (result.warnings.length > 0)
    notes.push({
      text: `${names(result.warnings.map((n) => n.name))} could pass the level cap in this fight, but the clean win needs them.`,
      tone: "warn",
    });
  for (const combo of result.combos)
    notes.push({
      text: `Combo: ${combo.name} from ${combo.by.map((id) => byId.get(id)).join(", ")}, for ${combo.helps.map((id) => byId.get(id)).join(", ")}.`,
    });
  if (result.left_out.length > 0)
    notes.push({
      text: `Left out: ${result.left_out.map((n) => `${displayName(n.name)} (${n.why})`).join(", ")}.`,
    });
  if (result.prices === "default")
    notes.push({ text: "The box's worth ran out of time, so every death counted as 100.", tone: "warn" });
  if (result.stopped.length > 0)
    notes.push({
      text: `Time ran out while ${result.stopped.map((s) => STAGE_NAMES[s] ?? s).join(", ")}: this is the best found by then.`,
      tone: "warn",
    });
  if (notes.length === 0) return null;
  return (
    <ul className="space-y-1 text-xs">
      {notes.map((note) => (
        <li key={note.text} className={note.tone === "warn" ? "text-warn" : "text-muted-foreground"}>
          {note.text}
        </li>
      ))}
    </ul>
  );
}

function Option({
  picked,
  disabled,
  onPick,
  label,
  detail,
  odds,
}: {
  picked: boolean;
  disabled: boolean;
  onPick: () => void;
  label: string;
  detail?: string;
  odds: PartyOdds | null;
}) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onPick}
      className={cn(
        "flex min-w-0 flex-1 cursor-pointer flex-col items-start gap-0.5 rounded-lg border px-3 py-2 text-left text-xs transition-colors disabled:cursor-default disabled:opacity-50",
        picked ? "border-primary bg-primary/10" : "hover:bg-muted",
      )}
    >
      <span className="flex items-center gap-1.5 text-sm font-medium">
        {picked && <Check className="size-3.5 text-primary" />}
        {label}
      </span>
      {detail && <span className="text-muted-foreground">{detail}</span>}
      <span className="text-muted-foreground">
        <Odds odds={odds} />
      </span>
    </button>
  );
}

function heldText(held: HeldOff): string {
  const awaited = held.for.length > 0 ? ` for ${held.for.join(", ")}` : "";
  return held.evolves_at
    ? `Waits until ${held.until}${awaited}, then evolves at ${held.evolves_at}`
    : `Stays ${displayName(held.name)}${held.for.length > 0 ? ` and learns ${held.for.join(", ")}` : ""}`;
}

// The pop-up before Apply: a yes or no for each evolution and each doubtful move, the odds both ways
function Questions({
  result,
  choices,
  onChoose,
}: {
  result: BestPartyResult;
  choices: PartyChoices;
  onChoose: (key: string, value: boolean) => void;
}) {
  const rows: React.ReactNode[] = [];
  for (const member of result.party) {
    const held = heldEvolution(member, choices);
    for (const evo of member.evolves) {
      const key = evolutionKey(member, evo);
      const after = !!held && held.at < evo.at; // an earlier one held off: this one doesn't happen
      rows.push(
        <li key={key} className="space-y-1.5 py-2">
          <p className="font-medium">
            {displayName(evo.from)} → {displayName(evo.into)} at {evo.at}
          </p>
          {after && (
            <p className="text-xs text-subtle-foreground">
              Held off at {held.at}, so it doesn't get this far.
            </p>
          )}
          <div className="flex gap-2">
            <Option
              picked={choices[key] !== false}
              disabled={after}
              onPick={() => onChoose(key, true)}
              label="Evolve"
              odds={result}
            />
            <Option
              picked={choices[key] === false}
              disabled={after || !evo.held_off}
              onPick={() => onChoose(key, false)}
              label="Hold off"
              detail={evo.held_off ? heldText(evo.held_off) : "Not measured"}
              odds={evo.held_off?.odds ?? null}
            />
          </div>
        </li>,
      );
    }
    const moves = chosenMember(member, { ...choices, ...doubtsOn(member) }).moves;
    for (const learn of member.learns) {
      if (learn.doubt.length === 0) continue;
      const key = moveKey(member, learn);
      const gone = !moves.includes(learn.move); // the held-off version doesn't learn it
      rows.push(
        <li key={key} className="space-y-1.5 py-2">
          <p className="font-medium">
            {displayName(member.name)}: {learn.move} in place of {learn.replaces}
          </p>
          <p className="text-xs text-warn">
            {gone
              ? "The held-off version doesn't learn it."
              : `With it, ${displayName(member.name)} needs more hits on ${names(learn.doubt)}.`}
          </p>
          <div className="flex gap-2">
            <Option
              picked={choices[key] !== false}
              disabled={gone}
              onPick={() => onChoose(key, true)}
              label={`Learn ${learn.move}`}
              odds={result}
            />
            <Option
              picked={choices[key] === false}
              disabled={gone}
              onPick={() => onChoose(key, false)}
              label={`Keep ${learn.replaces}`}
              odds={learn.without}
            />
          </div>
        </li>,
      );
    }
  }
  return <ul className="-my-1 max-h-[60vh] divide-y divide-border overflow-y-auto pr-1">{rows}</ul>;
}

// The member's doubtful moves all learned, to see which ones its chosen version has
function doubtsOn(member: PartyMember): PartyChoices {
  return Object.fromEntries(member.learns.map((learn) => [moveKey(member, learn), true]));
}

export default function BestPartyDialog({
  result,
  trainer,
  pokemonData,
  onApply,
  onClose,
}: {
  result: BestPartyResult;
  trainer: string;
  pokemonData: PokemonData;
  onApply: (choices: PartyChoices) => void;
  onClose: () => void;
}) {
  const [choices, setChoices] = useState<PartyChoices>(() => defaultChoices(result));
  const [asking, setAsking] = useState(false);
  const ask = hasQuestions(result);
  return (
    <>
      <Dialog open onOpenChange={(open) => !open && onClose()}>
        <DialogContent className="sm:max-w-[680px]">
          <DialogHeader>
            <DialogTitle>Best party against {trainer}</DialogTitle>
            <DialogDescription>
              <Odds odds={result} /> in a win
              {result.current && (
                <>
                  {" "}
                  · your party: <Odds odds={result.current} />
                </>
              )}
              {result.level_ups > 0 && ` · ${result.level_ups} level-ups`}
            </DialogDescription>
          </DialogHeader>
          <ul className="-my-1 max-h-[55vh] divide-y divide-border overflow-y-auto pr-1">
            {result.party.map((member, i) => (
              <MemberRow key={member.id} member={member} lead={i === 0} pokemonData={pokemonData} />
            ))}
          </ul>
          <Notes result={result} />
          <DialogFooter>
            <Button variant="outline" onClick={onClose}>
              Close
            </Button>
            <Button onClick={() => (ask ? setAsking(true) : onApply(choices))}>
              <Check /> Apply
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
      {asking && (
        <Dialog open onOpenChange={(open) => !open && setAsking(false)}>
          <DialogContent className="sm:max-w-[560px]">
            <DialogHeader>
              <DialogTitle>Before applying</DialogTitle>
              <DialogDescription>
                An evolution starts on the better odds. A doubtful move starts on No, unless it wins at least
                1 point more or loses 0.1 fewer. Each one was measured alone, with the rest of the pick as it
                is.
              </DialogDescription>
            </DialogHeader>
            <Questions
              result={result}
              choices={choices}
              onChoose={(key, value) => setChoices((prev) => ({ ...prev, [key]: value }))}
            />
            <DialogFooter>
              <Button variant="outline" onClick={() => setAsking(false)}>
                Back
              </Button>
              <Button onClick={() => onApply(choices)}>
                <Check /> Apply
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      )}
    </>
  );
}
