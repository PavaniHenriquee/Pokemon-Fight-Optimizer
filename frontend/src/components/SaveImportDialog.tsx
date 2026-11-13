import { Download } from "lucide-react";
import { cn } from "@/lib/utils";
import { pokIcon } from "@/lib/sprites";
import { displayName } from "@/lib/format";
import type { ImportPlan, ImportRow } from "@/lib/saveImport";
import type { PokemonData } from "../types";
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

const KIND_LABEL: Record<ImportRow["kind"], string> = {
  new: "New",
  updated: "Updated",
  same: "No change",
  skipped: "Skipped",
};

const KIND_CLASS: Record<ImportRow["kind"], string> = {
  new: "text-good",
  updated: "text-warn",
  same: "text-subtle-foreground",
  skipped: "text-bad",
};

function Row({ row, pokemonData }: { row: ImportRow; pokemonData: PokemonData }) {
  const id = pokemonData.nameToId[row.species];
  const level = row.after ? `Lv. ${row.after.level}` : "";
  return (
    <li className="flex items-start gap-2 py-1.5">
      <div className="flex h-[30px] w-10 shrink-0 items-center justify-center">
        {id && (
          <Sprite
            srcs={pokIcon(id)}
            alt={row.species}
            width={40}
            height={30}
            className={cn("max-w-none", row.dead && "opacity-70 grayscale")}
          />
        )}
      </div>
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2">
          <span className="truncate text-sm font-medium">
            {displayName(row.species) || "Unknown"}
          </span>
          <span className="num text-xs text-muted-foreground">{level}</span>
          {row.dead && <span className="text-xs text-bad">Death box</span>}
          <span className={cn("ml-auto shrink-0 text-xs font-medium", KIND_CLASS[row.kind])}>
            {KIND_LABEL[row.kind]}
          </span>
        </div>
        {row.changes.length > 0 && (
          <p className="text-xs text-muted-foreground">{row.changes.join(" · ")}</p>
        )}
        {row.notes.map((note) => (
          <p key={note} className="text-xs text-subtle-foreground">
            {note}
          </p>
        ))}
      </div>
    </li>
  );
}

export default function SaveImportDialog({
  plan,
  fileName,
  pokemonData,
  onConfirm,
  onCancel,
}: {
  plan: ImportPlan;
  fileName: string;
  pokemonData: PokemonData;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const count = (kind: ImportRow["kind"]) => plan.rows.filter((row) => row.kind === kind).length;
  const nothing = plan.rows.every((row) => row.kind === "skipped");
  return (
    <Dialog open onOpenChange={(open) => !open && onCancel()}>
      <DialogContent className="sm:max-w-[560px]">
        <DialogHeader>
          <DialogTitle>Import from {fileName}</DialogTitle>
          <DialogDescription>
            {count("new")} new, {count("updated")} updated, {count("skipped")} skipped. Nothing is
            removed from your box, and the game's last PC box is read as the death box.
          </DialogDescription>
        </DialogHeader>

        {plan.rows.length === 0 ? (
          <p className="py-6 text-center text-sm text-muted-foreground">
            The save has no Pokémon.
          </p>
        ) : (
          <ul className="-my-1 max-h-[55vh] divide-y divide-border overflow-y-auto pr-1">
            {plan.rows.map((row, i) => (
              <Row key={i} row={row} pokemonData={pokemonData} />
            ))}
          </ul>
        )}
        {plan.broken > 0 && (
          <p className="text-xs text-bad">
            {plan.broken} Pokémon in the save couldn't be read and were left out.
          </p>
        )}

        <DialogFooter>
          <Button variant="outline" onClick={onCancel}>
            Cancel
          </Button>
          <Button onClick={onConfirm} disabled={nothing}>
            <Download /> Import
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
