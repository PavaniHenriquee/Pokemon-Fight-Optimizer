import type { ReactNode } from "react";
import { Minus, Package, Plus, X } from "lucide-react";
import { withBag } from "@/lib/nuzlocke";
import { itemIcon } from "@/lib/sprites";
import type { NuzlockeRun } from "../types";
import { ItemSelect } from "./PokemonSlots";
import { Button } from "./ui/button";
import { Sprite } from "./common/Sprite";

function BagRow({
  item,
  count,
  onChange,
}: {
  item: string;
  count: number;
  onChange: (change: number) => void;
}) {
  return (
    <div className="group flex h-11 min-w-0 items-center gap-2 rounded-lg bg-foreground/5 pr-1.5 pl-2">
      <span className="flex size-6 shrink-0 items-center justify-center">
        <Sprite
          srcs={itemIcon(item)}
          alt=""
          width={24}
          height={24}
          fallback={<Package className="size-4 text-subtle-foreground" />}
        />
      </span>
      <span className="min-w-0 flex-1 truncate text-xs font-medium" title={item}>
        {item}
      </span>
      <Button
        variant="ghost"
        size="icon-xs"
        title="One less"
        aria-label={`One less ${item}`}
        onClick={() => onChange(-1)}
      >
        <Minus />
      </Button>
      <span className="num w-6 text-center text-sm font-semibold">{count}</span>
      <Button
        variant="ghost"
        size="icon-xs"
        title="One more"
        aria-label={`One more ${item}`}
        onClick={() => onChange(1)}
      >
        <Plus />
      </Button>
      <Button
        variant="ghost"
        size="icon-xs"
        title="Take it out of the bag"
        aria-label={`Remove ${item}`}
        className="opacity-0 transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
        onClick={() => onChange(-count)}
      >
        <X />
      </Button>
    </div>
  );
}

// ─── Exported: the Tracker's Bag tab ──────────────────────────────────────────

export default function BagTracker({
  run,
  items,
  tabs,
  onChange,
}: {
  run: NuzlockeRun;
  items: string[]; // every item a Pokémon can hold
  tabs: ReactNode; // the Pokémon / Items / Bag switch, at the start of the bar
  onChange: (run: NuzlockeRun) => void;
}) {
  const bag = Object.entries(run.bag).sort(([a], [b]) => a.localeCompare(b));
  const total = bag.reduce((sum, [, count]) => sum + count, 0);

  return (
    <div className="mx-auto max-w-6xl px-4 pb-6">
      <div className="sticky top-0 z-20 flex flex-wrap items-center gap-2 bg-background py-3">
        {tabs}
        <div className="min-w-48 flex-1">
          {/* Always empty: picking an item adds one of it */}
          <ItemSelect
            value=""
            onChange={(item) => item && onChange(withBag(run, item, 1))}
            items={items}
            placeholder="Add an item to the bag"
          />
        </div>
        <span className="num text-xs text-subtle-foreground">
          {bag.length} {bag.length === 1 ? "item" : "items"} · {total} in all
        </span>
      </div>

      {bag.length === 0 ? (
        <p className="py-8 text-center text-sm text-subtle-foreground">
          The bag is empty. Add an item above, or tick it on the Items tab.
        </p>
      ) : (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(250px,1fr))] gap-2">
          {bag.map(([item, count]) => (
            <BagRow
              key={item}
              item={item}
              count={count}
              onChange={(change) => onChange(withBag(run, item, change))}
            />
          ))}
        </div>
      )}
      <p className="mt-4 text-[11px] text-subtle-foreground">
        Count what your Pokémon hold too: in Setup the party can only hold what's here, as many
        times as you have it.
      </p>
    </div>
  );
}
