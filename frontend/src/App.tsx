import { useState, useEffect, useMemo, useCallback, useRef } from "react";
import { Loader2, Search, Settings2, Unplug } from "lucide-react";
import { toast } from "sonner";
import type {
  TreeNode,
  ActionData,
  WSMessage,
  WorthStatus,
  BestPartyResult,
  BestPartyStatus,
  PokemonData,
  PokemonConfig,
  TrainerDB,
  EncounterDB,
  ItemLocationDB,
  NuzlockeRun,
  BoxEntry,
} from "./types";
import { WS_URL, API_URL, getJSON, postJSON } from "./lib/api";
import {
  EMPTY_RUN,
  deathChanges,
  makeLineOf,
  partyAfterEdit,
  setDeadInBox,
  setDeadInRun,
} from "./lib/nuzlocke";
import { useBox } from "./lib/useBox";
import { readSave } from "./lib/saveReader";
import { planImport, type ImportPlan } from "./lib/saveImport";
import TopBar, { type View } from "./components/TopBar";
import PathRail from "./components/PathRail";
import BattleView from "./components/BattleView";
import ActionPanel from "./components/ActionPanel";
import OutcomeInspector from "./components/OutcomeInspector";
import ConfigureView from "./components/ConfigureView";
import ContinueModal from "./components/ContinueModal";
import TrackerView from "./components/TrackerView";
import SaveImportDialog from "./components/SaveImportDialog";
import { Button } from "./components/ui/button";
import { Toaster } from "./components/ui/sonner";
import { TooltipProvider } from "./components/ui/tooltip";

// Build a flat id→node map so we can look up any node in O(1).
// This runs whenever the tree updates (once per second).
function buildNodeMap(node: TreeNode, map = new Map<string, TreeNode>()) {
  map.set(node.id, node);
  for (const action of Object.values(node.actions)) {
    for (const child of action.nodes) buildNodeMap(child, map);
  }
  return map;
}

const AUTO_CONTINUE_KEY = "pbo.autoContinue";
// The WebSocket quiet this long asks /health, which gets this long to answer before the backend
// counts as not responding. Generous: Continue on a big tree holds the backend a few seconds
const QUIET_MS = 10_000;
const HEALTH_TIMEOUT_MS = 5_000;

// On until switched off
function readAutoContinue(): boolean {
  try {
    return localStorage.getItem(AUTO_CONTINUE_KEY) !== "0";
  } catch {
    return true;
  }
}

export default function App() {
  // ── state ──────────────────────────────────────────────────────────────────
  // useState(initialValue) declares a piece of state.
  // Re-renders happen whenever you call the setter (setTree, setPathIds, etc.)

  const [tree, setTree] = useState<TreeNode | null>(null);
  const [running, setRunning] = useState(false);
  const [worthStatus, setWorthStatus] = useState<WorthStatus | null>(null);
  const worthJobRef = useRef<number | null>(null); // the worth job this page started, until its result lands
  const [bestPartyStatus, setBestPartyStatus] = useState<BestPartyStatus | null>(null);
  const partyJobRef = useRef<number | null>(null); // the best-party pick this page started, until it ends
  // That pick once it's done, for Setup's dialog
  const [bestParty, setBestParty] = useState<{ result: BestPartyResult; trainer: string } | null>(null);
  const [connected, setConnected] = useState(false);
  const [everConnected, setEverConnected] = useState(false);
  const [compiling, setCompiling] = useState(false); // backend warm-up still compiling
  const [frozen, setFrozen] = useState(false); // the socket is open but the backend stopped answering
  const [restarting, setRestarting] = useState(false);
  const [actualIterations, setActualIterations] = useState(0);
  const [displayIterations, setDisplayIterations] = useState(0);
  const prevDisplayRef = useRef(0); // tracks where animation is currently at
  const lastErrorRef = useRef<string | null>(null); // last search crash already shown
  const [view, setView] = useState<View>("configure");
  const [pokemonData, setPokemonData] = useState<PokemonData | null>(null);
  const [trainerDB, setTrainerDB] = useState<TrainerDB>({});
  const [myTeam, setMyTeam] = useState<PokemonConfig[]>([]);
  const [oppTeam, setOppTeam] = useState<PokemonConfig[]>([]);
  const [stoppedBy, setStoppedBy] = useState<WSMessage["stopped_by"]>(null);
  const [settled, setSettled] = useState(false);
  // Picking an outcome starts the search again from it. Remembered across launches
  const [autoContinue, setAutoContinue] = useState(readAutoContinue);
  const continuing = useRef(false); // an auto-continue request is on its way
  const [continueNodeId, setContinueNodeId] = useState<string | null>(null);
  const [sessionActive, setSessionActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const [trainerItems, setTrainerItems] = useState<string[]>(["", "", "", ""]);
  const [terrain, setTerrain] = useState("plain");
  const [encounterDB, setEncounterDB] = useState<EncounterDB | null>(null);
  const [itemDB, setItemDB] = useState<ItemLocationDB | null>(null);
  const [run, setRun] = useState<NuzlockeRun | null>(null); // null until loaded: see TrackerView
  const [trackerError, setTrackerError] = useState<string | null>(null);
  const runSaves = useRef<Promise<unknown>>(Promise.resolve()); // one at a time, in order
  // A game save read and waiting for a yes: what importing it would change
  const [saveImport, setSaveImport] = useState<{ plan: ImportPlan; fileName: string } | null>(null);

  const loadTracker = useCallback(() => {
    const onError = (e: Error) => setTrackerError(e.message);
    getJSON<EncounterDB>("/encounters").then(setEncounterDB).catch(onError);
    getJSON<ItemLocationDB>("/item-locations").then(setItemDB).catch(onError);
    getJSON<NuzlockeRun>("/nuzlocke").then(setRun).catch(onError);
  }, []);

  const boxState = useBox(everConnected);
  const lineOf = useMemo(() => makeLineOf(encounterDB), [encounterDB]);

  function saveRun(next: NuzlockeRun) {
    setRun(next);
    runSaves.current = runSaves.current
      .then(() => postJSON("/nuzlocke", next))
      .catch((e: Error) =>
        toast.error("Couldn't save the Nuzlocke run", { description: e.message }),
      );
  }

  // A death on the tracker moves its evolution line in the box too, and takes it out of the party
  function changeRun(next: NuzlockeRun) {
    const changes = run ? deathChanges(run, next) : [];
    saveRun(next);
    const { box } = boxState;
    if (box) {
      const nextBox = changes.reduce(
        (entries, { species, dead }) => setDeadInBox(entries, lineOf, species, dead),
        box,
      );
      if (nextBox !== box) boxState.commit(nextBox);
    }
    const died = new Set(changes.filter((c) => c.dead).map((c) => lineOf(c.species)));
    if (myTeam.some((member) => died.has(lineOf(member.name)))) {
      setMyTeam(myTeam.filter((member) => !died.has(lineOf(member.name))));
    }
  }

  // The same thing from the box's side
  function setBoxEntryDead(entry: BoxEntry, dead: boolean) {
    if (!boxState.box) return;
    boxState.commit(setDeadInBox(boxState.box, lineOf, entry.name, dead));
    if (run) {
      const nextRun = setDeadInRun(run, lineOf, entry.name, dead);
      if (nextRun !== run) saveRun(nextRun);
    }
    if (dead) setMyTeam(myTeam.filter((member) => lineOf(member.name) !== lineOf(entry.name)));
  }

  // A box Pokémon stored or edited from the Tracker, with the run change that goes with it. The Tracker
  // has no Save button, so it saves right away. An edit reaches its copy in the party too.
  function storeFromTracker(entry: BoxEntry, nextRun?: NuzlockeRun) {
    const { box } = boxState;
    if (!box) return;
    const before = box.find((e) => e.id === entry.id);
    boxState.commit(before ? box.map((e) => (e.id === entry.id ? entry : e)) : [...box, entry]);
    if (before) setMyTeam(partyAfterEdit(myTeam, before.name, entry));
    if (nextRun) saveRun(nextRun);
  }

  // Clearing a tracker row takes its Pokémon out of the box and the party too
  function clearTrackerRow(nextRun: NuzlockeRun, entry?: BoxEntry) {
    saveRun(nextRun);
    if (entry && boxState.box) {
      boxState.commit(boxState.box.filter((e) => e.id !== entry.id));
      setMyTeam(myTeam.filter((member) => member.name !== entry.name));
    }
  }

  // A game save picked in the box: read it and show what it would change
  async function openSaveImport(file: File) {
    const { box } = boxState;
    if (!box || !run || !pokemonData || !encounterDB) {
      toast.error("Still loading: try again in a moment");
      return;
    }
    try {
      const save = readSave(new Uint8Array(await file.arrayBuffer()));
      setSaveImport({
        plan: planImport(save, box, run, pokemonData, encounterDB, lineOf),
        fileName: file.name,
      });
    } catch (e) {
      toast.error("Couldn't read the save", {
        description: e instanceof Error ? e.message : String(e),
      });
    }
  }

  // The box and the Tracker save right away, like a catch logged on the Tracker. The party follows:
  // an updated Pokémon's copy changes with it and a dead one leaves.
  function applySaveImport(plan: ImportPlan) {
    boxState.commit(plan.box);
    saveRun(plan.run);
    let team = myTeam;
    for (const row of plan.rows) {
      if (row.before && row.after) team = partyAfterEdit(team, row.before.name, row.after);
    }
    const dead = new Set(plan.box.filter((e) => e.dead).map((e) => lineOf(e.name)));
    setMyTeam(team.filter((member) => !dead.has(lineOf(member.name))));
    setSaveImport(null);
    toast.success("Save imported");
  }

  // A new run is the tracker and the box: what's left in the box would block its lines
  function startNewRun() {
    saveRun(EMPTY_RUN);
    boxState.commit([]);
    setMyTeam([]);
  }

  // Data loads once the backend is reachable (in Electron the window can open first)
  useEffect(() => {
    if (!everConnected) return;
    getJSON<TrainerDB>("/trainers").then(setTrainerDB).catch(console.error);
    loadTracker();
  }, [everConnected, loadTracker]);

  useEffect(() => {
    const from = prevDisplayRef.current;
    const to = actualIterations;
    if (from === to) return;

    const duration = 1850;
    const startTime = performance.now();

    const animate = (now: number) => {
      const t = Math.min((now - startTime) / duration, 1);
      const eased = Math.sqrt(t); // ease-out: fast start, slows near target
      const current = Math.round(from + (to - from) * eased);
      prevDisplayRef.current = current;
      setDisplayIterations(current);
      if (t < 1) requestAnimationFrame(animate);
      else {
        prevDisplayRef.current = to;
        setDisplayIterations(to);
      }
    };

    const rafId = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(rafId);
  }, [actualIterations]);

  // pathIds is our navigation: an array of node IDs from root → current.
  // [] = we're at the root.  ["42", "108"] = two levels deep.
  const [pathIds, setPathIds] = useState<string[]>([]);
  // Same length as pathIds: what the foe did on each step, the outcome dropdown it was picked under
  const [pathMoves, setPathMoves] = useState<(string | null)[]>([]);

  // Which action card is selected (drives the outcome inspector). null = nothing selected.
  const [selectedKey, setSelectedKey] = useState<string | null>(null);

  // ── derived values ─────────────────────────────────────────────────────────
  // useMemo runs the function and caches the result until a dependency changes.
  // This one rebuilds the flat node map whenever the tree snapshot changes.
  const nodeMap = useMemo(
    () => (tree ? buildNodeMap(tree) : new Map<string, TreeNode>()),
    [tree], // dependency: only rebuild when `tree` changes
  );

  // The node the user is currently looking at.
  // Falls back to root if a node was pruned from the latest snapshot.
  const currentNode = useMemo((): TreeNode | null => {
    if (!tree) return null;
    if (pathIds.length === 0) return tree;
    return nodeMap.get(pathIds[pathIds.length - 1]) ?? tree;
  }, [tree, pathIds, nodeMap]);

  const selectedAction: ActionData | null =
    currentNode && selectedKey
      ? (currentNode.actions[selectedKey] ?? null)
      : null;

  // ── WebSocket ───────────────────────────────────────────────────────────────
  // useEffect runs after the component mounts (appears on screen).
  // The empty [] dependency array means "run once, never again".
  // The return value is a cleanup function: runs when the component unmounts.
  // A dropped connection retries with backoff (1s, 2s, 4s, then every 5s).
  useEffect(() => {
    let ws: WebSocket | null = null;
    let retryId: number | undefined;
    let delay = 1000;
    let disposed = false;
    let lastMessage = Date.now();
    let probing = false;

    // Events from a socket this effect already disposed are ignored: in dev, StrictMode mounts
    // the effect twice and the first socket's late "close" would mark the live one offline.
    const connect = () => {
      const socket = new WebSocket(WS_URL);
      ws = socket;
      socket.onopen = () => {
        if (disposed) return;
        delay = 1000;
        lastMessage = Date.now();
        setConnected(true);
        setEverConnected(true);
      };
      socket.onclose = () => {
        if (disposed) return;
        setConnected(false);
        setFrozen(false);
        retryId = window.setTimeout(connect, delay);
        delay = Math.min(delay * 2, 5000);
      };
      socket.onerror = () => socket.close(); // onclose schedules the retry
      socket.onmessage = (e) => {
        if (disposed) return;
        lastMessage = Date.now();
        setConnected(true);
        setFrozen(false);
        const msg: WSMessage = JSON.parse(e.data);
        setActualIterations(msg.iterations);
        setRunning(msg.running);
        setStoppedBy(msg.stopped_by ?? null);
        setSettled(!!msg.settled);
        setCompiling(!!msg.compiling);
        if (msg.type === "tree_update" && msg.tree) setTree(msg.tree);
        const worth = msg.worth ?? null;
        setWorthStatus(worth);
        // The job this page started fills the party's worths once, by name; a manual edit wins until the next one
        if (worth && !worth.running && worth.id === worthJobRef.current) {
          worthJobRef.current = null;
          const result = worth.result;
          if (result) {
            setMyTeam((team) =>
              team.map((m) =>
                result[m.name] && !m.worth_manual ? { ...m, worth: result[m.name].worth } : m,
              ),
            );
          } else if (worth.error) {
            const lines = worth.error.trim().split("\n");
            toast.error("Computing worth failed", { description: lines[lines.length - 1] });
          }
        }
        const party = msg.best_party ?? null;
        setBestPartyStatus(party);
        // The pick this page started opens its dialog once. Stopped (a search, or Stop): nothing to show
        if (party && !party.running && party.id === partyJobRef.current) {
          partyJobRef.current = null;
          if (party.result) setBestParty({ result: party.result, trainer: party.trainer });
          else if (party.error) {
            const lines = party.error.trim().split("\n");
            toast.error("Picking the best party failed", { description: lines[lines.length - 1] });
          }
        }
        if (msg.error && msg.error !== lastErrorRef.current) {
          lastErrorRef.current = msg.error;
          const lines = msg.error.trim().split("\n");
          toast.error("The search stopped with an error", {
            description: lines[lines.length - 1],
          });
        }
      };
    };

    // The backend sends every second. After QUIET_MS without a message, /health tells a WebSocket
    // loop busy with a big tree from a backend that stopped answering (the socket itself stays open)
    const watchdog = window.setInterval(() => {
      if (probing || ws?.readyState !== WebSocket.OPEN || Date.now() - lastMessage < QUIET_MS) return;
      probing = true;
      fetch(`${API_URL}/health`, { signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS) })
        .then((res) => !disposed && setFrozen(!res.ok))
        .catch(() => !disposed && setFrozen(true))
        .finally(() => (probing = false));
    }, 2000);

    connect();
    return () => {
      // cleanup: stop retrying and close the WebSocket when the app unmounts
      disposed = true;
      window.clearTimeout(retryId);
      window.clearInterval(watchdog);
      ws?.close();
    };
  }, []);

  // ── navigation ─────────────────────────────────────────────────────────────
  // useCallback memoises a function so child components don't re-render
  // unnecessarily just because App re-rendered.

  const navigateTo = useCallback((nodeId: string, oppMove: string | null) => {
    setPathIds((prev) => [...prev, nodeId]);
    setPathMoves((prev) => [...prev, oppMove]);
    setSelectedKey(null);
  }, []);

  const goBack = useCallback(() => {
    setPathIds((prev) => prev.slice(0, -1));
    setPathMoves((prev) => prev.slice(0, -1));
    setSelectedKey(null);
  }, []);

  // Path rail: depth 0 = root, depth n = the n-th step
  const jumpTo = useCallback((depth: number) => {
    setPathIds((prev) => prev.slice(0, depth));
    setPathMoves((prev) => prev.slice(0, depth));
    setSelectedKey(null);
  }, []);

  // ── action click handler ───────────────────────────────────────────────────
  // If there's exactly 1 outcome and 1 thing the foe could have done, there's nothing to pick in the
  // inspector and we navigate directly.
  const handleActionClick = (key: string) => {
    const action = currentNode?.actions[key];
    if (!action) return;
    if (action.nodes.length === 1 && action.opp_moves.length <= 1) {
      pickOutcome(action.nodes[0].id, action.opp_moves[0]?.label ?? null);
    } else {
      setSelectedKey(key);
    }
  };

  // ──Timer───────────────────────────────────────────────────────────
  const [startTime, setStartTime] = useState<number | null>(null);
  const [elapsed, setElapsed] = useState(0);

  // tick every second while running
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => {
      setElapsed(Date.now() - (startTime ?? Date.now()));
    }, 1000);
    return () => clearInterval(id);
  }, [running, startTime]);

  // A search started from a node: the tree and the path start over from it
  const onContinued = () => {
    setSessionActive(true);
    setTree(null);
    setPathIds([]);
    setPathMoves([]);
    setSelectedKey(null);
    setStartTime(Date.now());
    setElapsed(0);
    // The counter starts over too, not down from the last search's count
    prevDisplayRef.current = 0;
    setDisplayIterations(0);
    setActualIterations(0);
    setSettled(false);
  };

  // An outcome picked. With Auto-continue on, the search starts again from it with the node's HP
  // (Continue from here sets the real one)
  const pickOutcome = async (nodeId: string, oppMove: string | null) => {
    if (continuing.current) return;
    navigateTo(nodeId, oppMove);
    if (!autoContinue || nodeMap.get(nodeId)?.snapshot.terminal) return;
    continuing.current = true;
    const path = pathIds.map((id, i) => ({ node_id: id, opp_move: pathMoves[i] }));
    try {
      await postJSON("/continue_from_node", {
        node_id: nodeId,
        path: [...path, { node_id: nodeId, opp_move: oppMove }],
      });
      onContinued();
    } catch (e) {
      toast.error("Couldn't continue from this node", {
        description: e instanceof Error ? e.message : String(e),
      });
    } finally {
      continuing.current = false;
    }
  };

  // Fetch pokemon data once the backend is up (add to the existing useEffect block or separate)
  useEffect(() => {
    if (!everConnected) return;
    getJSON<PokemonData>("/pokemon-data")
      .then(setPokemonData)
      .catch(console.error);
  }, [everConnected]);

  // ── MCTS controls ───────────────────────────────────────────────────────────
  const start = async (myTeam: PokemonConfig[], oppTeam: PokemonConfig[]) => {
    if (starting || running) return;
    setStarting(true);
    try {
      await postJSON("/start", {
        my_team: myTeam,
        opp_team: oppTeam,
        trainer_items: trainerItems.filter(Boolean),
        terrain,
      });
      if (boxState.dirty) boxState.save(); // the party's edits are in the box, a search saves them
      setSessionActive(true);
      setTree(null);
      setPathIds([]);
      setPathMoves([]);
      setSelectedKey(null);
      setStartTime(Date.now());
      setElapsed(0);
      setView("explore");
    } catch (e) {
      console.error(e);
      const message = e instanceof Error ? e.message : String(e);
      toast.error("Could not start the search", {
        description:
          message === "Failed to fetch" ? `Can't reach ${API_URL}` : message,
      });
    } finally {
      setStarting(false);
    }
  };

  const stop = () => {
    postJSON("/stop").catch(console.error);
  };

  // Setup's Compute button: the party's worth before the selected trainer (WORTH_PLAN.md)
  const computeWorth = async (trainer: string) => {
    if (!run) return;
    try {
      const res = await postJSON<{ id: number }>("/worth", {
        my_team: myTeam,
        trainer,
        starter: run.starter.species,
        player: run.player,
      });
      worthJobRef.current = res.id;
    } catch (e) {
      toast.error("Could not compute worth", {
        description: e instanceof Error ? e.message : String(e),
      });
    }
  };

  // Setup's Best party button (docs/PARTY_PLAN.md Step 4): the box as Setup has it, unsaved edits included
  const startBestParty = async (trainer: string) => {
    if (!run || !boxState.box) return;
    try {
      const res = await postJSON<{ id: number }>("/best_party", {
        box: boxState.box,
        bag: run.bag,
        current: myTeam,
        trainer,
        starter: run.starter.species,
        player: run.player,
      });
      partyJobRef.current = res.id;
    } catch (e) {
      toast.error("Could not pick the best party", {
        description: e instanceof Error ? e.message : String(e),
      });
    }
  };

  const stopBestParty = () => {
    postJSON("/best_party/stop").catch(console.error);
  };

  const canStart = myTeam.length > 0 && oppTeam.length > 0;

  // Electron only: the WebSocket reconnects to the new backend by itself
  const restartBackend = window.desktop?.restartBackend;
  const restart = () => {
    if (!restartBackend) return;
    setRestarting(true);
    restartBackend()
      .catch((e: Error) => toast.error("Couldn't restart the backend", { description: e.message }))
      .finally(() => setRestarting(false));
  };

  // ── render ──────────────────────────────────────────────────────────────────
  // JSX looks like HTML but it's actually JavaScript.
  // className instead of class (class is a reserved word in JS).
  // onClick, onChange etc. are camelCase event handlers.
  return (
    <TooltipProvider delayDuration={300}>
      <div className="flex h-screen flex-col overflow-hidden bg-background text-foreground">
        <TopBar
          view={view}
          onView={setView}
          connected={connected && !frozen}
          frozen={frozen}
          onRestart={restartBackend && restart}
          restarting={restarting}
          compiling={compiling}
          running={running}
          starting={starting}
          sessionActive={sessionActive}
          displayIterations={displayIterations}
          actualIterations={actualIterations}
          stoppedBy={stoppedBy}
          settled={settled}
          elapsed={elapsed}
          autoContinue={autoContinue}
          onAutoContinue={(on) => {
            setAutoContinue(on);
            try {
              localStorage.setItem(AUTO_CONTINUE_KEY, on ? "1" : "0");
            } catch {
              // No storage: the switch still works until the app closes
            }
          }}
          canStart={canStart}
          onStart={() => start(myTeam, oppTeam)}
          onStop={stop}
          canContinue={!!currentNode && !currentNode.snapshot.terminal}
          battleOver={!!currentNode?.snapshot.terminal}
          onContinue={() => currentNode && setContinueNodeId(currentNode.id)}
        />

        {!everConnected ? (
          <WaitingForBackend />
        ) : (
          <main className="min-h-0 flex-1">
            {/* Always mounted — CSS hide/show preserves team state between tab switches */}
            <div
              className={
                view === "configure" ? "flex h-full flex-col" : "hidden"
              }
            >
              <ConfigureView
                pokemonData={pokemonData}
                trainerDB={trainerDB}
                myTeam={myTeam}
                setMyTeam={setMyTeam}
                oppTeam={oppTeam}
                setOppTeam={setOppTeam}
                trainerItems={trainerItems}
                setTrainerItems={setTrainerItems}
                terrain={terrain}
                setTerrain={setTerrain}
                run={run}
                onRunChange={saveRun}
                boxState={boxState}
                onSetDead={setBoxEntryDead}
                onImportSave={openSaveImport}
                evolutions={encounterDB?.evolutions}
                worthStatus={worthStatus}
                searchRunning={running}
                onComputeWorth={computeWorth}
                bestPartyStatus={bestPartyStatus}
                bestParty={bestParty}
                onBestParty={startBestParty}
                onStopBestParty={stopBestParty}
                onBestPartyClose={() => setBestParty(null)}
              />
            </div>

            {view === "tracker" && (
              <TrackerView
                run={run}
                encounterDB={encounterDB}
                itemDB={itemDB}
                pokemonData={pokemonData}
                box={boxState.box}
                lineOf={lineOf}
                error={trackerError ?? boxState.error}
                onRetry={() => {
                  if (trackerError) {
                    setTrackerError(null);
                    loadTracker();
                  }
                  if (boxState.error) boxState.retry();
                }}
                onChange={changeRun}
                onStore={storeFromTracker}
                onClearRow={clearTrackerRow}
                onNewRun={startNewRun}
              />
            )}

            {view === "explore" &&
              (!sessionActive || !tree || !currentNode ? (
                <ExploreEmpty
                  sessionActive={sessionActive}
                  onSetup={() => setView("configure")}
                />
              ) : (
                <div className="grid h-full grid-cols-[180px_minmax(0,1fr)_270px] min-[1400px]:grid-cols-[220px_minmax(0,1fr)_340px] 2xl:grid-cols-[260px_minmax(0,1fr)_400px]">
                  <PathRail
                    tree={tree}
                    pathIds={pathIds}
                    pathMoves={pathMoves}
                    nodeMap={nodeMap}
                    onJump={jumpTo}
                    onBack={goBack}
                  />
                  <div className="min-h-0 overflow-y-auto">
                    <div className="mx-auto max-w-[1080px]">
                      <BattleView
                        node={currentNode}
                        evolutions={encounterDB?.evolutions}
                        oppMove={
                          currentNode.id === pathIds[pathIds.length - 1]
                            ? pathMoves[pathMoves.length - 1]
                            : null
                        }
                      />
                      <ActionPanel
                        node={currentNode}
                        onActionClick={handleActionClick}
                        selectedKey={selectedKey}
                      />
                    </div>
                  </div>
                  <OutcomeInspector
                    action={selectedAction}
                    onSelect={pickOutcome}
                    onClose={() => setSelectedKey(null)}
                  />
                </div>
              ))}
          </main>
        )}

        {continueNodeId && (
          <ContinueModal
            nodeId={continueNodeId}
            path={pathIds.map((id, i) => ({ node_id: id, opp_move: pathMoves[i] }))}
            onClose={() => setContinueNodeId(null)}
            onStarted={onContinued}
          />
        )}
        {saveImport && pokemonData && (
          <SaveImportDialog
            plan={saveImport.plan}
            fileName={saveImport.fileName}
            pokemonData={pokemonData}
            onConfirm={() => applySaveImport(saveImport.plan)}
            onCancel={() => setSaveImport(null)}
          />
        )}
        <Toaster position="bottom-right" />
      </div>
    </TooltipProvider>
  );
}

function WaitingForBackend() {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-4">
      <div className="relative flex size-14 items-center justify-center rounded-2xl bg-card ring-1 ring-border">
        <Unplug className="size-6 text-muted-foreground" />
        <Loader2 className="absolute -right-1.5 -bottom-1.5 size-5 animate-spin text-primary" />
      </div>
      <div className="text-center">
        <p className="text-sm font-medium">Waiting for the backend…</p>
        <p className="mt-1 text-xs text-muted-foreground">
          Trying <span className="num">{API_URL}</span>. Start it with{" "}
          <code className="rounded bg-foreground/8 px-1 py-0.5">dev.bat</code>{" "}
          if it isn't running.
        </p>
      </div>
    </div>
  );
}

function ExploreEmpty({
  sessionActive,
  onSetup,
}: {
  sessionActive: boolean;
  onSetup: () => void;
}) {
  if (sessionActive) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 text-muted-foreground">
        <Loader2 className="size-6 animate-spin text-primary" />
        <p className="text-sm">Building the search tree…</p>
      </div>
    );
  }
  return (
    <div className="flex h-full items-center justify-center p-8">
      <div className="w-full max-w-md rounded-2xl border bg-card p-8 text-center shadow-2xl shadow-black/30">
        <div className="mx-auto flex size-12 items-center justify-center rounded-xl bg-primary/12 ring-1 ring-primary/30">
          <Search className="size-5 text-primary" />
        </div>
        <h2 className="mt-4 text-base font-semibold">No search yet</h2>
        <p className="mt-1.5 text-sm text-muted-foreground">
          Pick your team and a trainer in Setup, then start the search. Results
          show up here while it runs.
        </p>
        <div className="mt-6 flex justify-center gap-2">
          <Button onClick={onSetup}>
            <Settings2 /> Go to Setup
          </Button>
        </div>
      </div>
    </div>
  );
}
