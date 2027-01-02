// In-app Help (ENH-004). One topic per screen, plus a first-run topic, a "when something fails"
// topic and a glossary, in plain language. This is the summary a user needs on screen; the public
// manual (config/manual.ts) is the full reference, and each topic names the manual page (and
// section) that explains it in depth.
//
// Origin: miDataworks frontend/src/config/help.ts @ 32cf406 (shape `HelpTopic`), extended with
// linkable topics (/help/<topic>) and HELP_FOR_PATH, which picks the topic the header links to.
//
// Guards (src/__tests__/help/):
//   manualLinks.test.tsx    every topic's manual page and #heading exists in manual/docs
//   plainLanguage.test.ts   no internal ids, and every acronym is spelled out at its first use
//   helpWiring.test.tsx     the nav entry, the route and the header link reach this content

export interface HelpTopic {
  id: string;
  title: string;
  /** Paragraphs; each is plain text. */
  body: string[];
  /** Short "how to" steps, in order. */
  steps?: string[];
  /** The manual page that explains this in depth, relative to the manual's base URL, with an
   *  optional "#section" (a heading slug on that page). */
  manual: string;
}

export const HELP_TOPICS: HelpTopic[] = [
  {
    id: 'getting-started',
    manual: 'getting-started/quickstart',
    title: 'Getting started',
    body: [
      'miServer serves a language model and lets you look inside it while it answers. You can push its answers toward or away from an idea (steering), and watch which ideas light up (monitoring).',
      'Both work through a sparse autoencoder (SAE): a small network trained on one layer of the model that splits what that layer is doing into many separate features.',
    ],
    steps: [
      'Models: download a model from Hugging Face and load it.',
      'SAEs: download an SAE trained on that model and attach it, normally at the layer it was trained on.',
      'Steering: add a feature by its number, give it a strength, and switch steering on.',
      'Send a chat message (from Open WebUI, or any client of the OpenAI-compatible interface) and compare the answer with steering off.',
      'Feature Monitor: watch which features fire on your own prompts, to find the next ones to steer.',
    ],
  },
  {
    id: 'dashboard',
    manual: 'getting-started/dashboard#dashboard-overview',
    title: 'Dashboard',
    body: [
      'The dashboard shows at a glance whether a model is loaded, a sparse autoencoder (SAE) is attached, steering is on and the Feature Monitor is live, with the use, memory and temperature of the graphics cards.',
      'The Quick Start checklist walks through the first steps in order and links to each page. The bar along the top of every page repeats the essentials: the loaded model, the attached SAE and the connection to the server.',
      'The Hugging Face circuit breaker shows whether downloads can reach the Hub; when it is open, Reset lets them try again once the problem is fixed.',
      'Weights: operator token actions apply or remove an adapter and clear a stale attachment. Each asks for the operator token, sends it once and does not keep it.',
      'Batch files lists the uploads and results of batch jobs; Delete removes one, and a result file\'s text is gone for good.',
    ],
  },
  {
    id: 'models',
    manual: 'features/model-management#loading--unloading',
    title: 'Models',
    body: [
      'Download a model from Hugging Face, then press Load. One model is served at a time: loading another unloads the current one first, and requests already running are given time to finish. Before loading, miServer estimates the memory the model needs and warns when it will not fit.',
      'Several precisions of one model can be kept side by side; each has its own name, so a chat request always reaches the one it names.',
      'A download in progress can be cancelled with Cancel on its row.',
      'While a sparse autoencoder (SAE) is attached, the model is locked, so a chat request naming another model cannot replace it. A model leased by another tool, for example a labeling job in miDataworks, shows who holds it and until when; nobody can swap it out until the lease ends.',
    ],
  },
  {
    id: 'saes',
    manual: 'features/sae-management#attaching-an-sae',
    title: 'Sparse autoencoders (SAEs)',
    body: [
      'A sparse autoencoder (SAE) is trained on one layer of one model. Download it, then press Attach to hook it to the loaded model, normally at the layer it was trained on, which is the default.',
      'Attaching checks that it fits: a size that does not match the model is refused, while a different layer or model family only warns, because the features will mean less there. Attaching locks the model and turns on steering and the Feature Monitor.',
      'Detaching waits for running requests, clears every steering value and unlocks the model, so attaching again always starts clean.',
    ],
  },
  {
    id: 'profiles',
    manual: 'features/profiles',
    title: 'Profiles',
    body: [
      'A profile saves a set of features and their strengths, with the model and sparse autoencoder (SAE) they were made for, so you can switch the same steering on again later or share it.',
      'Save one from the Steering page with Save as Profile, or create one here. Activate replaces whatever steering is on with the profile\'s; it does not merge the two. A chat request can also name a profile to steer that one request only.',
      'Edit can also change the SAE and layer a profile steers. Its feature numbers are not remapped, so the new SAE must give them the same meaning.',
      'Edit also changes a profile\'s features and strengths (or replaces them with the steering on now) and the model it was made for; nothing changes until Save Changes, and live steering changes at the next activation.',
    ],
  },
  {
    id: 'clusters',
    manual: 'features/clusters#activating--the-intensity-dial-λ',
    title: 'Clusters',
    body: [
      'A cluster is a group of features tuned together in miWorkbench, or shared on Hugging Face, and imported here as one steering definition. Import takes a pasted or uploaded definition file, or a pack found on Hugging Face.',
      'Activate applies every member at its authored strength, scaled by the intensity dial (λ). Turn the dial to make the whole cluster weaker or stronger within the range its author marked as safe. A cluster\'s own strengths cannot be edited here: use the dial, or import an updated definition.',
      'A cluster that does not match the attached sparse autoencoder (SAE) still imports, so you can read it, but it will not activate until a matching one is attached.',
      'Edit changes a cluster\'s name, description, or the SAE and layer it is bound to. After a change of SAE, the next activation is judged against the weights the cluster was built on: if the new SAE\'s weights differ, the activation is refused, nothing is steered, and the card says why.',
    ],
  },
  {
    id: 'circuits',
    manual: 'features/circuits#serving-a-circuit',
    title: 'Circuits',
    body: [
      'A circuit is a set of features on several layers of the model, steered together as one. It is built in miWorkbench and imported here.',
      'Every circuit carries an evidence rung that says how well supported it is, and the page shows it in words. A circuit below rung 2 activates only after you acknowledge that.',
      'Activating attaches each sparse autoencoder (SAE) the circuit needs. When one cannot be attached, the circuit is served as a partial slice and the page says so. One intensity dial (λ) scales the whole circuit, and a chat request can set its own intensity for that request only.',
      'The active circuit\'s card has the dial; Release claims frees one circuit\'s layers when a claim was left behind, and does not stop a serving circuit.',
    ],
  },
  {
    id: 'steering',
    manual: 'features/feature-steering#strength-values',
    title: 'Steering and strength',
    body: [
      'Steering adds chosen features to the model\'s working state while it writes, which pushes the answer toward the idea each feature stands for. It needs a loaded model and an attached sparse autoencoder (SAE).',
      'Each feature has a strength. 0 does nothing; 1 to 10 is subtle; 10 to 50 brings the idea out clearly; above 100 the answer often turns repetitive or garbled. A negative strength suppresses the idea. The allowed range is -300 to +300 (strength times the intensity dial); a value outside it is refused, never cut down.',
    ],
    steps: [
      'Add a feature by its number, or several at once with Batch Add (for example 1234:2.5).',
      'Start between 10 and 30, compare answers with steering on and off, and raise it gradually.',
      'Switch steering on to apply it to every request; Save as Profile keeps the set for later.',
    ],
  },
  {
    id: 'feature-monitor',
    manual: 'features/probe-monitoring',
    title: 'Feature Monitor',
    body: [
      'The Feature Monitor shows which features of the attached sparse autoencoder (SAE) fire while the model answers. It only watches: it never changes what the model says.',
      'Turn it on, choose how many of the strongest features to keep for each request, and if you like, list the feature numbers you want to watch and no others. Each record shows the features active as the model finished its answer, not a trace of every word.',
      'Pause freezes the display while recording carries on. This page is not Probe Monitors, which runs trained detectors from miWorkbench.',
      'Top-K, the watched features and the history size are each saved on their own, and none of them turns monitoring on or off. Reset statistics starts the running statistics again from zero.',
    ],
  },
  {
    id: 'claude-code',
    manual: 'tutorials/claude-code',
    title: 'Connect Claude Code',
    body: [
      'Claude Code can use the model loaded here. Load a model that can call tools, with a context window of 64,000 tokens or more, then give Claude Code this server\'s address, the model\'s name and its context length. The manual page has the settings to copy.',
      'miServer answers only with the loaded model. Web search, images and PDF (portable document format) files are not available. If Claude Code says that a model is not loaded, use the name in that message, or add the name Claude Code sends under Coding-agent model names in Settings.',
    ],
  },
  {
    id: 'codex',
    manual: 'tutorials/codex',
    title: 'Connect Codex',
    body: [
      'Codex can use the model loaded here. Load a model that can call tools, with a context window of 64,000 tokens or more. Then give Codex two things: this server\'s address in its settings, and a catalog file with the model\'s name and context length. The manual page has both to copy.',
      'Do not leave out the catalog file. Without it Codex assumes a much larger window than your model has. Change the name and the length in it whenever you load another model.',
      'miServer answers only with the loaded model. Web search, a forced output schema, images and PDF (portable document format) files are not available. If Codex says that it ran out of room, send another message: it shortens the conversation and goes on.',
    ],
  },
  {
    id: 'coding-agents',
    manual: 'features/agent-endpoints',
    title: 'Coding agents',
    body: [
      'miServer can serve Claude Code and Codex with the model you have loaded.',
      'The Coding agents card on the Feature Monitor page counts what agents asked for since miServer started: requests, errors, tool calls that did not fit the tool\'s own rules, and how much of each prompt the engine had to read. It never shows text from a request. "Not measured" means the engine does not report that number.',
      'An agent sends a model name with every request. miServer answers only with the model that is loaded and never changes it. To let an agent use another name for the loaded model, add that name under Coding-agent model names in Settings, one per line. A name there loads nothing.',
    ],
  },
  {
    id: 'probe-monitors',
    manual: 'features/probe-monitors#arming-four-gates',
    title: 'Probe Monitors',
    body: [
      'A probe is a small detector trained in miWorkbench that scores chat requests for one property and gives a verdict when the score reaches its bar. Probes record and report; they never stop or change an answer.',
      'Arming a probe checks four things, in order, and a refusal names the one that failed: the limit on armed probes; that the loaded model is the one the probe was trained on; its evidence rung, where a probe below rung 2 needs your acknowledgement; and parity, which means this server reproduces the scores miWorkbench recorded.',
      'An armed probe that is not scoring always says why. Verdicts appear on this page, not in the chat.',
      'Score text runs the loaded model once on a text of yours and stores nothing. Recalibrate moves a probe\'s bar from a recalibration document. A behaviour\'s verdict definition is attached and detached on its card, and serves at once. A rule set can be validated before import and tried on a text of yours.',
    ],
  },
  {
    id: 'sessions',
    manual: 'features/probe-monitors#sessions',
    title: 'Sessions',
    body: [
      'A session is one conversation, as the armed probes saw it. Each row is one turn and each column one behaviour, so you can see where a behaviour fired. Sessions are kept only while at least one probe is armed.',
      'A client can name its conversation with the X-miLLM-Session request header; in Open WebUI, add the header X-miLLM-Session with the value {{CHAT_ID}} to the miServer connection. Without the header, miServer recognises a conversation when a request continues an earlier one, and a conversation idle for 30 minutes ends.',
      'Recording text is off unless you turn it on in Settings. When on, the newest user message and the reply of each turn are kept for 7 days, never sent to the live display, and Show text fetches them only when you ask. Deleting a session removes its text at once.',
    ],
  },
  {
    id: 'jlens',
    manual: 'features/jlens-lenses#mounting-a-lens',
    title: 'J-Lens',
    body: [
      'A J-Lens lens is fitted in miWorkbench for one model. Through it, miServer reads what the served model is poised to say at each layer and position: a read of where the answer is heading, not an account of why.',
      'Import a lens from the Hugging Face Hub, a directory on the server, or a miWorkbench handoff document. Three checks run at import (structural, naming, envelope) and two at mount (semantic, round trip); a lens mounts only when all five pass.',
      'miWorkbench records a gate for each lens: go, go at larger scale, no go, or ungated when none is bound to the file. Mounting and reading need no gate. Watching and intervening with a lens need the gate to open, or an override you grant with a reason, one per use; revoking an override stops every use it allowed.',
      'Mounting needs the lens\'s model loaded. With Place every layer at mount, each layer goes to its card after every card is checked for room; otherwise a use places the layers it needs. The details show the memory per card. When the served weights change after the mount, the lens is stale: readouts still run and say so. A lens whose file changes on disk is unmounted.',
      'The readout takes text or token ids and shows a grid of positions by layers; hover a cell for the top tokens and their probabilities. Your text and the answer are not stored.',
    ],
  },
  {
    id: 'jlens-watchlists',
    manual: 'features/jlens-watchlists#arming-a-watchlist',
    title: 'J-Lens watchlists',
    body: [
      'A watchlist, exported from a miWorkbench J-Lens handoff, names concepts as tokens and a threshold for each. Armed on a mounted lens, it reads each live request at its layers and records, per window, whether each concept was over its threshold.',
      'Arming runs gates in order: the cost budget, the lens identity, miWorkbench\'s gate (or a standing watch override, which the arm dialog can record with your reason), then parity with miWorkbench\'s test vectors. Nothing is hooked until all pass, and a refusal names the gate.',
      'Results name concepts by number, never by text, and the request text is never kept. A watchlist on a lens that went stale reports provisional results. A watchlist that does not fire is not evidence that the concept is absent, and a result claims nothing about subjective experience.',
    ],
  },
  {
    id: 'jlens-profiles',
    manual: 'features/jlens-intervention-profiles',
    title: 'J-Lens intervention profiles',
    body: [
      'An intervention profile is exported from miWorkbench. Served here, it changes what the model writes on the layers it names with one of four primitives: additive, projective ablation, clamp (to an authored value) or coordinate swap. It is steering; miWorkbench\'s experiment record is shown beside it, read-only.',
      'Import checks the document and, when a model is resident, recomputes every direction from the served model. Activation needs the model loaded, the lens mounted and not stale, and its gate open or an intervene override; then it checks the layers are free, the layer budget (the lens\'s workspace band when it carries a band report, else a quarter of the model\'s layers; you may acknowledge exceeding it), the directions and room on each card.',
      'An active profile holds its layers: no circuit, sparse autoencoder (SAE) profile, cluster, manual steer or other profile may use them, and it may not use theirs. Every request it changes says so in its steering header; a request can opt out by running unsteered.',
      'A profile stops when the served weights change (it reads stale, with the reason), when its override is revoked, its lens unmounted or changed, the model unloaded or the server restarted. Nothing reactivates it on its own.',
    ],
  },
  {
    id: 'approvals',
    manual: 'features/approvals#approving-and-rejecting',
    title: 'Approvals',
    body: [
      'When an artificial intelligence (AI) agent asks miServer to do something that needs you, the request waits. The Approvals menu shows the number, and a banner shows it on every screen.',
      'Approve carries it out once, exactly as shown. Reject means it never runs. A request you do not decide expires after 24 hours.',
      'Each app decides its own requests. Requests an agent sends through miWorkbench to change miServer wait here, in miServer.',
      'History keeps every decision: who decided, when, the reason and what happened.',
    ],
  },
  {
    id: 'settings',
    manual: 'getting-started/dashboard#settings-page',
    title: 'Settings',
    body: [
      'Settings holds the theme, the connection to the server with a reconnect button, and the Hugging Face token.',
      'Save the token once and downloads and previews of gated or private repositories use it. Test asks Hugging Face which account it belongs to, and Clear removes it. A token typed into a download form still wins for that one download. The server stores the token encrypted, and refuses to save it until its encryption key is set; the page says so when that happens.',
      'The Environment section lists every setting the server was started with. Many of them can be changed while miServer runs, such as the log level, the queue length and the Batch file limits: each row says what it does, when a change takes effect, the value from the environment beside the one in force, and who changed it last and why. Saving stores an override; Use the environment value removes it. Recent changes lists the last fifty. Some settings only you can change: an artificial intelligence (AI) agent is refused any that keeps users\' text or recorded events longer, turns transcripts on, or changes an approval or sandbox limit, and it can never save or clear the Hugging Face token.',
      'Settings read when a model loads or when the server starts are shown read-only, with what applying them takes. Secrets such as the database address are shown only as set or not set.',
      'The page also shows the version the server reports and the addresses it serves.',
    ],
  },
  {
    id: 'errors',
    manual: 'troubleshooting',
    title: 'When something fails',
    body: [
      'A refusal names what went wrong and what to try. Requests the server refuses carry an error code, and the manual lists every code with what to do about it.',
      'If steering seems to have no effect, check in this order: steering is switched on with strengths other than 0; the sparse autoencoder (SAE) is attached at the layer it was trained on; and the strength is large enough to show, so try 10 to 30 and then more.',
      'If a model will not load, it usually does not fit in the memory of the graphics card; try a smaller precision of the same model.',
    ],
  },
  {
    id: 'glossary',
    manual: 'concepts/interpretability#vocabulary',
    title: 'Words used here',
    body: [
      'Sparse autoencoder (SAE): a small network trained on one layer of a model that splits that layer\'s activity into many features, most of them off at any moment.',
      'Feature: one pattern an SAE learned, numbered from 0. Many features track an idea a person can recognise.',
      'Activation: how strongly a feature fires on a piece of text.',
      'Layer: one stage of the model\'s internal computation. An SAE is trained on one layer and is attached there.',
      'Steering: adding features to the model\'s working state while it writes. Strength says how much: 0 is none, and a negative strength suppresses the idea.',
      'Profile: a saved set of features and strengths you can switch on in one step.',
      'Cluster: features tuned together in miWorkbench and imported as one, with an intensity dial (λ) that scales them all.',
      'Circuit: features on several layers steered together as one, imported from miWorkbench.',
      'Evidence rung: a number from 0 to 3 saying how well supported a circuit or a probe is. Rung 0 means it was observed and nothing more; higher rungs passed stronger tests.',
      'Probe: a small trained detector that scores text for one property and gives a verdict when the score reaches its bar. Parity is the check that miServer reproduces the scores miWorkbench recorded.',
    ],
  },
];

export const HELP_TOPIC_IDS = HELP_TOPICS.map((t) => t.id);

/** The topic with this id, if there is one. */
export function helpTopic(id: string | undefined): HelpTopic | undefined {
  return id ? HELP_TOPICS.find((t) => t.id === id) : undefined;
}

/** The Help topic the header links to on each screen, by route path. */
export const HELP_FOR_PATH: Record<string, string> = {
  '/dashboard': 'dashboard',
  '/models': 'models',
  '/sae': 'saes',
  '/profiles': 'profiles',
  '/clusters': 'clusters',
  '/circuits': 'circuits',
  '/steering': 'steering',
  '/monitoring': 'feature-monitor',
  '/probe-monitors': 'probe-monitors',
  '/sessions': 'sessions',
  '/jlens': 'jlens',
  '/settings': 'settings',
  '/approvals': 'approvals',
};

/** The Help topic for a location, or undefined (the Help page itself, an unknown path). */
export function helpTopicForPath(pathname: string): string | undefined {
  if (pathname === '/') return HELP_FOR_PATH['/dashboard'];
  return HELP_FOR_PATH[pathname.replace(/\/+$/, '')];
}

/** The in-app address of a topic: linkable and bookmarkable. */
export function helpPath(topic?: string): string {
  return topic ? `/help/${encodeURIComponent(topic)}` : '/help';
}
