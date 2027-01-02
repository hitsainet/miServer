// The admin UI call index (ENH-014 PW0, miServer's share: FR-6, FR-7, FR-20; decisions Q-A1 (a), Q-A2 (a), Q-A3 (a);
// train PW1-S-b, 2026-11-30). Adapted from miWorkbench's `frontend/scripts/parity/ui-call-index.mjs` (train PW3c), one
// copy per frontend (PW0 OQ-5: copies, each with its own fixtures; the shape of the output is the same in each app).
//
// Lists every HTTP call the MOUNTED admin UI can make: the method, the server path normalised to `{}` parameters, the
// body keys when they can be read, the call site and the chain of references from the entry module to it. Built from
// all source with the TypeScript checker, never from what tests exercise. The backend guard
// (the backend's `test_ui_mcp_parity*` files) reads the
// committed file; the frontend test `src/test/uiCallIndex.test.ts` regenerates it and requires the committed bytes
// (FR-7).
//
//   node scripts/parity/ui-call-index.mjs           write parity/ui-call-index.json
//   node scripts/parity/ui-call-index.mjs --check   exit 1 when the committed file differs
//
// What counts as mounted (Q-A1 (a)): a call site counts only when its container is reachable from `src/main.tsx`
// through references the code makes: an identifier, a JSX tag, a property access, a destructured store member, a
// dynamic `import()`. The containers are module-level declarations, the members of a module-level object (an api
// table such as `probesApi`, or a store's action object), class members, and the module's own top-level statements. A
// store or api member is reached only when something names it, so a client function nothing calls is NOT mounted.
// miServer's copy goes one level finer than miWorkbench's (train PW1-S-b, control G1): the `const`s declared in a
// module-level function's body (a hook's `useMutation`, a component's handler) and the members of the object such a
// function returns directly are containers too, so a hook action is mounted only when a page names it.
//
// Every network primitive is accounted for: `fetch`, `axios`, `XMLHttpRequest`, `EventSource`, `WebSocket`,
// `navigator.sendBeacon`, and socket.io (`io()` and a socket's `emit`). An HTTP use is a resolved call, the body of a
// declared wrapper (WRAPPERS: `request`, `requestJson`, `requestPage` in `src/services/api.ts`), an external call (an
// absolute `http(s)://` URL), or UNRESOLVED. A socket.io `emit` with a literal event name is listed under `sockets`
// (the guard pins the set: no miServer socket event writes, PW0 OQ-8); one with a computed name inside a declared
// socket wrapper (`SocketClient.emit`) resolves at each of its calls. The guard requires the unresolved list to be
// empty (fail closed: memory source-scrape-guards-fail-open).
//
// Paths (Q-A3 (a)): literals, template literals, `+`, conditionals and `const` bindings are evaluated; a part whose
// type is a finite union of string literals expands to each member; any other dynamic part must be a WHOLE path
// segment (it becomes `{}`) or sit after a literal `?` (the query, dropped). Anything else is unresolved.
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);

export const INDEX_KIND = 'miserver.ui-call-index/v1';
const HERE = path.dirname(fileURLToPath(import.meta.url));
export const FRONTEND_ROOT = path.resolve(HERE, '..', '..');
export const INDEX_PATH = path.join(FRONTEND_ROOT, 'parity', 'ui-call-index.json');

/** Functions whose own body holds a network primitive and whose CALLS are resolved instead. */
export const DEFAULT_WRAPPERS = {
  // `${API_BASE}${endpoint}` with `API_BASE = '/api'` (the management envelope).
  'src/services/api.ts#request': { prefix: '/api', pathArg: 0, optionsArg: 1, kind: 'fetch' },
  // ENH-014 PW1: a full server-relative path (health routes, the `/v1` plane).
  'src/services/api.ts#requestJson': { prefix: '', pathArg: 0, optionsArg: 1, kind: 'fetch' },
  // A paginated read: `${API_BASE}${endpoint}`, always GET.
  'src/services/api.ts#requestPage': { prefix: '/api', pathArg: 0, optionsArg: 1, kind: 'fetch' },
  // 055 debt (2026-12-28): `${API_BASE}${endpoint}` with a file body, sent through XMLHttpRequest for its upload
  // progress (the weights upload); the options carry `method` and `body` as `request`'s do.
  'src/services/api.ts#requestUpload': { prefix: '/api', pathArg: 0, optionsArg: 1, kind: 'fetch' },
};
/** Functions that emit a socket.io event named by an argument; each CALL is resolved instead (event argument). */
export const DEFAULT_SOCKET_WRAPPERS = { 'src/services/socket.ts#SocketClient.emit': { eventArg: 0 } };
/** The tsconfig whose files are the app (`tsconfig.json` is a solution file with references only). */
export const DEFAULT_TSCONFIG = 'tsconfig.app.json';
/** Module constants whose runtime value is an environment override with a same-origin default. */
export const DEFAULT_CONSTANTS = {};

const UNKNOWN = '\u0000';
const MAX_PATTERNS = 64;
const AXIOS_METHODS = new Set(['get', 'post', 'put', 'patch', 'delete', 'head', 'options', 'request']);
const AXIOS_DATA = new Set(['post', 'put', 'patch']);
const OTHER_PRIMITIVES = new Set(['XMLHttpRequest', 'EventSource', 'WebSocket']);

function isTestFile(rel) {
  return /\.test\.tsx?$/.test(rel) || /(^|\/)__tests__\//.test(rel) || rel.startsWith('src/test/')
    || /\.stories\.tsx?$/.test(rel);
}

export function buildIndex(options = {}) {
  const ts = options.ts ?? require('typescript');
  const root = options.root ?? FRONTEND_ROOT;
  const entry = options.entry ?? 'src/main.tsx';
  const wrappers = options.wrappers ?? DEFAULT_WRAPPERS;
  const socketWrappers = options.socketWrappers ?? DEFAULT_SOCKET_WRAPPERS;
  const constants = options.constants ?? DEFAULT_CONSTANTS;

  let fileNames;
  let compilerOptions;
  if (options.files) {
    fileNames = options.files.map((f) => path.join(root, f));
    compilerOptions = { jsx: ts.JsxEmit.ReactJSX, strict: true, target: ts.ScriptTarget.ES2020,
      module: ts.ModuleKind.ESNext, moduleResolution: ts.ModuleResolutionKind.Bundler, noEmit: true,
      allowImportingTsExtensions: true, skipLibCheck: true, lib: ['lib.es2020.d.ts', 'lib.dom.d.ts'] };
  } else {
    const cfgPath = path.join(root, options.tsconfig ?? DEFAULT_TSCONFIG);
    const parsed = ts.getParsedCommandLineOfConfigFile(cfgPath, {}, {
      ...ts.sys, onUnRecoverableConfigFileDiagnostic: (d) => { throw new Error(String(d.messageText)); },
    });
    fileNames = parsed.fileNames;
    compilerOptions = parsed.options;
  }
  const program = ts.createProgram(fileNames, compilerOptions);
  const checker = program.getTypeChecker();
  const rel = (sf) => path.relative(root, sf.fileName).split(path.sep).join('/');
  const sources = program.getSourceFiles().filter((sf) => {
    const r = rel(sf);
    return r.startsWith('src/') && !sf.isDeclarationFile && !isTestFile(r);
  });
  const sourceSet = new Set(sources);

  // ── containers ────────────────────────────────────────────────────────────────────────────────────────────────
  const unwrap = (n) => {
    while (n && (ts.isParenthesizedExpression(n) || ts.isAsExpression(n) || ts.isSatisfiesExpression?.(n)
      || ts.isTypeAssertionExpression(n) || ts.isNonNullExpression(n))) n = n.expression;
    return n;
  };
  /** A function declared at module level (`function useX() {}`, `const useX = () => {}`): a hook or a component. */
  const isModuleFunction = (fn) => {
    if (!fn) return false;
    if (ts.isFunctionDeclaration(fn)) return ts.isSourceFile(fn.parent);
    if (!(ts.isArrowFunction(fn) || ts.isFunctionExpression(fn))) return false;
    let n = fn;
    while (n.parent && (ts.isParenthesizedExpression(n.parent) || ts.isAsExpression(n.parent))) n = n.parent;
    const d = n.parent;
    return !!d && ts.isVariableDeclaration(d) && d.initializer === n && ts.isVariableDeclarationList(d.parent)
      && ts.isVariableStatement(d.parent.parent) && ts.isSourceFile(d.parent.parent.parent);
  };
  /** A `const` declared directly in a module-level function's body (a hook's `useMutation`, a component's handler).
   *  miServer train PW1-S-b, control G1: without this, every call a hook DEFINES counted as mounted once anything
   *  called the hook, so an action no page used (a removed button) still read as a UI side. */
  const isFunctionLocal = (decl) => {
    const list = decl.parent;
    if (!list || !ts.isVariableDeclarationList(list) || !(list.flags & ts.NodeFlags.Const)) return false;
    const stmt = list.parent;
    const block = stmt && ts.isVariableStatement(stmt) ? stmt.parent : null;
    return !!block && ts.isBlock(block) && isModuleFunction(block.parent);
  };
  /** A module-level object literal whose members are addressable by name: an api table or a store's actions, and
   *  (miServer) the object a module-level hook returns, so each returned action is reached only when named. */
  const isMemberTable = (obj) => {
    // The object literal a module-level function returns DIRECTLY (`return { … }`), never one passed to a call there
    // (`return useMutation({ mutationFn })`: its options are not addressable members).
    let up = obj.parent;
    while (up && (ts.isParenthesizedExpression(up) || ts.isAsExpression(up) || ts.isSatisfiesExpression?.(up))) up = up.parent;
    if (up && ts.isReturnStatement(up) && up.parent && ts.isBlock(up.parent) && isModuleFunction(up.parent.parent)) return true;
    let n = obj;
    for (;;) {
      const p = n.parent;
      if (!p) return false;
      if (ts.isParenthesizedExpression(p) || ts.isAsExpression(p) || ts.isSatisfiesExpression?.(p)
        || ts.isTypeAssertionExpression(p)) { n = p; continue; }
      if (ts.isArrowFunction(p) && p.body === n) { n = p; continue; }
      if (ts.isReturnStatement(p)) {
        // Only the body block's own return of a function passed to a call (a store creator); never a helper's.
        const block = p.parent;
        const fn = block && ts.isBlock(block) ? block.parent : null;
        if (!fn || !(ts.isArrowFunction(fn) || ts.isFunctionExpression(fn)) || !ts.isCallExpression(fn.parent)) return false;
        n = fn;
        continue;
      }
      if ((ts.isArrowFunction(n) || ts.isFunctionExpression(n)) && ts.isCallExpression(p)) { n = p; continue; }
      if (ts.isCallExpression(p) && p.arguments.includes(n)) { n = p; continue; }
      if (ts.isCallExpression(n) && ts.isCallExpression(p) && p.expression === n) { n = p; continue; }
      if (ts.isVariableDeclaration(p) && p.initializer === n) {
        return ts.isVariableDeclarationList(p.parent) && ts.isVariableStatement(p.parent.parent)
          && ts.isSourceFile(p.parent.parent.parent);
      }
      return false;
    }
  };
  const containerOf = (node) => {
    for (let n = node; n; n = n.parent) {
      if (ts.isSourceFile(n)) return n;
      const p = n.parent;
      if ((ts.isPropertyAssignment(n) || ts.isShorthandPropertyAssignment(n) || ts.isMethodDeclaration(n)
        || ts.isGetAccessorDeclaration(n)) && p && ts.isObjectLiteralExpression(p) && isMemberTable(p)) return n;
      if (ts.isClassElement(n) && p && ts.isClassLike(p) && n.name) return n;
      if (p && ts.isSourceFile(p) && (ts.isFunctionDeclaration(n) || ts.isClassDeclaration(n))) return n;
      if (ts.isVariableDeclaration(n) && p && ts.isVariableDeclarationList(p) && ts.isVariableStatement(p.parent)
        && ts.isSourceFile(p.parent.parent)) return n;
      if (ts.isVariableDeclaration(n) && isFunctionLocal(n)) return n;
    }
    return node.getSourceFile();
  };
  const label = (c) => {
    const sf = c.getSourceFile();
    if (ts.isSourceFile(c)) return rel(sf);
    const names = [];
    for (let n = c; n && !ts.isSourceFile(n); n = n.parent) {
      if ((ts.isVariableDeclaration(n) || ts.isFunctionDeclaration(n) || ts.isClassDeclaration(n)
        || ts.isPropertyAssignment(n) || ts.isShorthandPropertyAssignment(n) || ts.isMethodDeclaration(n)
        || ts.isClassElement(n) || ts.isGetAccessorDeclaration(n)) && n.name) {
        names.unshift(ts.isIdentifier(n.name) || ts.isStringLiteral(n.name) ? n.name.text : n.name.getText(sf));
      } else if (ts.isExportAssignment(n)) names.unshift('default');
    }
    return `${rel(sf)}#${names.join('.') || 'default'}`;
  };

  // Interface/type members → the object-literal members that implement them (a store's actions behind its State).
  const implementations = new Map();
  const addImpl = (decl, impl) => {
    if (!implementations.has(decl)) implementations.set(decl, new Set());
    implementations.get(decl).add(impl);
  };
  // A store is `create<State>()(…(set, get) => ({…}))`: a middleware generic in between often makes the object's
  // contextual type its own inferred type, so the State type ARGUMENT's members are mapped by name to the member
  // tables inside that call (and only there).
  for (const sf of sources) {
    const visit = (n) => {
      if (ts.isCallExpression(n)) {
        const typed = n.typeArguments?.length ? n
          : (ts.isCallExpression(n.expression) && n.expression.typeArguments?.length ? n.expression : null);
        if (typed) {
          const members = new Map();
          for (const ta of typed.typeArguments) {
            for (const prop of checker.getPropertiesOfType(checker.getTypeFromTypeNode(ta))) {
              members.set(prop.name, prop.declarations ?? []);
            }
          }
          const tables = (m) => {
            if (ts.isObjectLiteralExpression(m) && isMemberTable(m)) {
              for (const prop of m.properties) {
                const name = prop.name && (ts.isIdentifier(prop.name) || ts.isStringLiteral(prop.name)) ? prop.name.text : null;
                for (const d of (name && members.get(name)) || []) if (d !== prop) addImpl(d, prop);
              }
            }
            ts.forEachChild(m, tables);
          };
          if (members.size) ts.forEachChild(n, tables);
        }
      }
      ts.forEachChild(n, visit);
    };
    visit(sf);
  }
  for (const sf of sources) {
    const visit = (n) => {
      if (ts.isObjectLiteralExpression(n) && isMemberTable(n)) {
        const ctype = checker.getContextualType(n);
        for (const prop of n.properties) {
          if (!prop.name) continue;
          const name = ts.isIdentifier(prop.name) || ts.isStringLiteral(prop.name) ? prop.name.text : null;
          if (!name || !ctype) continue;
          const sym = ctype.getProperty(name) ?? checker.getApparentType(ctype).getProperty?.(name);
          for (const d of sym?.declarations ?? []) if (d !== prop) addImpl(d, prop);
        }
      }
      ts.forEachChild(n, visit);
    };
    visit(sf);
  }

  const resolveSymbol = (sym) => {
    if (sym && sym.flags & ts.SymbolFlags.Alias) {
      try { return checker.getAliasedSymbol(sym); } catch { return sym; }
    }
    return sym;
  };
  const targetsOfDecl = (decl, out) => {
    const sf = decl.getSourceFile();
    if (sourceSet.has(sf)) {
      if (ts.isSourceFile(decl)) { out.add(sf); return; }
      out.add(containerOf(decl));
    }
    for (const impl of implementations.get(decl) ?? []) out.add(containerOf(impl));
  };

  /** `x.isPending`, `x.error`, … where `x` is a mutation result (its type has `mutate` and `mutateAsync`, TanStack
   *  Query's `UseMutationResult`): a read of the mutation's state, which sends nothing, so it is no reference to the
   *  call. Only `x.mutate`, `x.mutateAsync` or `x` itself (passed on whole) reach it. ENH-016 046 P8 debt 1: a page
   *  showing a spinner from `readoutMutation.isPending` counted as the readout's caller. */
  const MUTATION_TRIGGERS = new Set(['mutate', 'mutateAsync']);
  const readsMutationState = (id) => {
    const access = id.parent;
    if (!access || !ts.isPropertyAccessExpression(access) || access.expression !== id) return false;
    if (MUTATION_TRIGGERS.has(access.name.text)) return false;
    const type = checker.getTypeAtLocation(id);
    return [...MUTATION_TRIGGERS].every((m) => checker.getPropertyOfType(type, m) !== undefined);
  };

  // ── edges ─────────────────────────────────────────────────────────────────────────────────────────────────────
  const edges = new Map();
  const containersOfFile = new Map();
  const addEdge = (from, to) => {
    if (from === to) return;
    if (!edges.has(from)) edges.set(from, new Set());
    edges.get(from).add(to);
  };
  const calls = [];
  const primitiveUses = [];
  const socketCalls = [];

  for (const sf of sources) {
    containersOfFile.set(sf, new Set([sf]));
    const visit = (n) => {
      const here = containerOf(n);
      containersOfFile.get(sf).add(here);
      if (ts.isImportDeclaration(n) && !n.importClause) {
        const target = ts.resolveModuleName(n.moduleSpecifier.text, sf.fileName, compilerOptions, ts.sys).resolvedModule;
        const tsf = target ? program.getSourceFile(target.resolvedFileName) : undefined;
        if (tsf && sourceSet.has(tsf)) addEdge(sf, tsf);
      }
      if (ts.isIdentifier(n) || ts.isPrivateIdentifier?.(n)) {
        const parent = n.parent;
        const isDeclName = parent && 'name' in parent && parent.name === n && !ts.isPropertyAccessExpression(parent)
          && !ts.isShorthandPropertyAssignment(parent) && !ts.isBindingElement(parent);
        if (!isDeclName && !readsMutationState(n)) {
          const out = new Set();
          let sym = checker.getSymbolAtLocation(n);
          if (ts.isShorthandPropertyAssignment(parent)) sym = checker.getShorthandAssignmentValueSymbol(parent);
          sym = resolveSymbol(sym);
          for (const d of sym?.declarations ?? []) targetsOfDecl(d, out);
          if (ts.isBindingElement(parent) && ts.isObjectBindingPattern(parent.parent)) {
            const name = (parent.propertyName && ts.isIdentifier(parent.propertyName) ? parent.propertyName : parent.name);
            if (ts.isIdentifier(name) && (parent.name === n || parent.propertyName === n)) {
              const t = checker.getTypeAtLocation(parent.parent);
              const prop = t.getProperty(name.text);
              for (const d of prop?.declarations ?? []) targetsOfDecl(d, out);
            }
          }
          for (const t of out) addEdge(here, t);
        }
      }
      if (ts.isCallExpression(n) && n.expression.kind === ts.SyntaxKind.ImportKeyword) {
        const spec = n.arguments[0];
        if (spec && ts.isStringLiteralLike(spec)) {
          const sym = checker.getSymbolAtLocation(spec);
          for (const d of sym?.declarations ?? []) {
            const tsf = d.getSourceFile();
            if (!sourceSet.has(tsf)) continue;
            addEdge(here, tsf);
            const msym = checker.getSymbolAtLocation(tsf);
            // Only the default export (React `lazy`); a named export is reached when the code names it
            // (`const { x } = await import(…)`, `.then((m) => m.x)`), through the checker like any other member.
            for (const ex of msym ? checker.getExportsOfModule(msym) : []) {
              if (ex.escapedName !== 'default') continue;
              const outs = new Set();
              for (const ed of resolveSymbol(ex).declarations ?? []) targetsOfDecl(ed, outs);
              for (const t of outs) addEdge(here, t);
            }
          }
        }
      }
      if (ts.isCallExpression(n) || ts.isNewExpression(n)) classifyCall(n, here, sf);
      ts.forEachChild(n, visit);
    };
    visit(sf);
  }
  // A module's top-level statements run when anything in it is used.
  for (const [sf, cs] of containersOfFile) for (const c of cs) if (c !== sf) addEdge(c, sf);

  function declKey(decl) {
    const c = containerOf(decl);
    return ts.isSourceFile(c) ? null : label(c);
  }

  function classifyCall(n, here, sf) {
    const callee = unwrap(n.expression);
    if (ts.isNewExpression(n)) {
      if (ts.isIdentifier(callee) && OTHER_PRIMITIVES.has(callee.text) && isGlobal(callee)) {
        primitiveUses.push({ node: n, here, sf, kind: callee.text });
      }
      return;
    }
    let sym = callee ? resolveSymbol(checker.getSymbolAtLocation(ts.isPropertyAccessExpression(callee) ? callee.name : callee)) : undefined;
    const decl = sym?.declarations?.[0];
    const key = decl ? declKey(decl) : null;
    if (key && wrappers[key]) {
      calls.push({ node: n, here, sf, wrapper: wrappers[key], via: key });
      return;
    }
    if (key && socketWrappers[key]) {
      socketCalls.push({ node: n, here, sf, eventArg: socketWrappers[key].eventArg, via: key });
      return;
    }
    if (decl && isSocketIo(decl)) {
      // socket.io: `io(url, …)` opens the connection; `socket.emit(event, …)` sends an event.
      if (ts.isIdentifier(callee) && callee.text === 'io') {
        primitiveUses.push({ node: n, here, sf, kind: 'socket.io' });
        return;
      }
      if (ts.isPropertyAccessExpression(callee) && callee.name.text === 'emit') {
        primitiveUses.push({ node: n, here, sf, kind: 'socket.emit' });
        return;
      }
    }
    if (ts.isIdentifier(callee) && callee.text === 'fetch' && isGlobal(callee)) {
      primitiveUses.push({ node: n, here, sf, kind: 'fetch' });
      return;
    }
    if (ts.isPropertyAccessExpression(callee) && callee.name.text === 'sendBeacon') {
      primitiveUses.push({ node: n, here, sf, kind: 'sendBeacon' });
      return;
    }
    const axiosRoot = (e) => ts.isIdentifier(e) && isAxios(e);
    if (axiosRoot(callee)) { primitiveUses.push({ node: n, here, sf, kind: 'axios', method: null }); return; }
    if (ts.isPropertyAccessExpression(callee) && axiosRoot(unwrap(callee.expression))
      && AXIOS_METHODS.has(callee.name.text)) {
      primitiveUses.push({ node: n, here, sf, kind: 'axios', method: callee.name.text });
    }
  }
  function isGlobal(id) {
    const sym = checker.getSymbolAtLocation(id);
    return !sym || (sym.declarations ?? []).every((d) => d.getSourceFile().isDeclarationFile);
  }
  function isSocketIo(decl) {
    return /node_modules[\\/](socket\.io-client|@socket\.io[\\/]component-emitter)[\\/]/.test(decl.getSourceFile().fileName);
  }
  function isAxios(id) {
    const sym = resolveSymbol(checker.getSymbolAtLocation(id));
    return (sym?.declarations ?? []).some((d) => /node_modules[\\/]axios[\\/]/.test(d.getSourceFile().fileName));
  }

  // ── reachability ──────────────────────────────────────────────────────────────────────────────────────────────
  const entrySf = sources.find((sf) => rel(sf) === entry);
  if (!entrySf) throw new Error(`entry module ${entry} not found`);
  const parent = new Map([[entrySf, null]]);
  const queue = [entrySf];
  while (queue.length) {
    const c = queue.shift();
    for (const t of edges.get(c) ?? []) if (!parent.has(t)) { parent.set(t, c); queue.push(t); }
  }
  const chainOf = (c) => {
    const out = [];
    for (let x = c; x; x = parent.get(x)) out.unshift(label(x));
    return out;
  };

  // ── evaluation ────────────────────────────────────────────────────────────────────────────────────────────────
  const product = (a, b) => {
    if (!a || !b) return null;
    const out = [];
    for (const x of a) for (const y of b) { out.push(x + y); if (out.length > MAX_PATTERNS) return null; }
    return out;
  };
  const literalUnion = (expr) => {
    const t = checker.getTypeAtLocation(expr);
    const parts = t.isUnion() ? t.types : [t];
    if (parts.length && parts.every((p) => p.isStringLiteral())) return parts.map((p) => p.value);
    return null;
  };
  const evaluate = (expr, seen = new Set()) => {
    expr = unwrap(expr);
    if (!expr) return [UNKNOWN];
    if (ts.isStringLiteralLike(expr)) return [expr.text];
    if (ts.isTemplateExpression(expr)) {
      let acc = [expr.head.text];
      for (const span of expr.templateSpans) {
        acc = product(product(acc, evaluate(span.expression, seen)), [span.literal.text]);
        if (!acc) return [UNKNOWN];
      }
      return acc;
    }
    if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.PlusToken) {
      return product(evaluate(expr.left, seen), evaluate(expr.right, seen)) ?? [UNKNOWN];
    }
    if (ts.isConditionalExpression(expr)) return [...evaluate(expr.whenTrue, seen), ...evaluate(expr.whenFalse, seen)];
    const lits = literalUnion(expr);
    if (lits) return lits;
    if (ts.isIdentifier(expr) || ts.isPropertyAccessExpression(expr)) {
      const sym = resolveSymbol(checker.getSymbolAtLocation(ts.isPropertyAccessExpression(expr) ? expr.name : expr));
      const decl = sym?.declarations?.[0];
      if (!decl || seen.has(decl)) return [UNKNOWN];
      const key = declKey(decl);
      if (key && key in constants) return [constants[key]];
      if (ts.isVariableDeclaration(decl) && decl.initializer
        && (ts.getCombinedNodeFlags(decl) & ts.NodeFlags.Const)) {
        return evaluate(decl.initializer, new Set(seen).add(decl));
      }
      if (ts.isPropertyAssignment(decl) && decl.initializer) return evaluate(decl.initializer, new Set(seen).add(decl));
      return [UNKNOWN];
    }
    if (ts.isCallExpression(expr)) {
      // A local path builder (`const k = (key) => `${BASE}/${encodeURIComponent(key)}``): its one returned
      // expression is evaluated, each parameter it uses being a dynamic part.
      const decl = resolveSymbol(checker.getSymbolAtLocation(unwrap(expr.expression)))?.declarations?.[0];
      let fn = decl && ts.isVariableDeclaration(decl) ? unwrap(decl.initializer) : decl;
      if (fn && !seen.has(fn) && sourceSet.has(fn.getSourceFile())) {
        let body = null;
        if (ts.isArrowFunction(fn) && !ts.isBlock(fn.body)) body = fn.body;
        else if ((ts.isArrowFunction(fn) || ts.isFunctionDeclaration(fn) || ts.isFunctionExpression(fn)) && fn.body
          && ts.isBlock(fn.body) && fn.body.statements.length === 1 && ts.isReturnStatement(fn.body.statements[0])) {
          body = fn.body.statements[0].expression;
        }
        if (body) return evaluate(body, new Set(seen).add(fn));
      }
    }
    return [UNKNOWN];
  };
  /** A pattern → `{path}` with `{}` parameters, `{external}`, or `{error}`. */
  const normalisePath = (pattern, prefix) => {
    let p = prefix + pattern;
    const q = p.indexOf('?');
    if (q >= 0) p = p.slice(0, q);
    if (/^https?:\/\//.test(p)) return { external: p.replace(new RegExp(UNKNOWN, 'g'), '{}') };
    if (p.startsWith(UNKNOWN)) return { error: 'the base of the URL is not a literal' };
    if (!p.startsWith('/')) return { error: `a relative path ${JSON.stringify(p)}` };
    const segs = p.split('/').slice(1).map((s) => {
      if (s === UNKNOWN) return '{}';
      if (s.includes(UNKNOWN)) {
        // A dynamic part at the END of the last segment is a query appended without a literal '?', which the
        // evaluator could not see into: that is unresolved, so the code must be reshaped (Q-A3 (a)).
        return null;
      }
      return s;
    });
    if (segs.some((s) => s === null)) return { error: `a dynamic part inside a path segment: ${p.replace(new RegExp(UNKNOWN, 'g'), '${…}')}` };
    let out = '/' + segs.join('/');
    if (out.length > 1 && out.endsWith('/')) out = out.slice(0, -1);
    return { path: out };
  };
  const objectLiteralOf = (expr, seen = new Set()) => {
    expr = unwrap(expr);
    if (!expr) return null;
    if (ts.isObjectLiteralExpression(expr)) return expr;
    if (ts.isIdentifier(expr)) {
      const decl = resolveSymbol(checker.getSymbolAtLocation(expr))?.declarations?.[0];
      if (decl && !seen.has(decl) && ts.isVariableDeclaration(decl) && decl.initializer) {
        return objectLiteralOf(decl.initializer, new Set(seen).add(decl));
      }
    }
    return null;
  };
  const propOf = (obj, name) => obj.properties.find((p) => p.name && ts.isIdentifier(p.name) && p.name.text === name);
  const methodsOf = (optionsExpr) => {
    if (!optionsExpr) return { methods: ['GET'] };
    const obj = objectLiteralOf(optionsExpr);
    if (!obj) return { error: 'the request options are not an object literal' };
    const m = propOf(obj, 'method');
    if (!m) {
      if (obj.properties.some((p) => ts.isSpreadAssignment(p))) return { error: 'the method may come from a spread' };
      return { methods: ['GET'] };
    }
    const vals = ts.isPropertyAssignment(m) ? evaluate(m.initializer) : evaluate(m.name);
    if (vals.some((v) => v.includes(UNKNOWN))) return { error: 'the method is not a literal' };
    return { methods: [...new Set(vals.map((v) => v.toUpperCase()))] };
  };
  const keysOfType = (expr) => {
    const t = checker.getTypeAtLocation(expr);
    if (t.flags & (ts.TypeFlags.Any | ts.TypeFlags.Unknown)) return null;
    if (checker.isArrayType?.(t) || checker.isTupleType?.(t) || !(t.flags & ts.TypeFlags.Object)) return null;
    // Symbol-keyed members (`__@iterator@45`) carry checker-internal ids: never a body key, and not stable.
    const props = checker.getPropertiesOfType(t).filter((p) => !p.name.startsWith('__@'));
    return props.length ? props.map((p) => p.name).sort() : null;
  };
  const keysOfData = (expr) => {
    expr = unwrap(expr);
    if (!expr) return null;
    const obj = objectLiteralOf(expr);
    if (obj) {
      const keys = [];
      for (const p of obj.properties) {
        if (ts.isSpreadAssignment(p)) { const k = keysOfType(p.expression); if (!k) return null; keys.push(...k); }
        else if (p.name && (ts.isIdentifier(p.name) || ts.isStringLiteral(p.name))) keys.push(p.name.text);
        else return null;
      }
      return [...new Set(keys)].sort();
    }
    return keysOfType(expr);
  };
  const bodyKeysOf = (optionsExpr) => {
    if (!optionsExpr) return [];
    const obj = objectLiteralOf(optionsExpr);
    if (!obj) return null;
    const b = propOf(obj, 'body');
    if (!b) return obj.properties.some((p) => ts.isSpreadAssignment(p)) ? null : [];
    const init = ts.isPropertyAssignment(b) ? unwrap(b.initializer) : b.name;
    if (ts.isCallExpression(init) && ts.isPropertyAccessExpression(init.expression)
      && init.expression.name.text === 'stringify' && init.arguments[0]) return keysOfData(init.arguments[0]);
    return null;
  };

  // ── entries ───────────────────────────────────────────────────────────────────────────────────────────────────
  const entries = [];
  const unmounted = [];
  const unresolved = [];
  const externals = [];
  const sockets = [];
  const siteOf = (node, sf) => `${rel(sf)}:${sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1}`;
  const emit = (node, here, sf, methods, patterns, prefix, bodyKeys, via) => {
    const site = siteOf(node, sf);
    for (const pattern of patterns) {
      const np = normalisePath(pattern, prefix);
      if (np.error) { unresolved.push({ site, container: label(here), reason: np.error }); continue; }
      if (np.external) { externals.push({ site, url: np.external }); continue; }
      for (const method of methods) {
        const row = { method, path: np.path, site, container: label(here) };
        if (method !== 'GET') row.body_keys = bodyKeys ?? 'unresolved';
        if (via) row.via = via;
        if (parent.has(here)) entries.push({ ...row, chain: chainOf(here) });
        else unmounted.push(row);
      }
    }
  };
  for (const c of calls) {
    const args = c.node.arguments;
    const patterns = evaluate(args[c.wrapper.pathArg]);
    const m = methodsOf(args[c.wrapper.optionsArg]);
    if (m.error) { unresolved.push({ site: siteOf(c.node, c.sf), container: label(c.here), reason: m.error }); continue; }
    emit(c.node, c.here, c.sf, m.methods, patterns, c.wrapper.prefix, bodyKeysOf(args[c.wrapper.optionsArg]), c.via.split('#')[1]);
  }
  const socketEvent = (node, here, sf, eventExpr, via) => {
    const site = siteOf(node, sf);
    const events = evaluate(eventExpr);
    if (!eventExpr || events.some((e) => e.includes(UNKNOWN))) {
      unresolved.push({ site, container: label(here), reason: 'a socket.io event whose name is not a literal' });
      return;
    }
    for (const event of events) {
      sockets.push({ event, site, container: label(here), via, mounted: parent.has(here) });
    }
  };
  for (const c of socketCalls) socketEvent(c.node, c.here, c.sf, c.node.arguments[c.eventArg], c.via.split('#')[1]);
  const wrapperBodies = new Set([...Object.keys(wrappers), ...Object.keys(socketWrappers)]);
  for (const u of primitiveUses) {
    // A wrapper's body, its own locals included (`request`'s `const response = await fetch(…)`).
    const here = label(u.here);
    if ([...wrapperBodies].some((w) => here === w || here.startsWith(`${w}.`))) continue;
    const site = siteOf(u.node, u.sf);
    const args = u.node.arguments ?? [];
    if (u.kind === 'fetch') {
      const m = methodsOf(args[1]);
      if (m.error) { unresolved.push({ site, container: label(u.here), reason: m.error }); continue; }
      emit(u.node, u.here, u.sf, m.methods, evaluate(args[0]), '', bodyKeysOf(args[1]), 'fetch');
    } else if (u.kind === 'socket.emit') {
      socketEvent(u.node, u.here, u.sf, args[0], 'emit');
    } else if (u.kind === 'socket.io') {
      // The connection itself: same-origin by default (the url argument is the page's own origin), no write route.
      sockets.push({ event: '(connect)', site, container: label(u.here), via: 'io', mounted: parent.has(u.here) });
    } else if (u.kind === 'axios' && u.method && u.method !== 'request') {
      const data = AXIOS_DATA.has(u.method) ? (args[1] ? keysOfData(args[1]) : []) : null;
      emit(u.node, u.here, u.sf, [u.method.toUpperCase()], evaluate(args[0]), '', data, 'axios');
    } else {
      unresolved.push({ site, container: label(u.here), reason: `${u.kind}${u.method ? '.' + u.method : '()'} is not a form the index reads` });
    }
  }
  const order = (a, b) => (a.path ?? a.site).localeCompare(b.path ?? b.site) || (a.method ?? '').localeCompare(b.method ?? '')
    || a.site.localeCompare(b.site, 'en', { numeric: true });
  entries.sort(order);
  unmounted.sort(order);
  unresolved.sort((a, b) => a.site.localeCompare(b.site, 'en', { numeric: true }));
  externals.sort((a, b) => a.site.localeCompare(b.site, 'en', { numeric: true }));
  sockets.sort((a, b) => a.event.localeCompare(b.event) || a.site.localeCompare(b.site, 'en', { numeric: true }));
  return {
    kind: INDEX_KIND,
    entry,
    wrappers: Object.keys(wrappers).sort(),
    socket_wrappers: Object.keys(socketWrappers).sort(),
    counts: { entries: entries.length, unmounted: unmounted.length, unresolved: unresolved.length,
      external: externals.length, sockets: sockets.length, modules: sources.length, reached_containers: parent.size },
    entries,
    unmounted,
    unresolved,
    external: externals,
    sockets,
  };
}

export function serialise(index) {
  return JSON.stringify(index, null, 1) + '\n';
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const text = serialise(buildIndex());
  if (process.argv.includes('--check')) {
    let committed = '';
    try { committed = readFileSync(INDEX_PATH, 'utf8'); } catch { /* missing */ }
    if (committed !== text) {
      console.error(`${path.relative(process.cwd(), INDEX_PATH)} is stale: run node scripts/parity/ui-call-index.mjs`);
      process.exit(1);
    }
    console.log('ui-call-index: up to date');
  } else {
    writeFileSync(INDEX_PATH, text);
    const c = JSON.parse(text).counts;
    console.log(`ui-call-index: ${c.entries} mounted calls, ${c.unmounted} unmounted, ${c.unresolved} unresolved, ${c.external} external`);
  }
}
