# AGENTS.md

Dependency-free static web app: a neural-network teaching simulator with a Chinese UI. No package.json, no tests, no linter config; the only tooling is a single-file inliner.

## Layout

- `src/` — editable source: `index.html`, `style.css`, `nn.js`, `editor.js`, `app.js`, `build.py`.
- `neural-network-simulator.html` (repo root) — committed build artifact: the same app with CSS/JS inlined. Never edit it directly; edit source and rebuild.

## Build and verify

```sh
cd src && python3 build.py && mv neural-network-simulator.html ../ && chmod +x ../neural-network-simulator.html
```

- `build.py` uses paths relative to cwd: it reads `index.html`, `nn.js`, `editor.js`, `app.js`, `style.css` from the current directory and writes `neural-network-simulator.html` into that same directory. Run it from inside `src/`, then move the output to the repo root. Running it from the root fails with `FileNotFoundError`.
- The build is the only check: it inlines everything and runs `node --check` on each `<script>` block (temp files in `/tmp/_chk_*.js`), exiting 1 on syntax errors. Requires `python3` and `node`.
- The build writes the output with mode 644 while the repo tracks it as 100755, so without `chmod +x` git reports a mode-only diff.
- No other automated verification exists.

## Architecture

- Plain global scripts, no modules or bundler. Load order in `index.html` matters: `nn.js` → `editor.js` → `app.js`; all files share global scope.
- `nn.js` (no DOM): `ACT` activation table (`f`/`df`), `Net` for MLP (node+edge DAG, forward/backward, per-node/edge locks), `SeqNet` for RNN/LSTM/GRU (BPTT, parameters in `.P`).
- `editor.js`: in-canvas edit cards, context menu, tooltips. Depends on globals defined later in `app.js` (`net`, `drawAll`, `mode`, `data`); `app.js` monkey-patches `edCloseAll` and `drawAll` (`_drawAll` / `_edCloseAll`) to keep editor DOM in sync.
- `app.js`: global state (`net`, `seq`, `netType`, `mode`, `data`), canvas drawing (`drawAll`, `drawSeq`), data generation and CSV import (`parseCSV`), `buildNetwork`, epoch/training loops, event bindings, init.
- For sequence models (`netType !== 'mlp'`), `net` is meant to alias `seq` so drawing/training use one reference; `arch-hidden` then means recurrent unit count (first value only) and the activation select is hidden.
- Adding an activation requires registering it in both `ACT` (`nn.js`) and `ACT_INFO` (`editor.js`); the hidden-activation `<select id="arch-act">` in `index.html` is a separate hardcoded list.
- UI strings, code comments, and commit messages are Chinese; keep new text consistent.

## Known trap

- At the top of `app.js`, `net` is declared `const`, but `buildNetwork()` and `setNetType()` reassign it (`net = seq`, `net = new Net()`). Switching to or from RNN/LSTM/GRU throws `TypeError: Assignment to constant variable`. Change it to `let` when working on that flow.
