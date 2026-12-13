/* Admin console: decision trace (live), policies editor, eval runner. */
(function () {
  const { el, api, renderMarkdown, cost, seconds, title, pill, ticketCard } = window.Bookly;
  const $ = (id) => document.getElementById(id);
  const POLL_MS = 2000;

  let S = null;
  let signature = "";
  const open = new Set(); // details elements the user expanded, kept across live refreshes
  let seenTurns = 0; // turn count at the last render, so we only auto-scroll when new turns arrive

  function showTab(name) {
    for (const t of document.querySelectorAll(".tab")) t.classList.toggle("active", t.dataset.tab === name);
    for (const p of document.querySelectorAll(".panel")) p.hidden = p.id !== "panel-" + name;
    if (name === "policies" && !policies.loaded) policies.load();
    if (name === "evals" && !evals.loaded) evals.load();
  }

  function details(key, label, content) {
    const node = el("details", { "data-key": key }, el("summary", {}, label), content);
    node.open = open.has(key);
    node.addEventListener("toggle", () => (node.open ? open.add(key) : open.delete(key)));
    return node;
  }

  function toolCard(call, turnId) {
    const key = turnId + ":" + call.call_id;
    const blocked = call.guardrail_triggered;
    return el("div", { class: "tool" + (blocked ? " blocked" : "") },
      el("div", { class: "tool-head" },
        el("code", {}, call.tool_name),
        blocked ? pill("Guardrail Triggered", "amber") : call.ok ? pill("ok", "green") : pill(call.error_code || "error", "red"),
        el("span", { class: "dur" }, call.duration_ms.toFixed(1) + " ms")),
      blocked && el("div", { class: "why" }, call.guardrail_reason),
      call.ignored_arguments.length > 0 && el("div", { class: "why" }, "Ignored undeclared arguments: " + call.ignored_arguments.join(", ")),
      el("pre", {}, JSON.stringify(call.arguments, null, 2)),
      details(key + ":result", "Result", el("pre", {}, JSON.stringify(call.result, null, 2))));
  }

  function turnCard(t, number) {
    const u = t.usage;
    const guarded = t.tool_calls.filter((c) => c.guardrail_triggered).length;
    return el("div", { class: "card turn" },
      el("div", { class: "turn-head" },
        el("span", { class: "when" }, "Turn " + number + " \u00b7 " + new Date(t.timestamp).toLocaleTimeString() + " \u00b7 " + (t.customer_id || "Guest")),
        guarded > 0 && pill("Guardrail Triggered", "amber"),
        t.escalated && pill("Escalated", "red"),
        t.hit_round_limit && pill("Round limit", "red")),
      el("div", { class: "quote" }, "\u201c" + t.user_message + "\u201d"),
      Object.assign(el("p", { class: "reply" }), { innerHTML: renderMarkdown(t.assistant_reply) }),
      el("div", { class: "stats" },
        [seconds(t.latency_ms), cost(u.estimated_cost_usd), u.input_tokens + " in (" + u.cached_input_tokens + " cached)", u.output_tokens + " out",
         t.llm_rounds + (t.llm_rounds === 1 ? " round" : " rounds"), t.reasoning_effort].join(" \u00b7 ")),
      ...t.tool_calls.map((c) => toolCard(c, t.turn_id)));
  }

  function renderTrace() {
    const u = S.usage;
    const kpis = [
      ["Turns", u.turns],
      ["Cache Hit", u.cache_hit_pct.toFixed(1) + "%"],
      ["Total Cost", cost(u.total_cost_usd)],
      ["Last Latency", seconds(u.last_latency_ms)],
    ];
    const who = S.customer ? S.customer.name + " (" + S.customer.customer_id + ")" : "Guest (not signed in)";
    // Chronological: Turn 1 at the top, newest turn at the bottom, mirroring the chat.
    const turns = S.traces.map((t, i) => turnCard(t, i + 1));
    $("trace").replaceChildren(
      el("div", { class: "kpis" }, kpis.map(([label, value]) => el("div", { class: "kpi" }, el("span", {}, label), el("b", {}, value)))),
      el("div", { class: "context" }, "Active session: " + who),
      el("h3", { class: "section-title" }, "Turns"),
      ...(turns.length ? turns : [el("div", { class: "card note" }, "No turns yet. Chat in the customer view and every decision shows up here live.")]),
      el("h3", { class: "section-title", style: "margin-top:22px" }, "Escalation tickets"),
      ...(S.all_tickets.length ? S.all_tickets.slice().reverse().map(ticketCard) : [el("div", { class: "card note" }, "No tickets created.")]));
  }

  async function refresh() {
    if (document.hidden) return;
    const data = await api("/api/session");
    if (!data.ok) return;
    const sig = JSON.stringify([data.traces.map((t) => t.turn_id), data.customer, data.all_tickets.length, data.model]);
    S = data;
    $("model").textContent = "Live: " + data.model;
    if (sig !== signature) { signature = sig; renderTrace(); }
    // Follow new turns to the bottom, but never move the scroll position otherwise,
    // so reading an earlier turn is not interrupted by the 2-second polling.
    if (data.traces.length > seenTurns && !$("panel-trace").hidden) {
      const scroller = document.querySelector(".admin-main");
      scroller.scrollTop = scroller.scrollHeight;
    }
    seenTurns = data.traces.length;
  }

  const policies = {
    loaded: false,
    files: {},
    current: null,
    async load() {
      const data = await api("/api/kb");
      if (!data.ok) return this.status(data.error, "error");
      this.files = Object.fromEntries(data.files.map((f) => [f.filename, f.content]));
      this.loaded = true;
      const names = Object.keys(this.files);
      $("policy-select").replaceChildren(...names.map((n) => el("option", { value: n }, n)));
      this.pick(this.current && this.files[this.current] != null ? this.current : names[0]);
    },
    pick(name) {
      this.current = name;
      $("policy-select").value = name;
      $("policy-editor").value = this.files[name] ?? "";
      this.status("");
    },
    status(text, kind = "") {
      const node = $("policy-status");
      node.textContent = text;
      node.className = "status " + kind;
    },
    async save() {
      const content = $("policy-editor").value;
      $("policy-save").disabled = true;
      this.status("Saving...");
      const data = await api("/api/kb/" + encodeURIComponent(this.current), "PUT", { content });
      $("policy-save").disabled = false;
      if (data.ok) { this.files[this.current] = content.trim(); this.status("Saved and reloaded. The next turn uses the new policy.", "ok"); }
      else this.status(data.error || "Save failed.", "error");
    },
  };

  const runKey = (run) => run.run_id || run.timestamp;

  function runLabel(run) {
    const when = new Date(run.timestamp).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
    return when + " \u00b7 " + run.model + " \u00b7 " + run.reasoning_effort + " (" + run.passed_count + "/" + run.total_count + ")";
  }

  /** Same logic as diff_runs() in evals/suite.py. Deltas are current minus baseline. */
  function diffRuns(current, baseline) {
    const changes = [];
    if (current.model !== baseline.model) changes.push("model: " + baseline.model + " -> " + current.model);
    if (current.reasoning_effort !== baseline.reasoning_effort) {
      changes.push("reasoning_effort: " + baseline.reasoning_effort + " -> " + current.reasoning_effort);
    }
    const a = current.fingerprint, b = baseline.fingerprint;
    if (a && b) {
      if (a.prompt_hash !== b.prompt_hash) changes.push("system prompt (src/prompts.py)");
      const names = [...new Set([...Object.keys(a.kb_hashes), ...Object.keys(b.kb_hashes)])].sort();
      for (const name of names) if (a.kb_hashes[name] !== b.kb_hashes[name]) changes.push("kb/" + name);
    }
    const before = Object.fromEntries(baseline.results.map((r) => [r.id, r]));
    const scenarios = {};
    for (const r of current.results) {
      const old = before[r.id];
      if (!old) continue;
      scenarios[r.id] = {
        status: r.passed === old.passed ? "unchanged" : r.passed ? "fixed" : "regressed",
        latency_delta_ms: r.latency_ms - old.latency_ms,
        cost_delta_usd: Math.round((r.cost_usd - old.cost_usd) * 1e6) / 1e6,
      };
    }
    return {
      changes,
      comparable: Boolean(a && b),
      kpis: {
        passed: current.passed_count - baseline.passed_count,
        p95: current.p95_latency_ms - baseline.p95_latency_ms,
        cache: current.cache_hit_pct - baseline.cache_hit_pct,
        cost: current.total_cost_usd - baseline.total_cost_usd,
      },
      scenarios,
    };
  }

  const signed = (n, text) => (n > 0 ? "+" : n < 0 ? "-" : "") + text;

  /** Delta line under a KPI value. better is the sign (+1 or -1) that counts as an improvement. */
  function kpiDelta(value, text, better) {
    const kind = value === 0 ? "" : Math.sign(value) === better ? " better" : " worse";
    return el("small", { class: "delta" + kind }, value === 0 ? "no change" : signed(value, text));
  }

  function changedBar(diff, baseline) {
    const pills = diff.changes.length
      ? diff.changes.map((c) => pill(c))
      : [el("span", { class: "muted" }, "No model, reasoning, prompt, or policy changes detected")];
    return el("div", { class: "changed" },
      el("b", {}, "What changed"),
      ...pills,
      !diff.comparable && el("span", { class: "muted" }, "(prompt and policy changes unknown: baseline predates fingerprints)"),
      el("span", { class: "muted since" }, "vs " + runLabel(baseline)));
  }


  function checkList(checks) {
    return el("ul", { class: "checks" }, checks.map((c) =>
      el("li", {}, pill(c.passed ? "Pass" : "Fail", c.passed ? "green" : "red"),
        el("span", {}, c.name, c.detail && el("span", { class: "detail" }, " \u00b7 " + c.detail)))));
  }

  function transcript(turns) {
    return turns.map((t) => el("div", { class: "eval-turn" },
      el("div", { class: "quote" }, "\u201c" + t.user + "\u201d"),
      Object.assign(el("p", { class: "reply" }), { innerHTML: renderMarkdown(t.assistant) }),
      el("div", { class: "stats" }, "Tools: " + (t.tools_called.join(", ") || "none") + " \u00b7 " + seconds(t.latency_ms)),
      t.guardrails.map((g) => el("div", { class: "why" }, "Guardrail: " + g))));
  }

  /** Per-scenario cost delta: lower is better. Changes under $0.000005 read as no change. */
  function costDelta(value) {
    const zero = Math.abs(value) < 0.000005;
    return el("span", { class: "delta-chip" + (zero ? "" : value < 0 ? " better" : " worse") },
      zero ? "no change" : signed(value, "$" + Math.abs(value).toFixed(4)));
  }

  function resultCard(r, delta) {
    const passed = r.checks.filter((c) => c.passed).length;
    const secs = delta ? Math.round(Math.abs(delta.latency_delta_ms) / 100) / 10 : 0; // one decimal, so tiny deltas read 0.0s
    return el("div", { class: "card" },
      el("div", { class: "card-head" },
        el("b", {}, r.name), pill(r.passed ? "PASS" : "FAIL", r.passed ? "green" : "red"),
        delta && delta.status === "fixed" && pill("Fixed", "green"),
        delta && delta.status === "regressed" && pill("Regressed", "red"),
        delta && el("span", { class: "delta-chip" + (secs === 0 ? "" : delta.latency_delta_ms < 0 ? " better" : " worse") },
          secs === 0 ? "0.0s" : signed(delta.latency_delta_ms, secs.toFixed(1) + "s")),
        el("span", { class: "eval-stats" }, seconds(r.latency_ms) + " \u00b7 " + cost(r.cost_usd),
          delta && costDelta(delta.cost_delta_usd))),
      el("div", { class: "card-sub" }, passed + " / " + r.checks.length + " checks passed"),
      r.error && el("div", { class: "why" }, r.error),
      details("eval:" + r.id, "Checks and transcript", el("div", {}, checkList(r.checks), transcript(r.turns))));
  }

  function definitionCard(s) {
    return el("div", { class: "card" },
      el("div", { class: "card-head" }, el("b", {}, s.name), pill("Ready"),
        el("span", { class: "eval-stats" }, (s.customer_id || "Guest") + " \u00b7 " + s.turns + (s.turns === 1 ? " turn" : " turns"))),
      el("div", { class: "card-sub" }, s.description));
  }

  function liveCard(s, state) {
    const r = state.result;
    if (r) return resultCard(r, null);
    const running = state.status === "running";
    return el("div", { class: "card live" + (running ? " running" : " pending") },
      el("div", { class: "card-head" }, el("b", {}, s.name), pill(running ? "Running" : "Pending", running ? "dark" : "")),
      el("div", { class: "card-sub" }, s.description),
      running && el("div", { class: "activity" }, state.message || "Starting..."));
  }

  const evals = {
    loaded: false,
    data: null,
    running: false,
    baselineKey: "",
    history() { return (this.data && this.data.history) || []; },
    /** Runs that can be a baseline: everything in history except the run on screen. */
    baselines() {
      const latest = this.data && this.data.latest;
      return this.history().filter((h) => !latest || runKey(h) !== runKey(latest));
    },
    /** "Scenarios" on the left, last-run time and model/effort on the right. Empty on the right before any run. */
    headingRow(latest) {
      return el("div", { class: "list-head" },
        el("h3", { class: "section-title" }, "Scenarios"),
        latest && el("span", { class: "status" },
          "Last run " + new Date(latest.timestamp).toLocaleString() + " \u00b7 " + latest.model + " \u00b7 " + latest.reasoning_effort));
    },
    renderCompare() {
      const select = $("eval-compare");
      const options = this.baselines();
      if (!options.some((h) => runKey(h) === this.baselineKey)) this.baselineKey = "";
      if (options.length === 0) {
        select.replaceChildren(el("option", { value: "", disabled: true }, "Run twice to compare"));
        select.disabled = true;
      } else {
        select.replaceChildren(
          el("option", { value: "" }, "No comparison"),
          ...options.map((h) => el("option", { value: runKey(h) }, "Compare: " + runLabel(h))));
        select.disabled = this.running;
      }
      select.value = this.baselineKey;
    },
    status(text, kind = "") {
      const node = $("eval-status");
      node.textContent = text;
      node.className = "status " + kind;
    },
    models() { return (this.data && this.data.models) || []; },
    selectedModel() {
      const id = $("eval-model").value;
      return this.models().find((m) => m.id === id) || null;
    },
    fillModels() {
      const select = $("eval-model");
      if (select.options.length || !this.models().length) return;
      select.replaceChildren(...this.models().map((m) => el("option", { value: m.id }, m.id + " \u00b7 " + m.tier)));
      select.value = this.models()[0].id;
      this.syncEfforts();
    },
    /** Disable effort values the selected model rejects (gpt-6.3-astra has no "none"). */
    syncEfforts() {
      const m = this.selectedModel();
      if (!m) return;
      for (const o of $("eval-effort").options) o.disabled = !m.reasoning_efforts.includes(o.value);
      if (!m.reasoning_efforts.includes($("eval-effort").value)) $("eval-effort").value = m.reasoning_efforts[0];
    },
    hideConfirm() { $("eval-confirm").hidden = true; },
    /** Estimated full-suite cost: latest run's token totals (or a typical baseline) at the model's rates. */
    forecast(m) {
      const latest = this.data && this.data.latest;
      let input = 35000, cached = 25000, output = 2500;
      if (latest && latest.results.length) {
        input = latest.results.reduce((n, r) => n + r.input_tokens, 0);
        cached = latest.results.reduce((n, r) => n + r.cached_tokens, 0);
        output = latest.results.reduce((n, r) => n + r.output_tokens, 0);
      }
      return ((input - cached) * m.input_per_1m + cached * m.cached_input_per_1m + output * m.output_per_1m) / 1e6;
    },
    showConfirm(m) {
      const rate = (n) => "$" + n.toFixed(2);
      const count = this.data ? this.data.scenarios.length : 8;
      $("eval-confirm").replaceChildren(
        el("span", { class: "confirm-text" },
          "Running " + count + " scenarios on " + m.id + " (" + rate(m.input_per_1m) + "/1M in, " + rate(m.output_per_1m) +
          "/1M out) is estimated at ~$" + this.forecast(m).toFixed(4) + " for the full suite."),
        el("span", { class: "spacer" }),
        el("button", { class: "btn primary", id: "eval-confirm-run", onclick: () => { this.hideConfirm(); this.run(true); } }, "Run anyway"),
        el("button", { class: "btn", id: "eval-confirm-cancel", onclick: () => this.hideConfirm() }, "Cancel"));
      $("eval-confirm").hidden = false;
    },
    /** Run Evals click: pricier models ask for confirmation first. */
    requestRun() {
      if (this.running) return;
      const m = this.selectedModel();
      if (m && m.requires_confirmation) return this.showConfirm(m);
      this.hideConfirm();
      this.run();
    },
    async load() {
      const data = await api("/api/evals/latest");
      if (!data.ok) return this.status(data.error, "error");
      this.data = data;
      this.loaded = true;
      this.fillModels();
      this.render();
    },
    render() {
      const { scenarios, latest } = this.data;
      this.renderCompare();
      const baseline = this.baselineKey ? this.baselines().find((h) => runKey(h) === this.baselineKey) : null;
      const diff = latest && baseline ? diffRuns(latest, baseline) : null;
      const k = diff && diff.kpis;
      const kpis = latest
        ? [["Pass Rate", latest.passed_count + " / " + latest.total_count], ["p95 Latency", seconds(latest.p95_latency_ms)],
           ["Cache Hit", latest.cache_hit_pct.toFixed(1) + "%"], ["Suite Cost", cost(latest.total_cost_usd)]]
        : ["Pass Rate", "p95 Latency", "Cache Hit", "Suite Cost"].map((label) => [label, "-"]);
      const deltas = diff
        ? [kpiDelta(k.passed, String(Math.abs(k.passed)), 1),
           kpiDelta(Math.round(k.p95 / 100) / 10, (Math.abs(k.p95) / 1000).toFixed(1) + "s", -1),
           kpiDelta(k.cache, Math.abs(k.cache).toFixed(1) + "%", 1),
           kpiDelta(k.cost, cost(Math.abs(k.cost)), -1)]
        : [];
      if (latest && !this.running && ["none", "low", "medium"].includes(latest.reasoning_effort)) $("eval-effort").value = latest.reasoning_effort;
      this.syncEfforts();
      $("evals").replaceChildren(
        ...(diff ? [changedBar(diff, baseline)] : []),
        el("div", { class: "kpis" }, kpis.map(([label, value], i) => el("div", { class: "kpi" }, el("span", {}, label), el("b", {}, value), deltas[i]))),
        this.headingRow(latest),
        ...(latest ? latest.results.map((r) => resultCard(r, diff && diff.scenarios[r.id])) : scenarios.map(definitionCard)));
    },
    setControls(disabled) {
$("eval-run").disabled = $("eval-effort").disabled = $("eval-model").disabled = disabled;
      if (disabled) $("eval-compare").disabled = true;
      else this.renderCompare();
    },
    progress(pct, fade = false) {
      const bar = $("eval-progress");
      clearTimeout(this.fadeTimer);
      if (pct === null) { bar.hidden = true; bar.classList.remove("done"); return; }
      bar.hidden = false;
      bar.classList.toggle("done", fade);
      $("eval-progress-fill").style.width = pct + "%";
      if (fade) this.fadeTimer = setTimeout(() => { bar.hidden = true; bar.classList.remove("done"); }, 600);
    },
    renderLive() {
      const L = this.live;
      const done = L.order.map((id) => L.states[id].result).filter(Boolean);
      const input = done.reduce((n, r) => n + r.input_tokens, 0);
      const cached = done.reduce((n, r) => n + r.cached_tokens, 0);
      const turns = done.reduce((n, r) => n + r.turns.length, 0);
      const latency = done.reduce((n, r) => n + r.latency_ms, 0);
      const kpis = [
        ["Pass Rate", done.filter((r) => r.passed).length + " / " + done.length],
        ["Avg Latency", turns ? seconds(latency / turns) : "--"],
        ["Cache Hit", input ? (100 * cached / input).toFixed(1) + "%" : "--"],
        ["Suite Cost", "$" + done.reduce((n, r) => n + r.cost_usd, 0).toFixed(4)],
      ];
      $("evals").replaceChildren(
        el("div", { class: "kpis" }, kpis.map(([label, value]) => el("div", { class: "kpi" }, el("span", {}, label), el("b", {}, value)))),
        this.headingRow(this.data && this.data.latest),
        ...L.scenarios.map((s) => liveCard(s, L.states[s.id])));
    },
    finish(error) {
      if (!this.running) return;
      this.running = false;
      if (this.source) this.source.close();
      this.source = null;
      $("eval-run").textContent = "Run Evals";
      this.live = null;
      if (error) {
        this.progress(null);
        this.render();
        this.status(error, "error");
      } else {
        this.render();
        this.status("");
        this.progress(100, true);
      }
      this.setControls(false);
    },
    run() {
      if (this.running) return;
      this.running = true;
      this.completed = false;
      this.setControls(true);
      $("eval-run").textContent = "Running...";
      const total = this.data ? this.data.scenarios.length : 8;
      this.status("Running 0/" + total + "...");
      this.progress(2);
      // Show pending cards right away, before the server's start event arrives.
      const defs = this.data ? this.data.scenarios : [];
      this.live = { scenarios: defs, order: defs.map((s) => s.id), states: Object.fromEntries(defs.map((s) => [s.id, { status: "pending" }])) };
      if (defs.length) this.renderLive();

      const query = "reasoning_effort=" + encodeURIComponent($("eval-effort").value) +
        ($("eval-model").value ? "&model=" + encodeURIComponent($("eval-model").value) : "");
      const source = new EventSource("/api/evals/run/stream?" + query);
      this.source = source;
      const on = (type, fn) => source.addEventListener(type, (e) => fn(JSON.parse(e.data)));
      on("start", (ev) => {
        this.live = {
          scenarios: ev.scenarios,
          order: ev.scenarios.map((s) => s.id),
          states: Object.fromEntries(ev.scenarios.map((s) => [s.id, { status: "pending" }])),
        };
        this.total = ev.total;
        this.doneCount = 0;
        this.progress(2);
        this.status("Running 0/" + ev.total + "...");
        this.renderLive();
      });
      on("scenario_start", (ev) => {
        Object.assign(this.live.states[ev.id], { status: "running", message: "Starting..." });
        this.renderLive();
      });
      on("scenario_step", (ev) => {
        this.live.states[ev.id].message = ev.message;
        this.renderLive();
      });
      on("scenario_done", (ev) => {
        this.live.states[ev.result.id] = { status: "done", result: ev.result };
        this.doneCount = ev.index;
        this.progress((ev.index / ev.total) * 100);
        this.status("Running " + ev.index + "/" + ev.total + "...");
        this.renderLive();
      });
      on("complete", (ev) => {
        this.completed = true;
        this.data.latest = ev.run;
        this.data.history = ev.history || this.history();
        this.finish(null);
      });
      on("error", (e) => {
        if (this.completed) return;
        // A named "error" event from the server carries data; a dropped connection does not.
        const message = e.data ? JSON.parse(e.data).error : "Lost connection to the server before the run finished.";
        this.finish(message || "Eval run failed.");
      });
    },
  };

  for (const t of document.querySelectorAll(".tab")) t.addEventListener("click", () => showTab(t.dataset.tab));
  $("policy-select").addEventListener("change", (e) => policies.pick(e.target.value));
  $("policy-save").addEventListener("click", () => policies.save());
  $("eval-run").addEventListener("click", () => evals.requestRun());
  $("eval-model").addEventListener("change", () => { evals.hideConfirm(); evals.syncEfforts(); });
  $("eval-effort").addEventListener("change", () => evals.hideConfirm());
  $("eval-compare").addEventListener("change", (e) => { evals.baselineKey = e.target.value; evals.render(); });
  $("refresh").addEventListener("click", () => { signature = ""; refresh(); });
  showTab("trace");
  refresh();
  setInterval(refresh, POLL_MS);
})();
