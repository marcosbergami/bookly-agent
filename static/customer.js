/* Customer view: chat, persona selector, My Orders drawer. */
(function () {
  const { el, api, renderMarkdown, cost, seconds, pill, orderCard, ticketCard } = window.Bookly;
  const $ = (id) => document.getElementById(id);

  const CHIPS = {
    "CUST-1001": [
      ["Where is my package?", "Where is my package?"],
      ["Return my delivered book", "I'd like to return the book from my delivered order."],
    ],
    "CUST-1002": [
      ["I want to return my order", "I want to return my order."],
      ["Where is my order?", "Where is my order?"],
    ],
    "CUST-1003": [
      ["Return signed collector edition", "I'd like to return the signed collector edition of The Name of the Wind from order ORD-3002."],
      ["Return hardcover from ORD-3002", "I'd like to return The Wise Man's Fear from order ORD-3002."],
      ["Return 45-day-old order", "I want to return my order ORD-3001."],
    ],
    guest: [
      ["Look up ORD-2001", "Can you look up order ORD-2001 for me?"],
      ["Check my order without ID", "Where is my order? I don't have my order number."],
    ],
    other: [
      ["Where is my order?", "Where is my order?"],
      ["I want to return an item", "I want to return an item from my most recent order."],
    ],
  };

  let S = null;        // last session state from the server
  let busy = false;
  let pending = null;  // user message awaiting a reply
  let notice = null;   // last error to show in the thread

  function activeId() { return S && S.customer ? S.customer.customer_id : null; }

  function setBusy(value) {
    busy = value;
    for (const node of document.querySelectorAll(".persona, .chip, #send, #generate, #reset")) node.disabled = value;
    $("input").disabled = value;
  }

  function apply(data) {
    if (data && data.ok) { S = data; notice = null; return true; }
    notice = (data && data.error) || "Something went wrong.";
    return false;
  }

  function renderPersonas() {
    const buttons = S.customers.map((c) =>
      el("button", { class: "persona" + (activeId() === c.customer_id ? " active" : ""), onclick: () => switchTo(c.customer_id) }, c.name));
    buttons.push(el("button", { class: "persona" + (activeId() === null ? " active" : ""), onclick: () => switchTo(null) }, "Continue as Guest"));
    $("personas").replaceChildren(...buttons);
  }

  function renderChips() {
    const key = activeId() === null ? "guest" : CHIPS[activeId()] ? activeId() : "other";
    $("chips").replaceChildren(...CHIPS[key].map(([label, text]) => el("button", { class: "chip", onclick: () => send(text) }, label)));
  }

  function assistantMeta(trace) {
    if (!trace) return null;
    const tools = trace.tool_calls.length;
    const guarded = trace.tool_calls.some((c) => c.guardrail_triggered);
    return el("div", { class: "meta" },
      seconds(trace.latency_ms), "\u00b7", cost(trace.usage.estimated_cost_usd), "\u00b7", tools + (tools === 1 ? " tool" : " tools"),
      guarded && pill("Guardrail", "amber"),
      trace.escalated && pill("Escalated", "red"));
  }

  function renderMessages() {
    const traces = Object.fromEntries(S.traces.map((t) => [t.turn_id, t]));
    const nodes = S.messages.map((m) =>
      m.role === "user"
        ? el("div", { class: "msg user" }, el("div", { class: "bubble" }, m.content))
        : el("div", { class: "msg assistant" }, Object.assign(el("div", { class: "bubble" }), { innerHTML: renderMarkdown(m.content) }), assistantMeta(traces[m.turn_id])));
    if (pending) {
      nodes.push(el("div", { class: "msg user" }, el("div", { class: "bubble" }, pending)));
      nodes.push(el("div", { class: "msg assistant" }, el("div", { class: "bubble typing", "aria-label": "Bookly is typing" }, el("i"), el("i"), el("i"))));
    }
    if (notice) nodes.push(el("div", { class: "msg notice" }, el("div", { class: "bubble" }, notice)));
    if (!nodes.length) {
      const who = S.customer ? "Hi " + S.customer.name.split(" ")[0] + "." : "Welcome to Bookly.";
      const hint = S.customer ? "Ask about your orders, returns, or shipping." : "You are not signed in. I can look up an order with its number and checkout email.";
      nodes.push(el("div", { class: "empty" }, el("h2", {}, who), el("div", {}, hint)));
    }
    $("thread").replaceChildren(...nodes);
    const box = $("messages");
    box.scrollTop = box.scrollHeight;
  }

  function renderOrders() {
    $("orders-count").textContent = S.customer ? S.orders.length : "";
    const body = [];
    if (!S.customer) {
      body.push(el("div", { class: "card note" }, "Orders are hidden until you are verified. As a guest, ask the assistant to look up an order with its number and checkout email."));
    } else {
      body.push(el("h3", {}, "My Orders"), ...(S.orders.length ? S.orders.map(orderCard) : [el("div", { class: "note" }, "No orders yet.")]));
      if (S.tickets.length) body.push(el("h3", { style: "margin-top:18px" }, "Support Tickets"), ...S.tickets.map(ticketCard));
    }
    $("drawer").replaceChildren(...body);
  }

  function render() {
    renderPersonas(); renderChips(); renderMessages(); renderOrders();
    setBusy(busy);
  }

  async function run(promise) {
    setBusy(true);
    const data = await promise;
    apply(data);
    pending = null;
    setBusy(false);
    if (S) render();
  }

  async function send(text) {
    text = (text || "").trim();
    if (!text || busy) return;
    $("input").value = "";
    autosize();
    pending = text;
    notice = null;
    setBusy(true);
    renderMessages();
    const data = await api("/api/chat", "POST", { message: text });
    pending = null;
    apply(data);
    setBusy(false);
    render();
    $("input").focus();
  }

  const switchTo = (id) => !busy && id !== activeId() && run(api("/api/switch", "POST", { customer_id: id }));

  function autosize() {
    const box = $("input");
    box.style.height = "auto";
    box.style.height = Math.min(box.scrollHeight, 140) + "px";
  }

  async function generate() {
    const button = $("generate");
    button.textContent = "Generating...";
    await run(api("/api/customers/generate", "POST"));
    button.textContent = "+ Generate Customer";
    setBusy(false);
  }

  function init() {
    $("form").addEventListener("submit", (e) => { e.preventDefault(); send($("input").value); });
    $("input").addEventListener("input", autosize);
    $("input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send($("input").value); }
    });
    $("generate").addEventListener("click", generate);
    $("reset").addEventListener("click", () => run(api("/api/reset", "POST", { reset_store: true })));
    $("toggle-orders").addEventListener("click", () => $("drawer").classList.toggle("closed"));
    if (window.innerWidth < 900) $("drawer").classList.add("closed");
    api("/api/session").then((data) => {
      if (apply(data)) render();
      else $("thread").replaceChildren(el("div", { class: "msg notice" }, el("div", { class: "bubble" }, notice)));
    });
  }

  init();
})();
