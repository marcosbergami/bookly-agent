/* Shared helpers for the customer view and the admin console. No dependencies. */
(function () {
  const esc = (s) =>
    String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

  /** el("div", {class: "x", onclick: fn}, "text", childNode) -- text is always set as text, never HTML. */
  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value == null || value === false) continue;
      if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else if (key === "class") node.className = value;
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child == null || child === false) continue;
      node.append(child.nodeType ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  /** Fetch JSON. Never throws: failures come back as {ok: false, error}. */
  async function api(path, method = "GET", body) {
    try {
      const res = await fetch(path, {
        method,
        headers: body === undefined ? {} : { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok && data.ok !== false) return { ok: false, error: "Request failed (HTTP " + res.status + ")." };
      return data;
    } catch (e) {
      return { ok: false, code: "network", error: "Cannot reach the server. Is it still running?" };
    }
  }

  /** Tiny Markdown subset: **bold**, *italic*, `code`, "- " / "1. " lists, headings, line breaks. HTML-escaped first. */
  function renderMarkdown(src) {
    const inline = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*(?![\s*])([^*\n]*?[^\s*])\*(?!\*)/g, "$1<em>$2</em>");
    const out = [];
    let list = null;
    let para = [];
    const flushPara = () => { if (para.length) out.push("<p>" + para.map(inline).join("<br>") + "</p>"); para = []; };
    const flushList = () => { if (list) out.push("<" + list.tag + ">" + list.items.map((i) => "<li>" + inline(i) + "</li>").join("") + "</" + list.tag + ">"); list = null; };
    for (const line of String(src).replace(/\r\n?/g, "\n").split("\n")) {
      const bullet = line.match(/^\s*[-*\u2022]\s+(.*)/);
      const number = line.match(/^\s*\d+[.)]\s+(.*)/);
      const heading = line.match(/^#{1,4}\s+(.*)/);
      if (bullet || number) {
        flushPara();
        const tag = bullet ? "ul" : "ol";
        if (!list || list.tag !== tag) { flushList(); list = { tag, items: [] }; }
        list.items.push((bullet || number)[1]);
      } else if (!line.trim()) { flushPara(); flushList(); }
      else if (heading) { flushPara(); flushList(); out.push("<p><strong>" + inline(heading[1]) + "</strong></p>"); }
      else { flushList(); para.push(line); }
    }
    flushPara(); flushList();
    return out.join("");
  }

  const money = (n) => "$" + Number(n || 0).toFixed(2);
  const cost = (n) => (n < 0.01 ? "$" + Number(n || 0).toFixed(5) : "$" + Number(n).toFixed(4));
  const seconds = (ms) => (ms == null ? "-" : (ms / 1000).toFixed(1) + "s");
  const title = (s) => String(s || "").replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
  function shortDate(iso) {
    if (!iso) return "";
    const [y, m, d] = iso.split("-").map(Number);
    return new Date(y, m - 1, d).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
  }
  const pill = (text, kind = "") => el("span", { class: "pill " + kind }, text);

  function statusPill(status) {
    const kind = { delivered: "green", shipped: "dark", returned: "", partially_returned: "amber", cancelled: "red" }[status] || "";
    return pill(title(status), kind);
  }

  /** Order cards, shared by the customer drawer. Final Sale / Returned pills come from the live store. */
  function orderCard(order) {
    const items = order.items.map((it) =>
      el("li", {},
        el("div", { class: "grow" },
          el("div", { class: "title" }, it.title),
          el("div", { class: "sub" }, [it.author, title(it.format), "Qty " + it.quantity, it.item_id].filter(Boolean).join(" \u00b7 ")),
          el("div", { class: "pills" }, it.is_final_sale && pill("Final Sale", "amber"), it.returned && pill("Returned", "green"))),
        el("div", { class: "price" }, money(it.unit_price * it.quantity))));
    const tracking = order.tracking_number ? order.carrier + " " + order.tracking_number : null;
    const eta = order.status === "shipped" && order.estimated_delivery ? "Arrives " + shortDate(order.estimated_delivery) : null;
    const delivered = order.delivered_at ? "Delivered " + shortDate(order.delivered_at) : null;
    return el("div", { class: "card" },
      el("div", { class: "card-head" }, el("b", {}, order.order_id), statusPill(order.status), el("span", { style: "margin-left:auto" }, money(order.total))),
      el("div", { class: "card-sub" }, ["Placed " + shortDate(order.placed_at), delivered || eta, tracking].filter(Boolean).join(" \u00b7 ")),
      el("ul", { class: "items" }, items));
  }

  function ticketCard(t) {
    return el("div", { class: "card" },
      el("div", { class: "card-head" }, el("b", {}, t.ticket_id), pill(title(t.priority), t.priority === "urgent" || t.priority === "high" ? "red" : ""), pill(title(t.status), "amber")),
      el("div", { class: "card-sub" }, [t.customer_id || "Guest", t.order_id].filter(Boolean).join(" \u00b7 ")),
      el("div", { style: "margin-top:6px" }, t.summary));
  }

  window.Bookly = { el, api, renderMarkdown, cost, seconds, title, pill, orderCard, ticketCard };
})();
