(function () {
  "use strict";

  const statusPill = document.getElementById("status-pill");
  const statusText = document.getElementById("status-text");
  const messagesEl = document.getElementById("messages");
  const emptyStateEl = document.getElementById("empty-state");
  const form = document.getElementById("composer-form");
  const input = document.getElementById("prompt-input");
  const sendBtn = document.getElementById("send-btn");
  const clearBtn = document.getElementById("clear-btn");
  const genIndicator = document.getElementById("gen-indicator");
  const liveBitCounter = document.getElementById("live-bit-counter");

  const settingsBtn = document.getElementById("settings-btn");
  const settingsPopover = document.getElementById("settings-popover");
  const modeSelect = document.getElementById("mode-select");
  const tempRange = document.getElementById("temp-range");
  const tempVal = document.getElementById("temp-val");
  const maxBytesInput = document.getElementById("max-bytes-input");

  let isGenerating = false;

  function formatParams(n) {
    if (!n) return "0";
    if (n >= 1000) return `${Math.round(n / 1000)}k`;
    return String(n);
  }

  async function refreshStatus() {
    try {
      const resp = await fetch("/api/status");
      const data = await resp.json();
      statusPill.classList.remove("status-loading", "status-ready", "status-empty");
      if (data.loaded) {
        statusPill.classList.add("status-ready");
        statusText.textContent = `Model ready · ${formatParams(data.params)} params`;
      } else {
        statusPill.classList.add("status-empty");
        statusText.textContent = "No trained model — run train.ps1";
      }
    } catch (_err) {
      statusPill.classList.remove("status-loading", "status-ready");
      statusPill.classList.add("status-empty");
      statusText.textContent = "Server unreachable";
    }
  }

  function autoResize() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
  }

  function setBusy(busy) {
    isGenerating = busy;
    input.disabled = busy;
    sendBtn.disabled = busy;
    genIndicator.hidden = !busy;
    if (busy) {
      liveBitCounter.textContent = "0 bits";
    }
  }

  function appendUserBubble(text) {
    emptyStateEl.hidden = true;
    const row = document.createElement("div");
    row.className = "msg-row msg-user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    messagesEl.appendChild(row);
    row.scrollIntoView({ behavior: "smooth", block: "end" });
  }

  function createBotContainer() {
    const row = document.createElement("div");
    row.className = "msg-row msg-bot";

    const label = document.createElement("div");
    label.className = "bubble-label";
    label.textContent = "ThinkGBT";

    const bubble = document.createElement("div");
    bubble.className = "bubble";

    row.appendChild(label);
    row.appendChild(bubble);
    messagesEl.appendChild(row);
    return { row, bubble };
  }

  function makeCopyButton(getText) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "copy-btn";
    btn.textContent = "Copy";
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(getText());
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = "Copy";
        }, 1200);
      } catch (_err) {
        btn.textContent = "Failed";
      }
    });
    return btn;
  }

  function renderGeneratedBits(container, bitsStr, stoppedBy) {
    container.textContent = "";
    const parts = bitsStr ? bitsStr.split(" ") : [];
    // <END> is 5 ASCII bytes = 40 bits = 5 space-separated byte groups at the tail.
    if (stoppedBy === "end_marker" && parts.length >= 5) {
      const body = parts.slice(0, parts.length - 5).join(" ");
      const tail = parts.slice(parts.length - 5).join(" ");
      if (body) {
        container.appendChild(document.createTextNode(`${body} `));
      }
      const span = document.createElement("span");
      span.className = "end-bits";
      span.title = "<END> marker (40 bits)";
      span.textContent = tail;
      container.appendChild(span);
    } else {
      container.textContent = bitsStr;
    }
  }

  function buildInspector(meta, done) {
    const details = document.createElement("details");
    details.className = "inspector";

    const summary = document.createElement("summary");
    summary.textContent = `Binary inspector (${meta.n_input_bits} in · ${done.n_generated_bits} out bits)`;
    details.appendChild(summary);

    const grid = document.createElement("div");
    grid.className = "inspector-grid";

    function addBlock(title, content, copyable) {
      const item = document.createElement("div");
      item.className = "insp-item";
      const head = document.createElement("div");
      head.className = "insp-head";
      const span = document.createElement("span");
      span.textContent = title;
      head.appendChild(span);
      if (copyable) {
        head.appendChild(makeCopyButton(() => content));
      }
      const val = document.createElement("div");
      val.className = "insp-val";
      val.textContent = content;
      item.appendChild(head);
      item.appendChild(val);
      grid.appendChild(item);
      return val;
    }

    addBlock("Original prompt", meta.prompt, false);
    const visibleSerial = meta.serialized_prompt
      .replace(/ /g, "·")
      .replace(/\n/g, "\\n");
    addBlock("Fitted + serialized prompt (36 bytes fixed offset)", `${meta.fitted_prompt}  |  ${visibleSerial}`, false);

    const decBytes = meta.prompt_utf8_bytes.join(" ");
    const hexBytes = meta.prompt_utf8_bytes
      .map((b) => b.toString(16).toUpperCase().padStart(2, "0"))
      .join(" ");
    addBlock("Prompt UTF-8 bytes (dec / hex)", `dec: ${decBytes}\nhex: ${hexBytes}`, false);

    addBlock(`Prompt bits (${meta.n_input_bits} bits)`, meta.prompt_bits, true);

    const genVal = addBlock(`Generated bits (${done.n_generated_bits} bits)`, done.generated_bits, true);
    renderGeneratedBits(genVal, done.generated_bits, done.stopped_by);

    addBlock("Decoded text", done.response, false);

    const stats = document.createElement("div");
    stats.className = "insp-stats";
    const statItems = [
      ["UTF-8 valid", done.utf8_valid ? "✓" : "✗"],
      ["Stop reason", done.stopped_by],
      ["Time", `${done.duration_ms} ms`],
      ["Speed", `${done.bits_per_second} bits/s`],
      ["Model", done.model],
    ];
    for (const [k, v] of statItems) {
      const s = document.createElement("span");
      const strong = document.createElement("strong");
      strong.textContent = `${k}: `;
      s.appendChild(strong);
      s.appendChild(document.createTextNode(String(v)));
      stats.appendChild(s);
    }
    grid.appendChild(stats);

    details.appendChild(grid);
    return details;
  }

  async function sendPrompt(prompt) {
    if (!prompt.trim() || isGenerating) return;

    appendUserBubble(prompt);
    input.value = "";
    autoResize();

    const { row, bubble } = createBotContainer();
    setBusy(true);

    let metaData = null;
    let doneData = null;
    let byteCount = 0;

    try {
      const payload = {
        prompt,
        mode: modeSelect.value,
        temperature: parseFloat(tempRange.value),
        max_new_bytes: parseInt(maxBytesInput.value, 10) || 100,
      };

      const resp = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try {
          const errJson = await resp.json();
          if (errJson.error) msg = errJson.error;
        } catch (_e) {
          // keep status
        }
        bubble.classList.add("bubble-error");
        bubble.textContent = msg;
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          if (!block.trim()) continue;
          let evName = "message";
          const dataLines = [];
          for (const line of block.split(/\r?\n/)) {
            if (line.startsWith("event:")) {
              evName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataLines.push(line.slice(5).trim());
            }
          }
          if (!dataLines.length) continue;
          const evData = JSON.parse(dataLines.join("\n"));

          if (evName === "meta") {
            metaData = evData;
          } else if (evName === "byte") {
            byteCount += 1;
            liveBitCounter.textContent = `${byteCount * 8} bits`;
            if (evData.text_delta) {
              bubble.textContent += evData.text_delta;
              row.scrollIntoView({ behavior: "auto", block: "end" });
            }
          } else if (evName === "done") {
            doneData = evData;
            bubble.textContent = evData.response;
            liveBitCounter.textContent = `${evData.n_generated_bits} bits`;
          } else if (evName === "error") {
            bubble.classList.add("bubble-error");
            bubble.textContent = evData.message || "Generation failed";
          }
        }
      }

      if (metaData && doneData) {
        row.appendChild(buildInspector(metaData, doneData));
        row.scrollIntoView({ behavior: "smooth", block: "end" });
      }
    } catch (err) {
      bubble.classList.add("bubble-error");
      bubble.textContent = `Request failed: ${err.message || err}`;
    } finally {
      setBusy(false);
      input.focus();
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    sendPrompt(input.value);
  });

  input.addEventListener("input", autoResize);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt(input.value);
    }
  });

  clearBtn.addEventListener("click", () => {
    if (isGenerating) return;
    messagesEl.textContent = "";
    emptyStateEl.hidden = false;
    input.focus();
  });

  document.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (isGenerating) return;
      input.value = chip.dataset.prompt || "";
      autoResize();
      input.focus();
    });
  });

  settingsBtn.addEventListener("click", () => {
    const open = settingsPopover.hidden;
    settingsPopover.hidden = !open;
    settingsBtn.setAttribute("aria-expanded", String(open));
  });

  document.addEventListener("click", (e) => {
    if (!settingsPopover.hidden && !settingsPopover.contains(e.target) && !settingsBtn.contains(e.target)) {
      settingsPopover.hidden = true;
      settingsBtn.setAttribute("aria-expanded", "false");
    }
  });

  modeSelect.addEventListener("change", () => {
    tempRange.disabled = modeSelect.value !== "temperature";
  });

  tempRange.addEventListener("input", () => {
    tempVal.textContent = Number(tempRange.value).toFixed(1);
  });

  refreshStatus();
})();
