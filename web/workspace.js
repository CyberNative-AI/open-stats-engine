const get = id => document.getElementById(id);
const editor = get("dofile");
const picker = get("dataset");
const drop = get("drop");
const example = get("example");
const runButton = get("run");
const stopButton = get("stop");
const log = get("log");
const logDownload = get("download-log");
const logHint = get("log-hint");
const plots = get("plots");
const downloads = get("downloads");
const pdfExportNote = get("pdf-export-note");
const runAnnouncement = get("run-announcement");
const startupStage = get("startup-stage");
const startupElapsed = get("startup-elapsed");
const synthetic = editor.defaultValue;
const startupLimitMs = 120_000;
const startupStages = {
  runtime: "Step 1 of 3 · Loading the Python runtime",
  packages: "Step 2 of 3 · Loading NumPy and SciPy",
  engine: "Step 3 of 3 · Starting the stats engine",
};

const examples = {
  figure: {
    file: "figure-a1.do",
    note: "Qing Li’s Figure A1 measures firms’ distance from city borders. The original do-file exports PDF, and the log shows the summary.",
  },
  baseline: {
    file: "table-2.do",
    note: "Qing Li’s baseline regressions. Run it to see how far the engine gets and the command where it stops.",
  },
};

let worker;
let ready = false;
let running = false;
let loadingExample = false;
let activeExample = "histogram";
let selection = 0;
let timer;
let startupClock;
let announcementTimer;
let outputUrls = [];
const attachments = new Map();
let pending = null;
let shown = null;

// Attached files are compared by content, not by name, size or date: two different files can share all three.
const fileHashes = new WeakMap();
let unreadable = 0;

async function hashBytes(buffer) {
  const sum = new Uint8Array(await crypto.subtle.digest("SHA-256", buffer));
  return Array.from(sum, byte => byte.toString(16).padStart(2, "0")).join("");
}

async function learnHash(file) {
  try {
    fileHashes.set(file, await hashBytes(await file.arrayBuffer()));
  } catch {
    // An unreadable file never matches, so the output stays marked as earlier.
    fileHashes.set(file, `unreadable-${unreadable++}`);
  }
  markStale();
}

// Attached files by name, in name order, so the order they were chosen in never matters. A hash of undefined is not read yet.
function attachedNow() {
  return [...attachments].map(([name, file]) => [name, fileHashes.get(file)]).sort((a, b) => (a[0] < b[0] ? -1 : 1));
}

// What the engine is given: do-file text, example kind, attached files by name and content.
function currentInputs() {
  return { dofile: editor.value, author: Boolean(examples[activeExample]), files: attachedNow() };
}

// "same", "changed", or "checking" while a file the comparison needs has not been read yet.
function compareFiles(before, now) {
  if (before.length !== now.length || before.some(([name], index) => name !== now[index][0])) return "changed";
  let checking = false;
  for (const [index, [, hash]] of before.entries()) {
    const other = now[index][1];
    if (other === undefined) checking = true;
    else if (other !== hash) return "changed";
  }
  return checking ? "checking" : "same";
}

// The output stays on screen, but it says so when the inputs beside it are no longer the ones that made it.
function markStale() {
  if (!shown || !worker) return;
  const now = currentInputs();
  const changed = [];
  if (now.dofile !== shown.inputs.dofile || now.author !== shown.inputs.author) changed.push("do-file");
  const files = compareFiles(shown.inputs.files, now.files);
  if (files === "changed") changed.push("attached files");
  const checking = files === "checking" && !changed.length;
  const figures = [...plots.querySelectorAll("figure")];
  for (const figure of figures) {
    const label = figure.querySelector(".previous");
    const download = figure.querySelector("figcaption a");
    const note = figure.querySelector(".plot-note");
    label.hidden = !changed.length;
    for (const link of figure.querySelectorAll("a")) {
      const description = [changed.length && label.id, link === download && note?.id].filter(Boolean).join(" ");
      if (description) link.setAttribute("aria-describedby", description);
      else link.removeAttribute("aria-describedby");
    }
  }
  if (!changed.length && !checking) {
    tell(...shown.state);
    return;
  }
  const [title, note] = checking
    ? ["Checking attached files", "The attached files are being compared with the ones this run used. The results below stay as they were."]
    : ["Showing the previous run",
      `The ${changed.join(" and ")} changed after this run started, so the results below come from the earlier version. ` +
      "Run the do-file again to update them."];
  if (shown.state[0] === "success") {
    tell(checking ? "checking" : "stale", title, note);
  } else {
    tell(...shown.state);
    get("state-previous").textContent = `${title}. ${note}`;
    get("state-previous").hidden = false;
  }
}

function settle(inputs, ...state) {
  shown = { inputs, state };
  tell(...state);
  markStale();
}

function refreshRunButton() {
  runButton.hidden = running;
  stopButton.hidden = !running;
  runButton.disabled = !ready || loadingExample || !editor.value.trim();
  runButton.textContent = !ready && worker ? "Loading engine…" : "Run do-file";
  get("startup-note").hidden = ready || !worker;
}

function tell(state, title, detail = "") {
  const runState = get("run-state");
  runState.dataset.state = state;
  runState.hidden = !title;
  get("state-title").textContent = title;
  get("state-detail").textContent = detail;
  get("state-previous").hidden = true;

  clearTimeout(announcementTimer);
  if (state === "running" || !title) runAnnouncement.textContent = "";
  if (!title) return;
  const pdfLimit = state === "success" && !pdfExportNote.hidden
    ? pdfExportNote.querySelector("strong").textContent.trim()
    : "";
  const message = [`${title}.`, detail, pdfLimit].filter(Boolean).join(" ");
  // Let the results and restored button focus reach the reader before the live update.
  announcementTimer = setTimeout(() => {
    if (runAnnouncement.textContent !== message) runAnnouncement.textContent = message;
  }, 150);
}

function clearOutput() {
  shown = null;
  pdfExportNote.hidden = true;
  for (const url of outputUrls) URL.revokeObjectURL(url);
  outputUrls = [];
  plots.replaceChildren();
  plots.hidden = true;
  downloads.replaceChildren();
  downloads.hidden = true;
  logDownload.hidden = true;
  logDownload.removeAttribute("href");
  logDownload.removeAttribute("download");
  log.textContent = "";
  log.hidden = true;
  logHint.hidden = true;
  get("view-log").hidden = true;
  get("timing").hidden = true;
}

function closeWorker() {
  clearTimeout(timer);
  clearInterval(startupClock);
  worker?.terminate();
  worker = null;
  ready = false;
  running = false;
  refreshRunButton();
}

function startupError(message, detail = "Try starting it again.") {
  console.error(message);
  closeWorker();
  tell("crash", "The browser engine couldn’t start", detail);
  get("retry").hidden = false;
}

function start() {
  get("retry").hidden = true;
  tell("loading", "");
  showStartupStage("runtime");
  startupElapsed.textContent = "0 s elapsed";
  const startedAt = performance.now();
  let current;
  try {
    current = new Worker("worker.js");
  } catch (error) {
    startupError(error.message);
    return;
  }
  worker = current;
  refreshRunButton();
  current.onmessage = event => {
    if (current === worker) showMessage(event.data, current);
  };
  current.onerror = event => {
    if (current === worker) startupError(event.message);
  };
  // The page clock stays responsive while the worker downloads or initializes Python.
  startupClock = setInterval(() => {
    const seconds = Math.floor((performance.now() - startedAt) / 1000);
    startupElapsed.textContent = `${seconds} s elapsed`;
  }, 1000);
  timer = setTimeout(() => {
    startupError("Engine startup exceeded two minutes.",
      "The engine took more than two minutes to load. Check your connection, then select Retry. Your do-file and attached files stay here; reloading the page clears them.");
    const retry = get("retry");
    const state = get("run-state");
    retry.focus({ preventScroll: true });
    if (state.getBoundingClientRect().top < 0 || retry.getBoundingClientRect().bottom > innerHeight) {
      state.scrollIntoView({ block: "center", behavior: "instant" });
    }
  }, startupLimitMs);
}

function showStartupStage(stage) {
  const label = startupStages[stage];
  if (startupStage.textContent !== label) startupStage.textContent = label;
}

function updateLogHint() {
  logHint.hidden = log.hidden || log.scrollWidth <= log.clientWidth;
  if (logHint.hidden) log.removeAttribute("aria-describedby");
  else log.setAttribute("aria-describedby", logHint.id);
}

async function showMessage(message, current) {
  if (message.type === "startup-stage") {
    showStartupStage(message.stage);
    return;
  }
  if (message.type === "ready") {
    clearTimeout(timer);
    clearInterval(startupClock);
    ready = true;
    tell("ready", "Ready to run", "Run the example or paste your own do-file.");
    refreshRunButton();
    performance.mark("engine-ready");
    return;
  }
  if (message.type === "startup-error") {
    startupError(message.message);
    return;
  }
  if (message.type === "result") {
    log.textContent = message.log;
    log.hidden = false;
    updateLogHint();
    const status = message.log.trimEnd().split("\n").at(-1)?.match(/^\*\* ose: (unsupported|error|crash): (.*)$/);
    if (message.code === 0) {
      await showPlots(message.graphs, pending);
      if (current !== worker) return;
      showDownloads(message.csvs);
      pdfExportNote.hidden = message.writtenPdfs.length === 0;
      settle(pending.inputs, "success", "Run complete");
    } else if (status?.[1] === "unsupported") {
      settle(pending.inputs, "unsupported", `This engine doesn’t support ${status[2]} yet`,
        "The run stopped here. The log shows what ran before the stop. Try the 100 observations example for a complete run.");
    } else {
      const state = status?.[1] || "crash";
      const title = state === "error" ? "The do-file stopped with an error" : "The engine hit an internal error";
      settle(pending.inputs, state, title, status?.[2]);
    }
    log.scrollTop = message.code === 0 ? 0 : log.scrollHeight;
    log.scrollLeft = 0;
    showLogDownload(message.log, pending.exampleFile);
    get("view-log").hidden = false;
    const timing = get("timing");
    timing.textContent = `${Math.round(message.engineMs)} ms compute`;
    timing.hidden = false;
  } else if (message.type === "data-error") {
    tell("error", "The example data couldn’t be read",
      "Try again or load 100 observations, which needs no data file.");
  } else {
    console.error(message.message);
    tell("crash", "The engine hit an internal error", "Try running the do-file again.");
  }
  running = false;
  refreshRunButton();
  if (document.activeElement === document.body || document.activeElement === stopButton) {
    runButton.focus({ preventScroll: true });
  }
  performance.mark("run-rendered");
}

const graphHeader = new TextDecoder();

function exportFormat(bytes) {
  // The do-file can use as() to write a different format from the filename suffix.
  const prefix = graphHeader.decode(bytes.subarray(0, 12));
  if (prefix.startsWith("<svg ")) return { label: "SVG", mime: "image/svg+xml", preview: true };
  if (bytes[0] === 0x89 && prefix.slice(1).startsWith("PNG\r\n\x1a\n")) {
    return { label: "PNG", mime: "image/png", preview: true };
  }
  if (prefix.startsWith("%!PS-Adobe")) return { label: "EPS", mime: "application/octet-stream", preview: false };
  return null;
}

async function showPlots(graphs, run) {
  const images = [];
  for (const [name, bytes] of graphs) {
    const format = exportFormat(bytes);
    if (!format) continue;
    const url = URL.createObjectURL(new Blob([bytes], { type: format.mime }));
    outputUrls.push(url);
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    // The text alternative describes the fixed example's output only, so it goes with the completed run's own script.
    const builtIn = format.label === "SVG" && name === "x.svg" && run.inputs.dofile === synthetic;
    const filename = document.createElement("span");
    filename.textContent = name;
    const previous = document.createElement("span");
    previous.className = "previous";
    previous.id = `previous-${plots.children.length}`;
    const dot = document.createElement("span");
    dot.setAttribute("aria-hidden", "true");
    dot.textContent = " · ";
    previous.append(dot, "previous run");
    previous.hidden = true;
    const heading = document.createElement("span");
    heading.className = "caption-name";
    heading.append(filename, previous);
    const download = document.createElement("a");
    download.href = url;
    download.download = name.split("/").at(-1);
    download.textContent = `Download ${format.label}`;
    download.setAttribute("aria-label", `Download ${format.label}: ${name}`);
    caption.append(heading, download);
    figure.append(caption);

    const suffix = download.download.match(/\.[^.]+$/)?.[0];
    const expectedSuffix = `.${format.label.toLowerCase()}`;
    const notes = [];
    if (suffix && suffix.toLowerCase() !== expectedSuffix) {
      notes.push(`This ${suffix} file contains ${format.label} data. ` +
        `If an app can’t open it, change the extension to ${expectedSuffix}.`);
    }
    if (!format.preview) notes.push("Open the downloaded file in a PostScript viewer.");
    if (notes.length) {
      const note = document.createElement("p");
      note.className = "plot-note";
      note.id = `plot-note-${plots.children.length}`;
      note.textContent = notes.join(" ");
      figure.append(note);
    }

    if (format.preview) {
      const img = document.createElement("img");
      img.alt = builtIn
        ? "Frequency histogram of x for the 100 observations in the example. Read the text alternative for every bin and count."
        : `Graph exported as ${name}.`;
      img.src = url;
      figure.append(img);
      images.push(img.decode());
    }
    if (builtIn) {
      const links = document.createElement("p");
      links.className = "plot-links";
      const read = document.createElement("a");
      read.href = "x-histogram-preview.html";
      read.target = "_blank";
      read.rel = "noopener";
      read.textContent = "Read text alternative (new tab)";
      const companion = document.createElement("a");
      companion.href = "x-histogram.html";
      companion.download = "x-histogram.html";
      companion.textContent = "Download text alternative (HTML)";
      const keep = document.createElement("span");
      keep.textContent = "Share both files together.";
      links.append(read, companion, keep);
      figure.append(links);
    }
    plots.append(figure);
  }
  plots.hidden = plots.childElementCount === 0;
  await Promise.allSettled(images);
}

function showLogDownload(transcript, filename) {
  const url = URL.createObjectURL(new Blob([transcript], { type: "text/plain;charset=utf-8" }));
  outputUrls.push(url);
  logDownload.href = url;
  logDownload.download = `${filename?.replace(/\.do$/i, "") || "run"}-log.txt`;
  logDownload.hidden = false;
}

function showDownloads(csvs) {
  for (const [name, bytes] of csvs) {
    const url = URL.createObjectURL(new Blob([bytes], { type: "text/csv" }));
    outputUrls.push(url);
    const item = document.createElement("li");
    const link = document.createElement("a");
    link.href = url;
    link.download = name.split("/").at(-1);
    const filename = document.createElement("span");
    filename.className = "filename";
    filename.textContent = name;
    link.append("Download ", filename);
    item.append(link);
    downloads.append(item);
  }
  downloads.hidden = csvs.length === 0;
}

async function loadExample() {
  const choice = example.value;
  const request = ++selection;
  loadingExample = true;
  editor.readOnly = true;
  refreshRunButton();
  const source = examples[choice];
  get("file-message").textContent = "";
  try {
    let dofile = choice === "own" ? "" : synthetic;
    if (source) {
      const response = await fetch(`examples/${source.file}`);
      if (!response.ok) throw new Error("Example script unavailable.");
      dofile = await response.text();
    }
    if (request !== selection) return;
    editor.value = dofile;
    activeExample = choice;
    markStale();
    get("source").hidden = !source;
    get("source-note").textContent = source?.note || "";
  } catch {
    if (request !== selection) return;
    example.value = activeExample;
    get("file-message").textContent = "The example couldn’t load. Try choosing it again.";
  } finally {
    if (request === selection) {
      loadingExample = false;
      editor.readOnly = false;
      refreshRunButton();
    }
  }
}

function renderAttachments() {
  const list = get("attachments");
  list.replaceChildren();
  list.hidden = attachments.size === 0;
  for (const [name] of attachments) {
    const item = document.createElement("li");
    const filename = document.createElement("span");
    filename.className = "filename";
    filename.textContent = name;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove ${name}`);
    remove.onclick = () => {
      attachments.delete(name);
      markStale();
      get("file-message").textContent = `Removed ${name}.`;
      renderAttachments();
      (list.querySelector("button") || picker).focus();
    };
    item.append(filename, remove);
    list.append(item);
  }
}

function addFiles(files) {
  const refused = [];
  for (const file of files) {
    const name = file.name.toLowerCase();
    if (!name.endsWith(".dta") && !name.endsWith(".csv")) {
      refused.push(file.name);
    } else {
      attachments.set(file.name, file);
      learnHash(file);
    }
  }
  renderAttachments();
  markStale();
  const message = get("file-message");
  message.replaceChildren();
  refused.forEach((name, index) => {
    const filename = document.createElement("bdi");
    filename.className = "filename";
    filename.textContent = name;
    message.append(index === 0 ? "Couldn’t attach “" : ", “", filename, "”");
  });
  if (refused.length) message.append(". Choose files with a .dta or .csv extension.");
}

async function run() {
  if (runButton.disabled || running) return;
  const retainFocus = document.activeElement === runButton;
  running = true;
  refreshRunButton();
  if (retainFocus) stopButton.focus();
  clearOutput();
  tell("running", "Running the do-file", "The log will appear here when the run ends.");
  performance.mark("run-start");
  const current = worker;
  const dofile = editor.value;
  const exampleFile = examples[activeExample]?.file;
  const authorExample = Boolean(exampleFile);
  const entries = [...attachments];
  try {
    const files = await Promise.all(
      entries.map(async ([name, file]) => [name, await file.arrayBuffer()]),
    );
    const hashes = await Promise.all(files.map(([, buffer]) => hashBytes(buffer)));
    if (current === worker) {
      pending = {
        exampleFile,
        inputs: {
          dofile,
          author: authorExample,
          files: files.map(([name], index) => [name, hashes[index]]).sort((a, b) => (a[0] < b[0] ? -1 : 1)),
        },
      };
      current.postMessage({ dofile, files, authorExample }, files.map(([, buffer]) => buffer));
    }
  } catch {
    if (current === worker) {
      running = false;
      refreshRunButton();
      tell("error", "An attached file couldn’t be read", "Remove the file, attach it again, and run the do-file.");
    }
  }
}

example.addEventListener("change", loadExample);
new ResizeObserver(updateLogHint).observe(log);
editor.addEventListener("input", () => {
  refreshRunButton();
  markStale();
});
runButton.addEventListener("click", run);
stopButton.addEventListener("click", () => {
  if (document.activeElement === stopButton) example.focus();
  closeWorker();
  clearOutput();
  start();
  tell("loading", "Run stopped", "The engine is restarting. Your do-file and attached files are still here.");
});
get("retry").addEventListener("click", () => {
  if (document.activeElement === get("retry")) example.focus();
  clearOutput();
  start();
});
get("view-log").addEventListener("click", () => get("result-title").focus({ preventScroll: true }));
picker.addEventListener("change", () => {
  addFiles(picker.files);
  picker.value = "";
});
for (const event of ["dragenter", "dragover"]) {
  drop.addEventListener(event, drag => {
    drag.preventDefault();
    drop.dataset.drag = "";
  });
}
drop.addEventListener("dragleave", event => {
  if (!drop.contains(event.relatedTarget)) delete drop.dataset.drag;
});
drop.addEventListener("drop", event => {
  event.preventDefault();
  delete drop.dataset.drag;
  addFiles(event.dataTransfer.files);
});
start();
