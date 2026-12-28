"use strict";

const vscode = require("vscode");
const crypto = require("crypto");
const fs = require("fs");
const net = require("net");
const os = require("os");
const path = require("path");

const LIVE_DEBOUNCE_MS = 150;
const CONNECT_TIMEOUT_MS = 1200;
const MAX_SEND_TEXT_BYTES = 64 * 1024 + 1;

let activeCleanup = null;

function truncateUtf8Bytes(text, maxBytes) {
  const buf = Buffer.from(text, "utf8");
  if (buf.length <= maxBytes) {
    return text;
  }
  let end = maxBytes;
  while (end > 0 && (buf[end] & 0xc0) === 0x80) {
    end -= 1;
  }
  return buf.subarray(0, end).toString("utf8");
}

function ideDir() {
  const xdg = process.env.XDG_DATA_HOME;
  const base =
    xdg && xdg.trim().length > 0
      ? xdg
      : path.join(os.homedir(), ".local", "share");
  return path.join(base, "capy", "ide");
}

function isPidAlive(pid) {
  if (typeof pid !== "number" || !Number.isInteger(pid) || pid <= 0) {
    return false;
  }
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return err && err.code === "EPERM";
  }
}

function listLiveInstances() {
  const dir = ideDir();
  let entries;
  try {
    entries = fs.readdirSync(dir);
  } catch (_) {
    return [];
  }
  const out = [];
  for (const name of entries) {
    if (!name.startsWith("capy-") || !name.endsWith(".json")) {
      continue;
    }
    try {
      const raw = fs.readFileSync(path.join(dir, name), "utf8");
      const rec = JSON.parse(raw);
      if (
        rec &&
        typeof rec.socket === "string" &&
        typeof rec.cwd === "string" &&
        isPidAlive(rec.pid) &&
        fs.existsSync(rec.socket)
      ) {
        out.push(rec);
      }
    } catch (_) {
      // Ignore malformed or concurrently removed descriptors.
    }
  }
  out.sort((a, b) => {
    const am = Number(a.last_active_ms || 0);
    const bm = Number(b.last_active_ms || 0);
    if (bm !== am) return bm - am;
    return String(b.started_at || "").localeCompare(String(a.started_at || ""));
  });
  return out;
}

function isSubpath(parent, child) {
  const rel = path.relative(parent, child);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function pickInstanceForFile(filePath) {
  const instances = listLiveInstances();
  if (instances.length === 0) {
    return null;
  }
  if (filePath) {
    let resolved = filePath;
    try {
      resolved = fs.realpathSync(filePath);
    } catch (_) {
      // File may not exist on disk yet; fall back to raw path.
    }
    let best = null;
    let bestLen = -1;
    for (const inst of instances) {
      if (isSubpath(inst.cwd, resolved) && inst.cwd.length > bestLen) {
        best = inst;
        bestLen = inst.cwd.length;
      }
    }
    if (best) {
      return best;
    }
  }
  return instances[0];
}

function sendIpcMessage(socketPath, payload) {
  return new Promise((resolve, reject) => {
    const sock = net.createConnection({ path: socketPath });
    let buf = "";
    let settled = false;
    const done = (err, res) => {
      if (settled) return;
      settled = true;
      sock.destroy();
      if (err) reject(err);
      else resolve(res);
    };

    sock.setTimeout(CONNECT_TIMEOUT_MS, () => {
      done(new Error("timed out talking to capy socket"));
    });

    sock.on("error", (err) => done(err));
    sock.on("connect", () => {
      sock.write(JSON.stringify(payload) + "\n");
    });
    sock.on("data", (chunk) => {
      buf += chunk.toString("utf8");
      const nl = buf.indexOf("\n");
      if (nl !== -1) {
        const line = buf.slice(0, nl).trim();
        try {
          done(null, JSON.parse(line));
        } catch (err) {
          done(err);
        }
      }
    });
    sock.on("end", () => {
      if (!settled) {
        done(null, { ok: true });
      }
    });
  });
}

function extractSelection(editor) {
  if (!editor || !editor.document) {
    return null;
  }
  const sel = editor.selection;
  if (!sel || sel.isEmpty) {
    return null;
  }
  const text = editor.document.getText(sel);
  if (!text || text.trim().length === 0) {
    return null;
  }
  const startLine = sel.start.line + 1;
  // If selection ends at column 0 of the following line, treat the previous line as inclusive end.
  let endLine = sel.end.line + 1;
  if (sel.end.character === 0 && endLine > startLine) {
    endLine -= 1;
  }
  const filePath =
    editor.document.uri.scheme === "file"
      ? editor.document.uri.fsPath
      : editor.document.fileName || "untitled";

  return {
    path: filePath,
    start_line: startLine,
    end_line: endLine,
    text: truncateUtf8Bytes(text, MAX_SEND_TEXT_BYTES),
  };
}

async function focusCapyTerminal(inst) {
  const terminals = vscode.window.terminals || [];
  if (terminals.length === 0) {
    return;
  }

  // 1. Exact process match: match `terminal.processId` against the target capy's PID or shell ancestors.
  if (inst) {
    const pidSet = new Set();
    if (typeof inst.pid === "number") pidSet.add(inst.pid);
    if (Array.isArray(inst.ancestor_pids)) {
      for (const p of inst.ancestor_pids) {
        if (typeof p === "number") pidSet.add(p);
      }
    }
    if (pidSet.size > 0) {
      for (const t of terminals) {
        try {
          const tpid = await Promise.race([
            t.processId,
            new Promise((resolve) => setTimeout(() => resolve(undefined), 300)),
          ]);
          if (typeof tpid === "number" && pidSet.has(tpid)) {
            t.show(false);
            return;
          }
        } catch (_) {
          // Ignore terminals whose processId failed to resolve.
        }
      }
    }

    // 2. Match OSC title `capy (<folder>)` for the target workspace.
    const folder = path.basename(inst.cwd || "").toLowerCase();
    if (folder) {
      const exactTitle = `capy (${folder})`;
      const byRepoTitle = terminals.find(
        (t) => (t.name || "").toLowerCase() === exactTitle
      );
      if (byRepoTitle) {
        byRepoTitle.show(false);
        return;
      }
    }
  }

  // 3. Fallback to any terminal titled with `capy`, then active/last terminal.
  const capyTerm =
    terminals.find((t) => (t.name || "").toLowerCase().includes("capy")) ||
    vscode.window.activeTerminal ||
    terminals[terminals.length - 1];
  if (capyTerm) {
    capyTerm.show(false);
  }
}

function activate(context) {
  let liveTimer = null;
  let lastLiveSocket = null;
  let lastLiveKey = "";

  const statusItem = vscode.window.createStatusBarItem(
    vscode.StatusBarAlignment.Right,
    100
  );
  statusItem.command = "capy.focusTerminal";
  statusItem.text = "$(terminal) Capy";
  statusItem.tooltip = "Capy IDE Bridge (Cmd+Shift+L to attach selection)";
  statusItem.show();
  context.subscriptions.push(statusItem);

  function updateStatusBar() {
    const editor = vscode.window.activeTextEditor;
    const filePath =
      editor && editor.document && editor.document.uri.scheme === "file"
        ? editor.document.uri.fsPath
        : null;
    const inst = pickInstanceForFile(filePath);
    const live = vscode.workspace
      .getConfiguration("capy")
      .get("liveSelection", true);
    if (inst) {
      const folder = path.basename(inst.cwd);
      statusItem.text = live
        ? `$(terminal) Capy: ${folder}`
        : `$(terminal) Capy: ${folder} (pin only)`;
      statusItem.tooltip = `Connected to capy in ${inst.cwd} (Cmd+Shift+L to pin selection)`;
    } else {
      statusItem.text = "$(terminal) Capy (idle)";
      statusItem.tooltip = "No running capy terminal detected — run `capy` in integrated terminal";
    }
  }

  async function clearPreviousLive(socketPath) {
    if (!socketPath) return;
    try {
      await sendIpcMessage(socketPath, { type: "clear_live_selection" });
    } catch (_) {
      // Socket may have exited cleanly.
    }
  }

  async function pushLiveSelection(editor) {
    const enabled = vscode.workspace
      .getConfiguration("capy")
      .get("liveSelection", true);
    if (!enabled) {
      if (lastLiveSocket) {
        const prev = lastLiveSocket;
        lastLiveSocket = null;
        lastLiveKey = "";
        await clearPreviousLive(prev);
      }
      return;
    }

    const sel = extractSelection(editor);
    if (!sel) {
      if (lastLiveSocket) {
        const prev = lastLiveSocket;
        lastLiveSocket = null;
        lastLiveKey = "";
        await clearPreviousLive(prev);
      }
      return;
    }

    const inst = pickInstanceForFile(sel.path);
    if (!inst) {
      return;
    }
    const textHash = crypto.createHash("sha1").update(sel.text, "utf8").digest("hex");
    const key = `${inst.socket}|${sel.path}|${sel.start_line}|${sel.end_line}|${textHash}`;
    if (key === lastLiveKey) {
      return;
    }
    if (lastLiveSocket && lastLiveSocket !== inst.socket) {
      await clearPreviousLive(lastLiveSocket);
    }
    lastLiveSocket = inst.socket;
    lastLiveKey = key;
    try {
      await sendIpcMessage(inst.socket, {
        type: "live_selection",
        path: sel.path,
        start_line: sel.start_line,
        end_line: sel.end_line,
        text: sel.text,
      });
    } catch (_) {
      lastLiveKey = "";
    }
  }

  const addSelectionCmd = vscode.commands.registerCommand(
    "capy.addSelection",
    async () => {
      const editor = vscode.window.activeTextEditor;
      const sel = extractSelection(editor);
      if (!sel) {
        vscode.window.setStatusBarMessage(
          "Capy: highlight some code first",
          2500
        );
        return;
      }
      const inst = pickInstanceForFile(sel.path);
      if (!inst) {
        vscode.window.showWarningMessage(
          "No running `capy` terminal found. Start `capy` in the integrated terminal first."
        );
        return;
      }
      try {
        const resp = await sendIpcMessage(inst.socket, {
          type: "pin_selection",
          path: sel.path,
          start_line: sel.start_line,
          end_line: sel.end_line,
          text: sel.text,
        });
        if (resp && resp.ok === false) {
          vscode.window.showWarningMessage(
            `Capy rejected selection: ${resp.message || "unknown error"}`
          );
          return;
        }
        const rangeLabel =
          sel.start_line === sel.end_line
            ? `L${sel.start_line}`
            : `L${sel.start_line}-L${sel.end_line}`;
        const statusMsg =
          resp && typeof resp.message === "string" && resp.message.trim().length > 0
            ? `Capy: ${resp.message}`
            : `Capy: attached @${path.basename(sel.path)}:${rangeLabel}`;
        vscode.window.setStatusBarMessage(statusMsg, 2500);
        const shouldFocus = vscode.workspace
          .getConfiguration("capy")
          .get("focusTerminalOnPin", true);
        if (shouldFocus) {
          await focusCapyTerminal(inst);
        }
      } catch (err) {
        vscode.window.showErrorMessage(
          `Failed to send selection to capy: ${err.message}`
        );
      }
    }
  );

  const toggleLiveCmd = vscode.commands.registerCommand(
    "capy.toggleLiveSelection",
    async () => {
      const cfg = vscode.workspace.getConfiguration("capy");
      const current = cfg.get("liveSelection", true);
      await cfg.update(
        "liveSelection",
        !current,
        vscode.ConfigurationTarget.Global
      );
      updateStatusBar();
      vscode.window.setStatusBarMessage(
        `Capy: live selection sync ${!current ? "enabled" : "disabled"}`,
        2500
      );
      await pushLiveSelection(vscode.window.activeTextEditor);
    }
  );

  const focusCmd = vscode.commands.registerCommand(
    "capy.focusTerminal",
    async () => {
      const editor = vscode.window.activeTextEditor;
      const filePath =
        editor && editor.document && editor.document.uri.scheme === "file"
          ? editor.document.uri.fsPath
          : null;
      await focusCapyTerminal(pickInstanceForFile(filePath));
    }
  );

  const selSub = vscode.window.onDidChangeTextEditorSelection((ev) => {
    if (liveTimer) clearTimeout(liveTimer);
    liveTimer = setTimeout(() => {
      pushLiveSelection(ev.textEditor);
    }, LIVE_DEBOUNCE_MS);
  });

  const editorSub = vscode.window.onDidChangeActiveTextEditor((editor) => {
    updateStatusBar();
    if (liveTimer) clearTimeout(liveTimer);
    liveTimer = setTimeout(() => {
      pushLiveSelection(editor);
    }, LIVE_DEBOUNCE_MS);
  });

  const termSub = vscode.window.onDidOpenTerminal(() => {
    setTimeout(updateStatusBar, 800);
  });
  const termCloseSub = vscode.window.onDidCloseTerminal(() => {
    setTimeout(updateStatusBar, 400);
  });

  context.subscriptions.push(
    addSelectionCmd,
    toggleLiveCmd,
    focusCmd,
    selSub,
    editorSub,
    termSub,
    termCloseSub
  );

  activeCleanup = () => {
    if (liveTimer) {
      clearTimeout(liveTimer);
      liveTimer = null;
    }
    const prev = lastLiveSocket;
    lastLiveSocket = null;
    lastLiveKey = "";
    return clearPreviousLive(prev);
  };

  updateStatusBar();
}

function deactivate() {
  if (activeCleanup) {
    const fn = activeCleanup;
    activeCleanup = null;
    return fn();
  }
  return undefined;
}

module.exports = {
  activate,
  deactivate,
};
