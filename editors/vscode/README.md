# Capy IDE Bridge (VS Code & Cursor)

Zero-dependency extension that streams your highlighted code from VS Code or Cursor straight into a running `capy` integrated terminal session as compact context chips (`@src/main.rs:L42-L68`).

## Install

Inside `capy`, run:

```text
/ide install vscode
```

or for Cursor:

```text
/ide install cursor
```

Then reload your editor window (`Cmd+Shift+P` → **Developer: Reload Window**).

## Usage

- **Live highlight**: Highlight any code in an editor tab and a subtle `✦ @path:Lstart-Lend (selected)` chip automatically appears above `capy`'s input box.
- **Pin & focus**: Press **`Cmd+Shift+L`** (`Ctrl+Shift+L` on Linux) or right-click → **Capy: Add Selection to Chat** to pin the selection as a chip and focus the `capy` terminal. Pin multiple ranges across files before submitting your prompt.
- **Manage chips in `capy`**: `Ctrl+X` removes the last pinned chip, `/clear-context` clears all pinned chips, and `/ide live off|on` toggles automatic live-highlight tracking.
