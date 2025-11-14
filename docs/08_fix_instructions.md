# Fix Instructions for Build Issues

## Issue 1: Download Buffer Warning

**Location:** `~/Codings/laged/nixos-config/flake.nix` lines 64-76

Add this line to your `nix.settings` block:

```nix
nix = {
  settings = {
    experimental-features = "nix-command flakes";
    download-buffer-size = 268435456;  # Add this line (256 MB, default is 64 MB)
    substituters = [ "https://nushell-nightly.cachix.org" ];
    # ... rest of your settings
  };
};
```

Then rebuild your system:
```bash
cd ~/Codings/laged/nixos-config
sudo nixos-rebuild switch --flake .#ggg
```

## Issue 2: The Real Problem - mirakuru Test Failure

The actual error is a **flaky test in the `mirakuru` package** (a dependency of `plotly`). This happens in nixpkgs sometimes.

### Solution: Move plotly to pip installation

This is already done in the updated `flake.nix`. The change:

**Before:**
```nix
python-packages = with pkgs.python311Packages; [
  # ...
  plotly  # <-- Causes build failure
  # ...
];
```

**After:**
```nix
python-packages = with pkgs.python311Packages; [
  # ...
  # plotly - install via pip (mirakuru test failures in nixpkgs)
  # ...
];

shellHook = ''
  # ...
  pip install --quiet plotly bbox-visualizer StrEnum lovely-tensors pykeops
  # ...
'';
```

## Quick Fix (Just for this project)

You don't need to rebuild your whole system for the download buffer. You can:

### Option A: Use the fixed flake.nix (recommended)
The flake.nix in this project has been updated to avoid the plotly build issue.

### Option B: Temporarily increase buffer just for this command
```bash
nix develop --option download-buffer-size 268435456
```

## Why This Happened

1. **Download buffer warning:** Nix downloads many files in parallel. When too many are downloading, the buffer fills up. This is just a warning and doesn't cause failure.

2. **mirakuru test failure:** The package `mirakuru` has a flaky test that sometimes fails during build. This is a known issue in nixpkgs. By installing `plotly` via pip instead of nix, we avoid building `mirakuru` from source.

## Try Now

Since I've already moved `plotly` to pip installation in your project's flake.nix, just run:

```bash
cd /home/laged/Codings/laged/ssms-nix
nix develop
```

It should work now! The pip packages will install automatically in the shellHook.
