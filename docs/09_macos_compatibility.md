# macOS Compatibility Notes

This document tracks macOS-specific changes made to the Nix flake for compatibility.

## Packages Moved to Pip Installation

Due to build failures in nixpkgs on macOS (particularly Apple Silicon), the following packages have been moved from Nix to pip installation:

### 1. **plotly**
- **Reason:** `mirakuru` test failures in nixpkgs
- **Error:** Flaky tests in the mirakuru dependency
- **Solution:** Install via pip instead
- **Impact:** All platforms (not macOS-specific)

### 2. **torchdata**
- **Reason:** `pyarrow` build failures on macOS
- **Error:** Exit code 134 (segfault/abort) during pyarrow imports check
- **Dependencies affected:** pyarrow, datasets
- **Solution:** Install via pip (brings pyarrow and datasets as dependencies)
- **Impact:** Primarily macOS, but pip installation works well on all platforms

### 3. **hydra-core**
- **Reason:** `pydevd` test failures on macOS
- **Error:** Socket connection errors in sandboxed macOS builds
- **Dependencies affected:** pydevd, omegaconf
- **Solution:** Install via pip
- **Impact:** Primarily macOS, but pip installation works well on all platforms

## Pip-Installed Packages

The following packages are installed via pip in the shellHook:

```bash
pip install --quiet --no-warn-script-location \
  wandb \
  plotly \
  bbox-visualizer \
  StrEnum \
  lovely-tensors \
  pykeops \
  torchdata \
  hydra-core
```

## Why Pip Instead of Nix?

### Advantages of pip for these packages:
1. **Pre-built binary wheels** - No compilation needed on macOS
2. **Better macOS compatibility** - Wheels are built and tested for macOS
3. **Faster installation** - No building from source
4. **Bypasses sandbox issues** - Pip doesn't run package tests during installation
5. **Consistent across platforms** - Same installation method everywhere

### Trade-offs:
1. **Less reproducible** - Pip doesn't guarantee bit-for-bit reproducibility like Nix
2. **Network dependency** - Requires internet on first `nix develop`
3. **Mixed package management** - Some packages from Nix, some from pip

## Platform-Specific Behavior

The flake automatically detects the platform and adjusts accordingly:

```nix
# Platform detection
isLinux = builtins.match ".*-linux" system != null;
isDarwin = builtins.match ".*-darwin" system != null;
isAarch64 = builtins.match "aarch64-.*" system != null;

# CUDA only on Linux
config.cudaSupport = isLinux;

# CUDA toolkit only on Linux
++ pkgs.lib.optionals isLinux [ pkgs.cudaPackages.cudatoolkit ];
```

## Testing the Build

### On macOS:
```bash
# Clean build test
nix develop

# Should complete without pyarrow/pydevd build errors
# Pip packages install automatically in shellHook
```

### On Linux:
```bash
# Should work the same way
# CUDA toolkit will also be installed on Linux
nix develop
```

## Future Considerations

If nixpkgs fixes these build issues in the future, we could consider moving packages back to Nix for better reproducibility. To check if a package can be moved back:

1. Check if the build works on macOS:
   ```bash
   nix build nixpkgs#python311Packages.hydra-core
   ```

2. If successful, move back to `python-packages` list in `flake.nix`

3. Remove from pip install line in `shellHook`

## Related Documentation

- See [07_platform_support.md](./07_platform_support.md) for general platform support info
- See [08_fix_instructions.md](./08_fix_instructions.md) for the original plotly fix
