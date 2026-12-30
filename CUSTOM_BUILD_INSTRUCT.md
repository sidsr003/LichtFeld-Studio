# Custom build instructions (Linux)

Build steps for this fork. For system packages and vcpkg setup, see
[docs/building_and_distribution.md](docs/building_and_distribution.md).

Toolchain: GCC 14, CUDA 12.8, Ninja, vcpkg in `$HOME/vcpkg`.

## First-time setup

Do this only once. A fresh clone has no `build` folder, so everything compiles from scratch.

```sh
export VCPKG_ROOT="$HOME/vcpkg"

git clone --recurse-submodules \
  git@github.com:sidsr003/LichtFeld-Studio.git \
  "$HOME/LichtFeld-Studio"

cd "$HOME/LichtFeld-Studio"

# Local linker fix (not committed to the repository)
git apply --check "$HOME/Downloads/LichtFeld-local-linker-fix.patch"
git apply "$HOME/Downloads/LichtFeld-local-linker-fix.patch"

cmake -S . -B build -G Ninja \
  -DCMAKE_C_COMPILER=gcc-14 \
  -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc

cmake --build build -j"$(nproc)"
./build/LichtFeld-Studio
```

## Day to day

Keep the `build` folder and don't apply the patch again. `--autostash` sets the linker fix aside
during the pull and restores it afterwards. If it reports a conflict, the incoming changes touched
the same lines as the fix.

Python, layout or translation changes only (no build needed):

```sh
cd "$HOME/LichtFeld-Studio"
git pull --rebase --autostash
./build/LichtFeld-Studio
```

C++ or CUDA changes:

```sh
cd "$HOME/LichtFeld-Studio"
export VCPKG_ROOT="$HOME/vcpkg"
git pull --rebase --autostash
git submodule update --init --recursive
cmake --build build -j"$(nproc)"
./build/LichtFeld-Studio
```

## Testing changes without restarting or rebuilding

Developer mode is on by default in non-portable builds. The app loads Python, RmlUi and translation
files straight from the source folder it was built from, and reloads them when they change.

| You edit | What to do |
|---|---|
| `.rml`, `.rcss`, translation `.json` | Save while the app is running |
| An existing panel's `.py` | Save while the app is running |
| `src/python/lfs_plugins/panels.py`, or a new panel file | Restart the app |
| C++ or CUDA | Incremental build |

For a panel to hot-reload, its module must declare `__lfs_panel_classes__` and `__lfs_panel_ids__`,
as in `src/python/lfs_plugins/selective_refinement_panel.py`.

## Running the UI tests

These need neither a build nor the app. One-time setup:

```sh
python3 -m venv "$HOME/.venvs/lfs-tests"
"$HOME/.venvs/lfs-tests/bin/pip" install pytest
```

Then, from the repository folder:

```sh
"$HOME/.venvs/lfs-tests/bin/python" -m pytest \
  tests/python/test_panels_registration.py \
  tests/python/test_localization_contracts.py
```

## Faster full rebuilds

Install `ccache` so that later full rebuilds can reuse earlier results, then configure again. The
first build after this may be a full one.

```sh
sudo apt install ccache
cd "$HOME/LichtFeld-Studio"
export VCPKG_ROOT="$HOME/vcpkg"
cmake -S . -B build
```
