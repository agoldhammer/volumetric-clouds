# Volumetric Clouds

Real-time ray-marched volumetric clouds on the GPU (OpenGL 4.3 via moderngl + GLFW).

    uv run clouds.py              # interactive
    uv run clouds.py --type 6     # start on cumulonimbus
    uv run clouds.py --screenshots out/   # render every type to PNG

Cloud types (keys 1-7): cumulus, stratus, stratocumulus, altocumulus, cirrus,
cumulonimbus, nimbostratus. Full controls are in the `clouds.py` docstring.

Under WSL2 the script selects Mesa's D3D12 driver and the NVIDIA adapter
automatically (otherwise Mesa falls back to llvmpipe on the CPU).
