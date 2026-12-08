# Local HotSpot executable

PIMLET thermal runs use the `hotspot` executable in this directory. Build it for
the host using the [upstream HotSpot build instructions](https://github.com/uvahotspot/HotSpot/wiki/Getting-Started#4-build-hotspot).
The executable is a local artifact excluded from Git and Python wheels.

The commands below build HotSpot with SuperLU and BLAS. Install their development
dependencies and configure `BLASLIB`, `SUPERLULIB`, and `SLU_HEADER` in HotSpot's
Makefile for their locations, following the upstream guide.

Set `hotspot_src` to the path to your HotSpot checkout and run these commands
from the PIMLET repository root. Cleaning first rebuilds the existing objects with
SuperLU enabled. Figure 10 uses the shipped thermal lookup table.

```sh
hotspot_src=/path/to/HotSpot
make -C "$hotspot_src" clean
make -C "$hotspot_src" SUPERLU=1 hotspot
install -m 755 "$hotspot_src/hotspot" \
  src/pimlet_cost/thermal_simulator/bin/hotspot
```

The `install` command copies the built binary and gives it executable permissions.
