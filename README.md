# cubiomes

Cubiomes is a standalone library, written in C, that mimics the biome and feature generation of *Minecraft: Java Edition*. It is intended as a powerful tool to devise very fast, custom seedfinding applications and large-scale map viewers with minimal memory usage.

## Relationship to upstream

This project is an active fork of [Cubiomes by Cubitect](https://github.com/Cubitect/cubiomes). I have opened several pull requests with additions and fixes to upstream, but it seems it has unfortunately been abandoned. This fork now independently continues development.

If you are looking for an up-to-date version of [Cubiomes Viewer](https://github.com/Cubitect/cubiomes-viewer) that uses this library, these two exist:

- https://github.com/MinecraftAtHome/cubiomes-viewer
- https://github.com/SunnySlopes/cubiomes-viewer

I dropped support for Make in favour of CMake. Additionally, if you are on Windows, please use MinGW, UCRT64, Clang, or GCC to compile the project. MSVC is **not** supported. If you have questions about this, feel free to send me a message request on Discord (handle: `xpple`).

## GPU acceleration (optional)

The surface-biome map path, `mapOverworldSurfaceBiome()`, and the terrain overview heights, `mapOverworldTerrainHeight()` (also reached through `mapApproxHeight()`), can run on an OpenCL device for Minecraft 1.18+ Overworld; the biome map supports the 1:1 and 1:4 scales. The GPU evaluates the same generator logic in single precision, so results are a close but not exact approximation of the CPU implementation: the drift is coordinate-dependent, negligible near the world origin and growing toward the 30M world border (on the order of 0.004% biome-id flips near the origin, around 0.25% at 4M blocks and roughly 1.6% at the border, with heights shifting by single blocks in the far field). A drift-budget harness (`make gpu-test`) gates this over a multi-version, multi-origin matrix: biome-id flip rates, climate and height deltas, and water/land crossings per distance bucket, alongside exact checks for the deterministic contracts (query-shape invariance, mode handling). Callers who need the exact CPU result should keep the GPU off via `CUBIOMES_GPU=off`.

The GPU module is compiled in when the library is built with `-DCUBIOMES_ENABLE_GPU` and the sources `gpu.c` and `opencl_host.c` are part of the build. Without that flag none of the GPU code is compiled and the library behaves exactly as before. The OpenCL runtime is loaded dynamically, so no link-time dependency is added; any OpenCL-capable GPU device works for the float kernels (the bit-exact product kernels below additionally need `cl_khr_fp64` and fall back to the CPU without it). Consumers compiling the CPU side should use `-ffp-contract=off -fno-fast-math` to keep the CPU reference deterministic.

Runtime behavior is controlled by the `CUBIOMES_GPU` environment variable: `off` never touches the GPU, `auto` (the default) uses it when a device is present, and `force` is a debug aid that reports loudly when no usable device is available. Any GPU error permanently falls back to the CPU for the rest of the process; queries never fail because of the GPU. The first call that reaches the GPU compiles the kernels on the device, which can take minutes on some drivers; afterwards the driver's own cache makes subsequent starts instant.

The generic flat-Y queries (`genBiomes()`, `getBiomeAt()`) always run on the CPU. The GPU kernel mirrors the surface-biome contract, deriving the terrain surface per column, which is a different query than a caller-chosen Y; a Y-parameterized kernel may be added in the future. Block-scale strided height queries (`mapOverworldTerrainHeightBlocks()` and friends) also stay on the CPU. Consumers that stream many independent overview rows can instead fold a whole strided row set into a single GPU dispatch via `gpuMapOverworldSurfaceBiomeRows()` / `gpuMapOverworldTerrainHeightRows()`, which return the same values as dispatching the rows one by one but cost one dispatch for the whole set.

A second pair of dispatches, `gpuCfxOverviewHeights()` and `gpuCfxSurfaceBiomes()`, serves the Conflux Map product hot path (the shim's analytic overview solver and the caller-Y surface-biome sample behind `cfxOverviewHeights`/`cfxSurfaceBiomes`). Unlike the float approximations above, these re-run the shim's CPU chains in double precision and are held bit-exact against them: both sides compile with `FP_CONTRACT OFF`/`-ffp-contract=off`, and the packed tables carry the seed-derived noise parameters at double fidelity. They require an fp64 OpenCL device (`cl_khr_fp64`) and compile into their own program, so devices without fp64 - or a cfx build failure - leave the float path untouched and only these dispatches fall back to the CPU. The `make gpu-test` matrix includes a dedicated cfx parity section where any single mismatch fails the run; there are no drift budgets on this path.

## Java bindings

I have set up the automatic creation of Java bindings based on commits to the master branch. The Java bindings are [published to Maven Central](https://central.sonatype.com/artifact/dev.xpple/cubiomes) and support all major operating systems and CPU architectures. See the [java-bindings](https://github.com/xpple/cubiomes/tree/java-bindings) branch for more information.

## Features

Below is a list of all the major features in this library:

- Biome generation (b1.7+).
- Terrain generation (1.14+).
- Canyon/cave carvers (1.13+).
- Structure placements and properties (b1.8+).
- Ore generation (1.13+).
- [Ore vein](https://minecraft.wiki/w/Ore_vein) generation (1.18+).
- Structure piece and loot generation (loot generation only for 1.13+):
  - Mineshaft generation (b1.8+).
  - Fortress generation (1.0+).
  - Stronghold generation and portal eye count (including eye count).
  - End city generation (1.9+).
  - Ocean ruin generation (1.13+).
  - Abandoned camp generation (26.3+).
- Structure loot generation (1.13+, excluding the above list): Bastions (limited), Buried Treasures, Desert Pyramids, Igloos, Jungle Temples, Pillager Outposts, Ruined Portals (OW/NE) and Shipwrecks.
- Arbitrary loot table support, including support for [random sequences](https://minecraft.wiki/w/Random_sequence_format).
- Fast Xoroshiro128++ state advancement.

There are many more features than the above, if you need something, chances are it is supported.

## Audience

You should be familiar with the C programming language. A basic understanding of the Minecraft biome generation process would also be helpful.

I have made an effort to document the code with Doxygen comments, but the best documentation remains the code itself.

## API and ABI stability

I unfortunately do not offer any API and ABI stability guarantees. I try to avoid breaking things unnecessarily, but in general the changing nature of Minecraft versions requires me to make breaking changes. This means that you should keep a few things in mind:

- Never rely on the stability of the values of enum constants. Serialise and deserialise using string representations. Usually bit flags are an exception.
- Pin cubiomes to a fixed commit. When updating, check for changes and recompile everything.
- Compile your application with `-fwrapv` and at least `-Wall -Wextra`.

## Getting Started

This section is meant to give you a quick starting point with small example programs if you want to use this library to find your own biome-dependent features. You can also have a look at the [`tests`](https://github.com/xpple/cubiomes/tree/master/tests) directory for some more examples.

All terminal commands seen below are for Unix/Linux systems; Windows is similar, barring some minor adjustments.

### Biome Generator

Let's create a simple program called `find_biome_at.c` which tests seeds for a Mushroom Fields biome at a predefined location.

```C
// check the biome at a block position
#include "generator.h"
#include <stdio.h>

int main()
{
    // Set up a biome generator that reflects the biome generation of
    // Minecraft 1.18.
    Generator g;
    setupGenerator(&g, MC_1_18, 0);

    // Seeds are internally represented as unsigned 64-bit integers.
    uint64_t seed;
    for (seed = 0; ; seed++)
    {
        // Apply the seed to the generator for the Overworld dimension.
        applySeed(&g, DIM_OVERWORLD, seed);

        // To get the biome at a single block position, we can use getBiomeAt().
        int scale = 1; // scale=1: block coordinates, scale=4: biome coordinates
        int x = 0, y = 63, z = 0;
        int biomeID = getBiomeAt(&g, scale, x, y, z);
        if (biomeID == mushroom_fields)
        {
            printf("Seed %" PRId64 " has a Mushroom Fields biome at "
                "block position (%d, %d).\n", (int64_t) seed, x, z);
            break;
        }
    }

    return 0;
}
```

You can compile this code by creating a shared library (`libcubiomes.so`, `libcubiomes.dylib` or `cubiomes.dll` depending on your OS) or an archive (`(lib)cubiomes_static.a`) using the CMake build script:

```shell
$ cd cubiomes
$ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
$ cmake --build build
```

Then you can compile your program, while linking the archive or shared library, using either of the following commands.

```shell
$ gcc find_biome_at.c -Lbuild -Wl,-rpath,build -lcubiomes -O3 -Wall -Wextra -fwrapv -lm # dynamic
$ gcc find_biome_at.c -Lbuild -lcubiomes_static -O3 -Wall -Wextra -fwrapv -lm # static
```

Both commands assume that your source code is saved as `find_biome_at.c` in the Cubiomes working directory.

The option `-fwrapv` enforces two's complement for signed integer overflow, which is otherwise undefined behavior. It is not really necessary for this example, but it is a common pitfall when dealing with code that emulates the behavior of Java.

If the archive fails to generate, or the compilation claims the library's functions are undefined or missing, run `cmake --build build --target clean` to delete the failed archive, then retry the process.

Running the program should output:
```shell
$ ./a.out
Seed 262 has a Mushroom Fields biome at block position (0, 0).
```

### Biome Generation in a Range

We can also generate biomes for an area or volume using `genBiomes()`. This will utilize whatever optimizations are available for the generator, which can be much faster than generating each position individually. (The layered generators for versions up to 1.17 will benefit significantly more from this than the noise-based ones.)

Before we can generate the biomes for an area or volume, we need to define the bounds with a `Range` structure and allocate the necessary buffer using `allocCache()`. The `Range` is described by a scale, position, and size, where each cell inside the `Range` represents an amount of `scale` blocks in the horizontal axes. The vertical direction is treated separately and always follows the biome coordinate scaling of 1:4, except for when `scale == 1`, in which case the vertical scaling is also 1:1.

The only supported values for `scale` are 1, 4, 16, 64, and (for the Overworld) 256. For versions up to 1.17, the scale is matched to an appropriate biome layer and will influence the biomes that can generate.

```C
// generate an image of the world
#include "generator.h"
#include "util.h"

int main()
{
    Generator g;
    setupGenerator(&g, MC_1_18, LARGE_BIOMES);

    uint64_t seed = 123LL;
    applySeed(&g, DIM_OVERWORLD, seed);

    Range r;
    // 1:16, a.k.a. horizontal chunk scaling
    r.scale = 16;
    // Define the position and size for a horizontal area:
    r.x = -60, r.z = -60;   // position (x,z)
    r.sx = 120, r.sz = 120; // size (width,height)
    // Set the vertical range as a plane near sea level at scale 1:4.
    r.y = 15, r.sy = 1;

    // Allocate the necessary cache for this range.
    int *biomeIds = allocCache(&g, r);

    // Generate the area inside biomeIds, indexed as:
    // biomeIds[i_y*r.sx*r.sz + i_z*r.sx + i_x]
    // where (i_x, i_y, i_z) is a position relative to the range cuboid.
    genBiomes(&g, biomeIds, r);

    // Map the biomes to an image buffer, with 4 pixels per biome cell.
    int pix4cell = 4;
    int imgWidth = pix4cell*r.sx, imgHeight = pix4cell*r.sz;
    unsigned char biomeColors[256][3];
    initBiomeColors(biomeColors);
    unsigned char *rgb = (unsigned char *) malloc(3*imgWidth*imgHeight);
    biomesToImage(rgb, biomeColors, biomeIds, r.sx, r.sz, pix4cell, 2);

    // Save the RGB buffer to a PPM image file.
    savePPM("map.ppm", rgb, imgWidth, imgHeight);

    // Clean up.
    free(biomeIds);
    free(rgb);

    return 0;
}
```

### Structure Generation

The generation of structures can usually be regarded as a two-stage process: generation attempts and biome checks. For most structures, Minecraft divides the world into a grid of regions (usually 32x32 chunks) and performs one generation attempt in each. We can use `getStructurePos()` to get the position of such a generation attempt, and then test whether a structure will actually generate there with `isViableStructurePos()`; however, this is more expensive to compute (requiring many microseconds instead of nanoseconds).

Note: some structures (in particular desert pyramids, jungle temples, and woodland mansions) in 1.18 no longer depend solely on the biomes and can also fail to generate based on the surface height near the generation attempt. Currently, cubiomes does not do these block-level world generation checks, and may therefore yield false positive positions. See also [#19](https://github.com/xpple/cubiomes/issues/19).

```C
// find a seed with a certain structure at the origin chunk
#include "finders.h"
#include <stdio.h>

int main()
{
    int structType = Outpost;
    int mc = MC_1_18;

    Generator g;
    setupGenerator(&g, mc, 0);

    uint64_t lower48;
    for (lower48 = 0; ; lower48++)
    {
        // The structure position depends only on the region coordinates and
        // the lower 48-bits of the world seed.
        Pos p;
        if (!getStructurePos(structType, mc, lower48, 0, 0, &p))
            continue;

        // Look for a seed with the structure at the origin chunk.
        if (p.x >= 16 || p.z >= 16)
            continue;

        // Look for a full 64-bit seed with viable biomes.
        uint64_t upper16;
        for (upper16 = 0; upper16 < 0x10000; upper16++)
        {
            uint64_t seed = lower48 | (upper16 << 48);
            applySeed(&g, DIM_OVERWORLD, seed);
            if (isViableStructurePos(structType, &g, p.x, p.z, 0))
            {
                printf("Seed %" PRId64 " has a Pillager Outpost at (%d, %d).\n",
                    (int64_t) seed, p.x, p.z);
                return 0;
            }
        }
    }
}
```

### Versioned Terrain Features

The `terrain_features.h` API adds chunk-scoped queries for a seed without
loading or modifying a world save:

```C
#include "terrain_features.h"

Generator g;
setupGenerator(&g, MC_1_17_1, 0);
applySeed(&g, DIM_OVERWORLD, 6512112982729996127ULL);

NaturalTreeCandidate trees[64];
NaturalStructure structures[8];
size_t treeCount, structureCount;
getChunkNaturalTreeCandidates(&g, 16, 0, trees, 64, &treeCount);
// Returns FEATURE_PARTIAL because only the documented structure types have
// bounds support.
getChunkNaturalStructures(&g, 16, 0, structures, 8, &structureCount);

uint8_t caveMask[4096]; // 16 * 16 * 128 bits
getChunkCaveCarvingMask(&g, 16, 0, 0, 127,
    caveMask, sizeof(caveMask));
```

These queries intentionally expose their accuracy instead of presenting
estimated data as final block state:

| Data | Accuracy |
| --- | --- |
| Structure start and type | Exact for six supported 1.17.1 structure types; the query returns `FEATURE_PARTIAL` |
| Structure bounds | Approximate starting-template bounds; not the full jigsaw structure |
| First 1.17.1 tree-like vegetation candidate | Exact decorator X/Z and type; approximate Y |
| First accepted 1.21.1 candidate per placed feature | Exact decorator X/Z and type; surface Y comes from the caller |
| Later tree-like vegetation candidates | Approximate because preceding feature generation consumes terrain-dependent random values |
| Cave mask | Exact cave/canyon path RNG and geometry before terrain checks |

The 1.21.1 query follows the vegetation-step Xoroshiro stream, global placed-
feature indexes, a 3x3 chunk surface-biome feature union, and per-candidate
biome placement checks. Jungle bushes, huge mushrooms, mangroves, cherry trees, and
bamboo have distinct candidate types and can be filtered when only ordinary
trees are needed. Tree queries return `FEATURE_PARTIAL` for biomes whose
vegetation pipeline is not implemented. The cave mask is a
candidate mask, not a final `cave_air` block map. Vanilla
can reject an entire carving region when it finds fluid, reject individual
materials, place lava at Y=10 and below, and later overwrite blocks. Lakes,
dungeons, and structures can also place `cave_air` independently. Reproducing
those final states requires block-level terrain generation, which remains out
of scope for cubiomes.

### Quad-Witch-Huts

A commonly desired feature is Quad-Witch-Huts or similar multi-structure clusters. To test for these types of seeds, we can look a little deeper into how the generation attempts are determined. Notice that the positions depend only on the structure type, region coordinates, and the lower 48 bits of the seed. Also, once we have found a seed with the desired generation attempts, we can move them around by transforming the 48-bit seed using `moveStructure()`. This means there is a set of seed bases that can function as a starting point to generate all other seeds with similar structure placement.

The function `searchAll48()` can be used to find a complete set of 48-bit seed bases for a custom criterion. Given that in general, it can take a very long time to check all 2^48 seeds (days or weeks), the function provides some functionality to save the results to disk which can be loaded again using `loadSavedSeeds()`. Luckily, it is possible in some cases to reduce the search space even further: for Swamp Huts and structures with a similar structure configuration, there are only a handful of constellations where the structures are close enough together to run simultaneously. Conveniently, these constellations differ uniquely at the lower 20 bits. (This is hard to prove, or at least I haven't found a rigorous proof that doesn't rely on brute forcing.) By specifying a list of lower 20-bit values, we can reduce the search space to the order of 2^28, which can be checked in a reasonable amount of time.

```C
// find seeds with a quad-witch-hut about the origin
#include "quadbase.h"
#include <stdio.h>

int check(uint64_t s48, void *data)
{
    const StructureConfig sconf = *(const StructureConfig*) data;
    return isQuadBase(sconf, s48 - sconf.salt, 128);
}

int main()
{
    int styp = Swamp_Hut;
    int mc = MC_1_18;
    uint64_t basecnt = 0;
    uint64_t *bases = NULL;
    int threads = 8;
    Generator g;

    StructureConfig sconf;
    getStructureConfig(styp, mc, &sconf);

    printf("Preparing seed bases...\n");
    // Get all 48-bit quad-witch-hut bases, but consider only the best 20-bit
    // constellations where the structures are the closest together.
    int err = searchAll48(&bases, &basecnt, NULL, threads,
        low20QuadIdeal, 20, check, &sconf);

    if (err || !bases)
    {
        printf("Failed to generate seed bases.\n");
        exit(1);
    }

    setupGenerator(&g, mc, 0);

    uint64_t i;
    for (i = 0; i < basecnt; i++)
    {
        // The quad bases by themselves have structures in regions (0,0)-(1,1)
        // so we can move them by -1 regions to have them around the origin.
        uint64_t s48 = moveStructure(bases[i] - sconf.salt, -1, -1);

        Pos pos[4];
        getStructurePos(styp, mc, s48, -1, -1, &pos[0]);
        getStructurePos(styp, mc, s48, -1,  0, &pos[1]);
        getStructurePos(styp, mc, s48,  0, -1, &pos[2]);
        getStructurePos(styp, mc, s48,  0,  0, &pos[3]);

        uint64_t high;
        for (high = 0; high < 0x10000; high++)
        {
            uint64_t seed = s48 | (high << 48);
            applySeed(&g, DIM_OVERWORLD, seed);

            if (isViableStructurePos(styp, &g, pos[0].x, pos[0].z, 0) &&
                isViableStructurePos(styp, &g, pos[1].x, pos[1].z, 0) &&
                isViableStructurePos(styp, &g, pos[2].x, pos[2].z, 0) &&
                isViableStructurePos(styp, &g, pos[3].x, pos[3].z, 0))
            {
                printf("%" PRId64 "\n", (int64_t) seed);
            }
        }
    }

    free(bases);
    return 0;
}
```

### Strongholds and Spawn

Strongholds, as well as the world spawn point, actually search until they find a suitable location, rather than checking a single spot like most other structures. This causes them to be particularly slow to find. Furthermore, the positions of strongholds have to be generated in a certain order, which can be done in iteratively with `initFirstStronghold()` and `nextStronghold()`. For the world spawn, the exact coordinate is found after a search for a grass or podzol block prior to 1.18, or for any top-solid nonwaterlogged block in 1.18+. This library cannot model individual blocks, so the search relies on heuristics such as biomes and climate-dependent world heights. Alternatively, we can simply use `estimateSpawn()` and terminate the search after the first biome/climate check under the assumption that grass/a top-solid nonwaterlogged block is nearby.

```C
// find spawn and the first N strongholds
#include "finders.h"
#include <stdio.h>

int main()
{
    int mc = MC_1_18;
    uint64_t seed = 3055141959546LL;

    // Only the first stronghold has a position that can be estimated
    // (+/-112 blocks) without biome check.
    StrongholdIter sh;
    Pos pos = initFirstStronghold(&sh, mc, seed);

    printf("Seed: %" PRId64 "\n", (int64_t) seed);
    printf("Estimated position of first stronghold: (%d, %d)\n", pos.x, pos.z);

    Generator g;
    setupGenerator(&g, mc, 0);
    applySeed(&g, DIM_OVERWORLD, seed);

    pos = getSpawn(&g);
    printf("Spawn: (%d, %d)\n", pos.x, pos.z);

    int i, N = 12;
    for (i = 1; i <= N; i++)
    {
        if (nextStronghold(&sh, &g) <= 0)
            break;
        printf("Stronghold #%-3d: (%6d, %6d)\n", i, sh.pos.x, sh.pos.z);
    }

    return 0;
}
```
