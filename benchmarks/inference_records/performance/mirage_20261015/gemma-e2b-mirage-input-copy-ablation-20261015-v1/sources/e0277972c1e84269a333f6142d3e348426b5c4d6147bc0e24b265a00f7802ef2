"""Pure admission criteria shared by the coordinator and GPU worker."""
import math
import statistics

SHAPES = {(1536, 12288), (1536, 24576), (12288, 1536),
          (1536, 262144), (5376, 262144)}


def select_tiles(rows, target, minimum_speedup=1.1):
    selected = {}
    for row in rows:
        shape = row["k"], row["n"]
        if row["target"] != target or shape not in SHAPES or not row.get("operation_screen_passed"):
            continue
        native, candidate = (statistics.median(row[key])
                             for key in ("native_cold_us", "mirage_cold_us"))
        if not all(math.isfinite(x) and x > 0 for x in (native, candidate)):
            continue
        speedup = native / candidate
        if speedup >= minimum_speedup and speedup > selected.get(shape, {}).get("speedup", 0):
            selected[shape] = {"tile_n": row["tile_n"], "tile_k": row["tile_k"], "speedup": speedup}
    return selected
