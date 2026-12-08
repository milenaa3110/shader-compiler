#!/usr/bin/env python3
"""IP1 board runner: times every variant of a bundle (build_bundle.py).

Runs from inside the unpacked bundle on the board and needs nothing but
python3, the bundle and its spirv_vulkan_host (build_vk_host.sh). For every
variant in manifest.json and every size it measures these modes:
  scalar, packet   the variant's .rv (--packet-mode), OMP_NUM_THREADS threads
  vulkan           spirv_vulkan_host with the variant's .vert/.frag.spv
  vulkan-rb        the same, plus reading every frame back into host memory
                   (--readback): the cost when the CPU consumes the image,
                   which the RISC-V path always has in memory anyway
  vulkan-glsl      the same host with the GLSL baseline: the variant's source
                   as plain GLSL through glslangValidator (<name>.glsl.*.spv)
  vulkan-glslopt   the same + spirv-opt -O (<name>.glslopt.*.spv)
all at the same size, frame count and vertex count.

Phases (T1.9): every frame line also carries non-overlapping per-phase
wall-clock times — RISC-V: vertex, clear, setup (incl. binning), raster
(incl. FS); Vulkan: record, submit, wait, readback. Each gets the same
per-process median and per-mode summary as the frame time.

Method (as benchmark_pipeline.py measure()): one discarded warm-up process
per mode, then --repeats fresh processes per mode, the mode order reversed
on every other repeat. Each process prints one line per frame; the first
--warmup-frames frames of every process are dropped (the first frame pays
page faults, thread start-up and driver caches) and the process's value is
the median of the rest. The summary per mode is median/min/max over the
repeats. GPU timestamps (vulkan "device") and CPU wall clock (vulkan
"host", scalar, packet) are separate metrics and are never mixed.

Thermal control. Pilot2/3 showed an order effect: exp256@1024 packet was
~11 % slower in the repeats where it ran right after the 2-minute scalar
run than where it ran after Vulkan, while the before/after samples showed
1.6 GHz. So now:
  - a sampler thread reads every CPU's scaling_cur_freq, every thermal
    zone and every cooling device's cur_state each --sample-ms during every
    process; the trace goes to <mode>-<n>.thermal.csv next to the log and
    a summary (min/median frequency, share of samples below the maximum,
    max temperature, max cooling state) into the sample;
  - before every process the runner waits until the hottest zone is at or
    below --cool-to degrees (at most --cool-max seconds; 0 disables) and
    records the wait and the starting temperature;
  - every sample records its position in the order and the mode that ran
    before it, and the summary compares odd and even repeats per mode
    (they run in opposite orders), warning at more than --parity-warn %.
scaling_cur_freq is what cpufreq last set; a throttle below it in firmware
would not show there, which is what the cooling states are for.
Pilot5 then showed that cooling between processes is not enough: a long
full-load process throttles by itself (93 C -> 1228 MHz after 20-60 s). So
  - each mode's frame count is chosen from its short warm-up so that a
    process lasts about --max-process-s (default 10 s), between warmup + 3
    and --frames frames; the counts are recorded per workload;
  - a process during which any sampled frequency was below the maximum is
    marked "throttled"; "summary" covers all processes and
    "summary_unthrottled" only the others, and the console warns.

Every raw log is kept. results.json holds all per-frame times, the
summaries, the commands, the bundle's manifest and build_info, and the
board state (kernel, CPU, governors, temperatures before/after each
workload). It is rewritten after every workload, so a stopped run keeps
what it measured.

  Usage (on the board, in the bundle directory):
    python3 run_ip1.py [--frames 60] [--warmup-frames 5] [--repeats 5]
        [--threads N] [--sizes 256 1024] [--names a b ...]
        [--modes scalar packet vulkan vulkan-rb vulkan-glsl vulkan-glslopt]
        [--out results/<timestamp>]
        [--sample-ms 100] [--cool-to 65] [--cool-max 90] [--parity-warn 3]
        [--max-process-s 10]
"""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
NUM = r"([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)"
RV_FRAME = re.compile(r"\] frame (\d+) t=\S+\s+" + NUM + r" ms")
VK_FRAME = re.compile(r"\] frame (\d+) t=\S+\s+host " + NUM + r" ms\s+device (?:" + NUM + r" ms|n/a)")
PHASE = re.compile(r"(\w+) " + NUM)
RV_PHASES = ("vertex", "clear", "setup", "raster")
ALL_MODES = ("scalar", "packet", "vulkan", "vulkan-rb", "vulkan-glsl", "vulkan-glslopt")
VK_PHASES = ("record", "submit", "wait", "readback")
STAGES = re.compile(r"\[pipeline\] mode=(\S+) VS=(\S+) FS=(\S+) packet_width=(\d+) fallback=(\S+)")
DEVICE = re.compile(r"Vulkan device: (.*\(type=(.*)\))")


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def board_state():
    cpus = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*"), key=lambda p: int(p.name[3:]))
    temps = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        t = read(z / "temp")
        if t and t.lstrip("-").isdigit():
            temps[(read(z / "type") or z.name)] = int(t) / 1000
    return {
        "governors": {c.name: read(c / "cpufreq/scaling_governor") for c in cpus},
        "cur_freq_khz": {c.name: read(c / "cpufreq/scaling_cur_freq") for c in cpus},
        "temps_c": temps,
        "loadavg": read("/proc/loadavg"),
    }


def board_info():
    cpuinfo = read("/proc/cpuinfo") or ""
    keep = {}
    for line in cpuinfo.splitlines():
        k, _, v = line.partition(":")
        k = k.strip()
        if k in ("isa", "mmu", "uarch", "model name", "mvendorid", "marchid", "mimpid") and k not in keep:
            keep[k] = v.strip()
    return {"uname": " ".join(platform.uname()), "nproc": os.cpu_count(), "cpuinfo": keep,
            "python": sys.version.split()[0], "state_at_start": board_state()}


class Sensors:
    """The sysfs files read by the sampler, opened once per run."""
    def __init__(self):
        cpus = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*"), key=lambda p: int(p.name[3:]))
        self.freq = [c / "cpufreq/scaling_cur_freq" for c in cpus if (c / "cpufreq/scaling_cur_freq").exists()]
        maxes = [read(c / "cpufreq/cpuinfo_max_freq") for c in cpus]
        self.max_khz = max((int(m) for m in maxes if m and m.isdigit()), default=None)
        self.zones = [z / "temp" for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*"))]
        self.cooling = [d / "cur_state" for d in sorted(Path("/sys/class/thermal").glob("cooling_device*"))]

    @staticmethod
    def ints(paths):
        out = []
        for p in paths:
            v = read(p)
            if v and v.lstrip("-").isdigit():
                out.append(int(v))
        return out

    def max_temp(self):
        t = self.ints(self.zones)
        return max(t) / 1000 if t else None

    def row(self, t0):
        f, t, c = self.ints(self.freq), self.ints(self.zones), self.ints(self.cooling)
        return (round(time.monotonic() - t0, 3), min(f) // 1000 if f else None, max(f) // 1000 if f else None,
                max(t) / 1000 if t else None, max(c) if c else None)


def sample_while(sensors, period, fn):
    """Runs fn() while a thread records sensor rows every `period` s."""
    rows, stop, t0 = [], threading.Event(), time.monotonic()
    def loop():
        while not stop.is_set():
            rows.append(sensors.row(t0))
            stop.wait(period)
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    try:
        return fn(), rows
    finally:
        stop.set()
        th.join()


def thermal_summary(rows, max_khz):
    lo = [r[1] for r in rows if r[1] is not None]
    temps = [r[3] for r in rows if r[3] is not None]
    cool = [r[4] for r in rows if r[4] is not None]
    s = {"samples": len(rows)}
    if lo:
        s.update(min_freq_mhz=min(lo), median_min_freq_mhz=statistics.median(lo))
        if max_khz:
            s["below_max_share"] = sum(x < max_khz // 1000 for x in lo) / len(lo)
    if temps:
        s["max_temp_c"] = max(temps)
    if cool:
        s["max_cooling_state"] = max(cool)
    return s


def cool_down(sensors, target, limit):
    """Waits until the hottest zone is <= target degrees (at most limit s)."""
    t0 = time.monotonic()
    start = sensors.max_temp()
    if target <= 0 or limit <= 0 or start is None:
        return {"waited_s": 0.0, "start_temp_c": start}
    t = start
    while t is not None and t > target and time.monotonic() - t0 < limit:
        time.sleep(1)
        t = sensors.max_temp()
    return {"waited_s": round(time.monotonic() - t0, 1), "temp_before_c": start, "start_temp_c": t,
            "reached": t is not None and t <= target}


def run(cmd, log, env, sensors=None, period=0.1):
    t0 = time.monotonic()
    call = lambda: subprocess.run(list(map(str, cmd)), cwd=log.parent, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if sensors:
        r, rows = sample_while(sensors, period, call)
        with open(log.with_suffix(".thermal.csv"), "w") as f:
            f.write("t_s,min_freq_mhz,max_freq_mhz,max_temp_c,max_cooling_state\n")
            f.writelines(",".join("" if x is None else str(x) for x in row) + "\n" for row in rows)
    else:
        r, rows = call(), []
    elapsed = (time.monotonic() - t0) * 1000
    log.write_text("$ " + " ".join(map(str, cmd)) + "\n" + r.stdout)
    if r.returncode:
        raise RuntimeError(f"exit {r.returncode}; see {log}\n{r.stdout[-1500:]}")
    return r.stdout, elapsed, rows


def parse(out, mode, frames, warmup):
    """Per-frame times of one process, and its per-process value(s)."""
    vk = mode.startswith("vulkan")
    names = ("host", "device") + VK_PHASES if vk else ("wall",) + RV_PHASES
    series = {k: [] for k in names}
    seen = []
    for line in out.splitlines():
        m = (VK_FRAME if vk else RV_FRAME).search(line)
        if not m:
            continue
        seen.append(int(m[1]))
        if vk:
            series["host"].append(float(m[2]))
            series["device"].append(float(m[3]) if m[3] else None)
        else:
            series["wall"].append(float(m[2]))
        tail = line.partition(" phases ")[2]
        phases = {k: float(v) for k, v in PHASE.findall(tail)}
        if set(phases) != set(VK_PHASES if vk else RV_PHASES):
            raise RuntimeError(f"{mode}: frame {m[1]} has phases {sorted(phases)}; host binary too old?")
        for k, v in phases.items():
            series[k].append(v)
    if seen != list(range(frames)):
        raise RuntimeError(f"{mode}: expected frames 0..{frames - 1}, parsed {len(seen)}")
    value = {}
    for k, xs in series.items():
        steady = xs[warmup:]
        value[k] = None if any(x is None for x in steady) else statistics.median(steady)
    sample = {"frames_ms": series, "median_ms": value}
    st = STAGES.search(out)
    if st:
        sample["stages"] = dict(zip(("mode", "vs", "fs", "width", "fallback"), st.groups()))
    dv = DEVICE.search(out)
    if dv:
        sample["device"], sample["device_type"] = dv[1], dv[2]
    return sample


def check(sample, mode, width, allow_cpu_vulkan=False):
    """Refuse numbers that would not mean what the table says."""
    if mode.startswith("vulkan"):
        if sample.get("device_type") == "CPU" and not allow_cpu_vulkan:
            raise RuntimeError(f"Vulkan ran on a CPU device ({sample.get('device')}), not the GPU")
        if sample["median_ms"]["device"] is None:
            raise RuntimeError("Vulkan timestamps unavailable; device time cannot be reported")
        return
    st = sample.get("stages")
    if not st or int(st["width"]) != width or st["mode"] != mode:
        raise RuntimeError(f"{mode}: host reports {st}, bundle packet width {width}")
    # A packet run whose shaders fell back to scalar would be a scalar number
    # under the packet label (as T1.1 was before fma got a packet lowering).
    if mode == "packet" and st["fallback"] != "none":
        raise RuntimeError(f"packet: shader fell back to scalar ({st})")


def summarize(samples, key):
    xs = [s["median_ms"][key] for s in samples]
    return {"median_ms": statistics.median(xs), "min_ms": min(xs), "max_ms": max(xs), "n": len(xs)}


def parity(samples, key):
    """Odd vs even repeats run the modes in opposite orders; a gap between
    them is an order (thermal / cache) effect, not noise."""
    odd = [s["median_ms"][key] for s in samples if s["repeat"] % 2]
    even = [s["median_ms"][key] for s in samples if not s["repeat"] % 2]
    if not odd or not even:
        return None
    o, e = statistics.median(odd), statistics.median(even)
    return {"odd_median_ms": o, "even_median_ms": e, "gap_pct": 100 * (o - e) / min(o, e)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--warmup-frames", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--sizes", type=int, nargs="+")
    p.add_argument("--names", nargs="+")
    p.add_argument("--modes", nargs="+", choices=ALL_MODES,
                   default=["scalar", "packet", "vulkan", "vulkan-rb"])
    p.add_argument("--vk-host", type=Path, default=HERE / "spirv_vulkan_host")
    p.add_argument("--vk-mesh-host", type=Path, default=HERE / "spirv_vulkan_mesh_host",
                   help="Vulkan host for kind=mesh variants (T1.5)")
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-cpu-vulkan", action="store_true",
                   help="accept a CPU Vulkan device (LavaPipe); only for testing the runner off the board")
    p.add_argument("--sample-ms", type=int, default=100, help="sensor sampling period during each process")
    p.add_argument("--cool-to", type=float, default=65, help="start a process only at or below this many degrees C (0: no wait)")
    p.add_argument("--cool-max", type=float, default=90, help="longest wait for --cool-to, seconds")
    p.add_argument("--parity-warn", type=float, default=3, help="warn when odd and even repeats differ by more than this %%")
    p.add_argument("--max-process-s", type=float, default=10,
                   help="fewer frames per process (down to warmup + 3) so one process stays under this many seconds (0: always --frames)")
    a = p.parse_args()
    if a.frames <= a.warmup_frames or a.warmup_frames < 0 or a.repeats <= 0 or a.threads <= 0:
        p.error("need frames > warmup-frames >= 0, repeats > 0, threads > 0")

    manifest = json.loads((HERE / "manifest.json").read_text())
    build_info = json.loads((HERE / "build_info.json").read_text())
    width = build_info["packet_width"]
    variants = [v for v in manifest["variants"] if not a.names or v["name"] in a.names]
    if a.names and len(variants) != len(a.names):
        p.error("unknown name in --names")
    if any(m.startswith("vulkan") for m in a.modes):
        need = {a.vk_host} if any(v.get("kind", "fragment") == "fragment" for v in variants) else set()
        if any(v.get("kind") == "mesh" for v in variants):
            need.add(a.vk_mesh_host)
        for h in need:
            if not h.exists():
                p.error(f"missing {h}; run build_vk_host.sh first")
    out = (a.out or HERE / "results" / time.strftime("%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OMP_DYNAMIC="FALSE")
    sensors = Sensors()
    period = a.sample_ms / 1000
    info = board_info()
    info["sensors"] = {"freq_files": len(sensors.freq), "thermal_zones": len(sensors.zones),
                       "cooling_devices": len(sensors.cooling), "cpuinfo_max_khz": sensors.max_khz}
    governors = set(info["state_at_start"]["governors"].values()) - {None}
    if governors and governors != {"performance"}:
        print(f"WARNING: CPU governors {sorted(governors)}, not 'performance'; frequencies may vary", flush=True)
    results = {"config": vars(a) | {"vk_host": str(a.vk_host), "out": str(out)},
               "env": {"OMP_NUM_THREADS": env["OMP_NUM_THREADS"], "OMP_DYNAMIC": "FALSE"},
               "board": info, "build_info": build_info, "manifest": manifest, "workloads": {}}

    work = [(v, s) for v in variants for s in (a.sizes or v["sizes"])]
    print(f"{len(work)} workloads x {len(a.modes)} modes, {a.frames} frames "
          f"({a.warmup_frames} dropped), {a.repeats} repeats, {a.threads} threads -> {out}", flush=True)
    for i, (v, size) in enumerate(work, 1):
        n, d = v["name"], HERE / "variants" / v["name"]
        key = f"{n}@{size}"
        wdir = out / key
        wdir.mkdir(exist_ok=True)
        tex = ["--texture", v["texture"]] if v.get("texture") else []
        if v.get("ssbo"):
            tex += ["--ssbo", v["ssbo"]]
        def make_cmd(mode, frames):
            # The GLSL modes differ from "vulkan" only in the .spv pair.
            spv = {"vulkan-glsl": ".glsl", "vulkan-glslopt": ".glslopt"}.get(mode, "")
            vert, frag = d / f"{n}{spv}.vert.spv", d / f"{n}{spv}.frag.spv"
            if v.get("kind") == "mesh":
                # Mesh hosts: positional <name> <frames> <mesh-spec>; an OBJ
                # path in the manifest is relative to the bundle.
                spec = v["mesh"] if v["mesh"].startswith("icosphere:") else str(HERE / v["mesh"])
                if mode in ("scalar", "packet"):
                    return [d / f"{n}.rv", n, frames, spec, "--size", f"{size}x{size}",
                            "--packet-mode", mode, "--no-video"]
                return [a.vk_mesh_host, vert, frag, n, frames, spec,
                        "--size", f"{size}x{size}", "--no-video",
                        *(["--readback"] if mode == "vulkan-rb" else [])]
            if mode in ("scalar", "packet"):
                return [d / f"{n}.rv", "--size", f"{size}x{size}", "--frames", frames,
                        "--verts", v["verts"], "--packet-mode", mode, "--no-video", *tex]
            return [a.vk_host, vert, frag, n, frames,
                    size, size, v["verts"], "--no-video", *tex, *(["--readback"] if mode == "vulkan-rb" else [])]
        modes = [m for m in ALL_MODES if m in a.modes]
        print(f"[{i}/{len(work)}] {key}", flush=True)
        w = {"variant": n, "test": v["test"], "params": v["params"], "size": size, "verts": v.get("verts"),
             "frames": {}, "commands": {}, "state_before": board_state(), "samples": {m: [] for m in modes}}
        try:
            # The warm-up process is short (warmup + 3 frames) and sets each
            # mode's frame count: as many frames as fit in --max-process-s,
            # never more than --frames and never fewer than warmup + 3. On
            # the passively cooled board, 8 cores at full load reach 93 C and
            # drop to 1228 MHz after 20-60 s (pilot5), so a process must end
            # before that.
            probe = a.warmup_frames + 3
            for mode in modes:
                cool_down(sensors, a.cool_to, a.cool_max)
                o, _, _ = run(make_cmd(mode, probe), wdir / f"{mode}-warmup.log", env)
                s = parse(o, mode, probe, a.warmup_frames)
                check(s, mode, width, a.allow_cpu_vulkan)
                frame_ms = s["median_ms"]["host" if mode.startswith("vulkan") else "wall"]
                fit = int(a.max_process_s * 1000 / frame_ms) if a.max_process_s > 0 else a.frames
                w["frames"][mode] = max(probe, min(a.frames, fit))
                w["commands"][mode] = list(map(str, make_cmd(mode, w["frames"][mode])))
            position, previous = 0, None
            for r in range(a.repeats):
                order = modes if r % 2 == 0 else list(reversed(modes))
                for mode in order:
                    cooled = cool_down(sensors, a.cool_to, a.cool_max)
                    o, elapsed, rows = run(make_cmd(mode, w["frames"][mode]), wdir / f"{mode}-{r + 1}.log",
                                           env, sensors, period)
                    s = parse(o, mode, w["frames"][mode], a.warmup_frames)
                    check(s, mode, width, a.allow_cpu_vulkan)
                    th = thermal_summary(rows, sensors.max_khz)
                    s.update(repeat=r + 1, process_wall_ms=elapsed, position=position, after=previous,
                             cooldown=cooled, thermal=th, throttled=th.get("below_max_share", 0) > 0)
                    w["samples"][mode].append(s)
                    position, previous = position + 1, mode
        except RuntimeError as e:
            w["error"] = str(e)
            print(f"  ERROR: {e}", flush=True)
        w["state_after"] = board_state()
        w["summary"] = {}
        for mode, ss in w["samples"].items():
            if len(ss) == a.repeats:
                w["summary"][mode] = {k: summarize(ss, k) for k in ss[0]["median_ms"]}
                # The same summary over the processes that ran at full clock
                # only; "summary" keeps all of them so nothing is hidden.
                clean = [s for s in ss if not s["throttled"]]
                w.setdefault("throttled", {})[mode] = len(ss) - len(clean)
                if clean:
                    w.setdefault("summary_unthrottled", {})[mode] = {k: summarize(clean, k) for k in clean[0]["median_ms"]}
                main = "host" if mode.startswith("vulkan") else "wall"
                w.setdefault("parity", {})[mode] = parity(ss, main)
                th = [s["thermal"] for s in ss]
                w.setdefault("thermal", {})[mode] = {
                    "min_freq_mhz": min((t.get("min_freq_mhz") for t in th if t.get("min_freq_mhz") is not None), default=None),
                    "max_below_max_share": max((t.get("below_max_share", 0) for t in th), default=None),
                    "max_temp_c": max((t.get("max_temp_c") for t in th if t.get("max_temp_c") is not None), default=None),
                    "cooldown_s": sum(s["cooldown"].get("waited_s", 0) for s in ss)}
        for mode, sm in w["summary"].items():
            main_keys = ("host", "device") if mode.startswith("vulkan") else ("wall",)
            print(f"  {mode}: " + ", ".join(
                f"{k} {sm[k]['median_ms']:.4f} ms [{sm[k]['min_ms']:.4f}, {sm[k]['max_ms']:.4f}]" for k in main_keys)
                + "  | " + " ".join(f"{k} {x['median_ms']:.3f}" for k, x in sm.items() if k not in main_keys),
                flush=True)
            pr, th = w["parity"][mode], w["thermal"][mode]
            note = f"    odd/even {pr['gap_pct']:+.1f} %" if pr else "    odd/even n/a"
            if th["min_freq_mhz"] is not None:
                note += f", min freq {th['min_freq_mhz']} MHz, below max {100 * (th['max_below_max_share'] or 0):.0f} %"
            else:
                note += ", no frequency data"
            note += f", max {th['max_temp_c']} C, cooled {th['cooldown_s']:.0f} s, {w['frames'][mode]} frames"
            if w["throttled"][mode]:
                cl = w.get("summary_unthrottled", {}).get(mode)
                note += f"  WARNING: {w['throttled'][mode]}/{a.repeats} processes throttled"
                note += f" (unthrottled median {cl[main_keys[0]]['median_ms']:.4f} ms)" if cl else " (all of them)"
            if pr and abs(pr["gap_pct"]) > a.parity_warn:
                note += f"  WARNING: order effect over {a.parity_warn} %"
            print(note, flush=True)
        results["workloads"][key] = w
        (out / "results.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
    failed = [k for k, w in results["workloads"].items() if "error" in w]
    print(f"done: {out / 'results.json'}" + (f"; {len(failed)} workloads failed: {' '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
