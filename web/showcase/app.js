const $ = (id) => document.getElementById(id);
const data = window.results;
let cube, subset, metric, runs, names;
const player = $("video");
const colors = ["#254de1", "#b45125", "#7951bd"];
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
function quantile(a, q) {
  const b = [...a].sort((x, y) => x - y),
    i = (a.length - 1) * q,
    j = Math.floor(i);
  return b[j] + (b[Math.ceil(i)] - b[j]) * (i - j);
}
function controls(el, labels, change) {
  el.replaceChildren();
  labels.forEach((label, i) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.setAttribute("aria-pressed", i === 0);
    b.onclick = () => {
      for (const c of el.children) c.setAttribute("aria-pressed", c === b);
      change(i);
    };
    el.append(b);
  });
}
const integer = (n) => n.toLocaleString("en-US");
function table(id, rows) {
  $(id).innerHTML = `<thead><tr><th scope="col">Metric</th>${runs
    .map((r) => `<th scope="col">${r.comparison}<br>${integer(r.envs)}</th>`)
    .join("")}</tr></thead><tbody>${rows
    .map(
      ([label, ...values]) =>
        `<tr><td>${label}</td>${values
          .map((v) => `<td>${v}</td>`)
          .join("")}</tr>`
    )
    .join("")}</tbody>`;
}
function chart(id, series, label, fmt, axis, bars = false) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight,
    l = w < 400 ? 38 : 48,
    r = w - 14,
    top = 17,
    bottom = h - 34;
  const all = series.flatMap((a) => a.map((pair) => pair[1]));
  const span = Math.max(...all) - Math.min(0, ...all);
  const scale = 10 ** Math.floor(Math.log10(span / 4));
  const step =
    [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((n) => n * scale >= span / 5) *
    scale;
  const min = Math.floor(Math.min(...all, 0) / step) * step,
    max = Math.ceil(Math.max(...all) / step) * step;
  const extent = Math.max(...series.map((a) => a.at(-1)[0]));
  const last =
      axis === "min"
        ? Math.ceil(extent / 60) * 60
        : axis === "s"
        ? Math.ceil(extent / 2) * 2
        : extent,
    x = (t) => l + (r - l) * (bars ? (t - 0.5) / last : t / last),
    y = (v) => bottom - ((bottom - top) * (v - min)) / (max - min);
  let html = `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true" fill="#586b82">`;
  for (let val = min; val <= max + 0.00001; val += step) {
    html += `<path stroke="#d8e0e8" d="M${l} ${y(val)}H${r}"/><text x="${
      l - 9
    }" y="${y(val) + 4}" text-anchor="end">${+val.toFixed(2)}${
      axis === "s" ? "%" : ""
    }</text>`;
  }
  const count =
    axis === "s" ? (last <= 7 ? last : Math.ceil(last / 2)) : w < 390 ? 4 : 5;
  const ticks = bars
    ? series[0].map((a) => a[0])
    : Array.from({ length: count + 1 }, (_, i) => (last * i) / count);
  for (const t of ticks)
    html += `<text x="${x(t)}" y="${h - 8}" text-anchor="${
      t === last && !bars ? "end" : "middle"
    }">${
      bars
        ? String(t).padStart(2, "0")
        : +t.toFixed(1) + (axis === "s" ? "s" : "")
    }</text>`;
  const bw = ((r - l) / last) * 0.26;
  for (const [j, c] of colors.entries()) {
    if (bars) {
      for (const [t, v] of series[j])
        html += `<rect x="${x(t) + (j - 1.5) * bw}" y="${y(v)}" width="${
          bw - 1
        }" height="${bottom - y(v)}" rx="1.6" fill="${c}"/>`;
    } else
      html += `<path d="${series[j]
        .map(
          ([t, v], i) =>
            (i ? "L" : "M") + x(t).toFixed(2) + " " + y(v).toFixed(2)
        )
        .join(
          ""
        )}" fill="none" stroke="${c}" stroke-width="2.5" stroke-linejoin="round" stroke-dasharray="${
        ["none", "6 4", "10 3 2 3"][j]
      }"/>`;
  }
  el.innerHTML =
    html +
    `<g visibility="hidden"><path stroke="#667993" stroke-dasharray="3 3" d="M0 ${top}V${bottom}"/>${colors
      .map((c) => `<circle r="4" fill="${c}" stroke="white"/>`)
      .join("")}</g></svg><div class="tip" hidden></div>`;
  const g = el.querySelector("g"),
    tip = el.lastElementChild;
  const positions = [
    ...new Set(series.flatMap((a) => a.map((row) => row[0]))),
  ].sort((a, b) => a - b);
  let idx = positions.length - 1;
  function show(i) {
    idx = Math.max(0, Math.min(positions.length - 1, i));
    const t = positions[idx],
      px = x(t);
    g.setAttribute("transform", `translate(${px},0)`);
    g.setAttribute("visibility", "visible");
    const lines = series.map((a, k) => {
      const dot = g.children[k + 1];
      const name = names[k];
      if (t < a[0][0] || t > a.at(-1)[0]) {
        dot.setAttribute("visibility", "hidden");
        return `<span>${name}　${t < a[0][0] ? "No data" : "Ended"}</span>`;
      }
      const [at, v] = a.reduce((b, r) =>
        Math.abs(r[0] - t) < Math.abs(b[0] - t) ? r : b
      );
      dot.removeAttribute("visibility");
      dot.setAttribute("cy", y(v));
      dot.setAttribute("cx", bars ? (k - 1) * bw : x(at) - px);
      return `<span>${name}　${fmt(v)}${
        axis === "min" ? ` · ${at.toFixed(1)}  min` : ""
      }</span>`;
    });
    tip.hidden = false;
    tip.innerHTML = label(t) + lines.join("");
    tip.style.left =
      Math.max(
        0,
        Math.min(
          w - tip.offsetWidth,
          px > w * 0.53 ? px - tip.offsetWidth - 12 : px + 12
        )
      ) + "px";
  }
  function hide() {
    tip.hidden = true;
    g.setAttribute("visibility", "hidden");
  }
  el.tabIndex = 0;
  el.setAttribute("aria-label", axis + ", use the arrow keys to inspect values");
  tip.setAttribute("aria-live", "polite");
  el.onpointermove = el.onpointerdown = (ev) => {
    const p = ev.clientX - el.getBoundingClientRect().left;
    show(
      positions.reduce(
        (best, time, i) =>
          Math.abs(x(time) - p) < Math.abs(x(positions[best]) - p) ? i : best,
        0
      )
    );
  };
  el.onpointerleave = el.onblur = hide;
  el.onfocus = () => {
    if (tip.hidden) show(idx);
  };
  el.onkeydown = (e) => {
    if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      show(idx + (e.key === "ArrowLeft" ? -1 : 1));
    } else if (e.key === "Escape") hide();
  };
}
function compare() {
  const key = cube
    ? ["", "holdout", "common"][subset]
    : ["nominal", "combined"][subset];
  const groups = runs.map((r) => r.cases.filter((c) => !key || c[0] === key));
  const n = groups[0].length;
  const row = (name, fn) => [name, ...groups.map(fn)];
  if (cube) {
    const times = groups.map((a) =>
      a.filter((c) => c[3] > 0).map((c) => c[3] / 50)
    );
    table("benchmark", [
      row("Successful cases", (_, i) => `${times[i].length}/${n}`),
      row("Mean time", (_, i) => mean(times[i]).toFixed(3) + " s"),
      row("P95 time", (_, i) => quantile(times[i], 0.95).toFixed(3) + " s"),
      row(
        "Completed within 2 s",
        (_, i) =>
          +((100 * times[i].filter((t) => t <= 2).length) / n).toFixed(1) + "%"
      ),
      row(
        "Direct hold",
        (a) =>
          +(
            (100 * a.filter((c) => c[3] > 0 && c[3] - c[2] === 12).length) /
            n
          ).toFixed(1) + "%"
      ),
      row("Slowest success", (_, i) => Math.max(...times[i]).toFixed(2) + " s"),
    ]);
    const end = Math.min(14, Math.ceil(Math.max(...times.flat())));
    chart(
      "distribution",
      times.map((a) =>
        Array.from({ length: end * 50 + 1 }, (_, i) => [
          i / 50,
          (100 * a.filter((t) => t <= i / 50).length) / n,
        ])
      ),
      (t) => `${t.toFixed(2)} s completion`,
      (v) => +v.toFixed(1) + "%",
      "s"
    );
    $("distNote").textContent =
      "The x-axis is time; the y-axis is the share of all cases completed successfully. Time statistics include successful cases only.";
    const paired = groups.slice(1).map((a, i) => {
      const delta = a.flatMap((c, j) =>
        c[3] > 0 && groups[0][j][3] > 0 ? [c[3] - groups[0][j][3]] : []
      );
      return `Compared with ${names[i + 1]}, among the ${
        delta.length
      } cases completed by both, MotrixLab was faster in ${delta.filter((d) => d > 0).length}, tied in ${
        delta.filter((d) => d === 0).length
      } cases.`;
    });
    $("takeaway").textContent = paired.join("");
  } else {
    const avg = (a, i) =>
      a.reduce((s, c) => s + c[3] * c[i], 0) / a.reduce((s, c) => s + c[3], 0);
    table("benchmark", [
      row("Completed trajectories", (a) => `${a.filter((c) => c[2]).length}/${n}`),
      row("Tracking steps", (a) => integer(a.reduce((s, c) => s + c[3], 0))),
      row("Mean position error", (a) => avg(a, 4).toFixed(2)),
      row("Maximum position error", (a) => Math.max(...a.map((c) => c[6])).toFixed(2)),
      row("Mean shaft error", (a) => avg(a, 5).toFixed(2) + "°"),
      row(
        "Maximum shaft error",
        (a) => Math.max(...a.map((c) => c[7])).toFixed(2) + "°"
      ),
    ]);
    chart(
      "distribution",
      groups.map((a) => a.map((c, i) => [i + 1, c[4]])),
      (t) => `Trajectory  ${String(t).padStart(2, "0")}`,
      (v) => v.toFixed(2) + " mm",
      "Trajectory index",
      true
    );
    $("distNote").textContent =
      "Mean position error per trajectory (mm); lower is better. Values are weighted by executed tracking steps.";
    $("takeaway").textContent =
      groups
        .map((a, i) => {
          const fail = a.filter((c) => !c[2]);
          return fail.length
            ? `${names[i]} incomplete trajectories ${fail
                .map((c) => c[1].slice(-2))
                .join("、")}`
            : "";
        })
        .filter(Boolean)
        .join("；") + "。Position error is in mm; shaft error is in degrees.";
  }
}
const duration = (seconds) => {
  const s = Math.round(seconds);
  return [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
};
function performanceBars() {
  const barNames = [
    ["MotrixLab", ""],
    ["MJLab", "Same samples"],
    ["MJLab", "Same iterations"],
  ];
  const bars = [
    ["Training time ", "h:mm:ss", (r) => r.seconds, duration],
    [
      "Throughput",
      "steps / s",
      (r) => r.samples / r.seconds,
      (n) => integer(Math.round(n)),
    ],
    [
      "PPO iteration speed",
      "iter/s",
      (r) => r.iterations / r.seconds,
      (n) => n.toFixed(3),
    ],
    ["Peak GPU memory", "GiB", (r) => r.peakMiB / 1024, (n) => n.toFixed(2)],
  ];
  $("bars").innerHTML = bars
    .map(([title, unit, get, fmt]) => {
      const values = runs.map(get);
      return `<div><h3>${title}<small>${unit}</small></h3>${values
        .map(
          (v, i) =>
            `<div class="barColumn" aria-label="${names[i]} ${fmt(v)}"><span><strong>${
              barNames[i][0]
            }</strong><em>${barNames[i][1]}</em><small>${integer(
              runs[i].envs
            )}</small></span><i style="--fraction:${
              v / Math.max(...values)
            }"></i><b>${fmt(v)}</b></div>`
        )
        .join("")}</div>`;
    })
    .join("");
  $("measureLabel").textContent = "Measurement protocol";
  $("measureNote").textContent =
    "All three runs were trained serially on the same machine. CPU core count is a host specification, not dedicated training cores. GPU memory is converted from the 49,140 MiB driver report. Training time includes startup and compilation. MotrixLab is timed from run directory creation to the final training log; MJLab is timed from process start to exit. Throughput and iteration speed divide total samples and iterations by elapsed time. GPU memory is sampled every 250 ms and the maximum is reported.";
}
function learn() {
  const name =
    metric === 0 ? "Episode return" : cube ? "Goals per episode" : "Episode length (steps)";
  $("wallHeading").textContent = "Wall-clock time (min) and" + name;
  $("iterHeading").textContent = "Training iterations and" + name;
  for (const [id, wall] of [
    ["wallLearning", true],
    ["learning", false],
  ])
    chart(
      id,
      runs.map((r) =>
        r.training.map((a) => [wall ? a[1] / 60 : a[0], a[metric + 2]])
      ),
      (t) => (wall ? `Time  ${t.toFixed(1)} min` : `Iteration  ${t} `),
      (v) => v.toFixed(2),
      wall ? "min" : "Iterations"
    );
  $("trainingNote").textContent =
    "Every 10 iterations shows the recent 50-iteration mean. Curves stop when each run ends. Hover, tap, or use the arrow keys to inspect values.";
}
function draw() {
  compare();
  learn();
}
function render() {
  cube = location.hash === "#cube";
  subset = metric = 0;
  const task = cube ? "cube" : "pen";
  runs = data[task].runs;
  names = runs.map((r,i) => i ? `MJLab · ${r.comparison}` : r.label);
  document
    .querySelectorAll(".legend")
    .forEach(
      (el) =>
        (el.innerHTML = names
          .map((n, i) => `<span>${n}　${integer(runs[i].envs)} × ${integer(runs[i].iterations)}</span>`)
          .join(""))
    );
  performanceBars();
  document.body.dataset.task = task;
  document
    .querySelectorAll("button[data-task]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.task === task));
  $("title").textContent = cube ? "Cube Reorientation" : "Multi-axis Pen Spin";
  $("run").textContent = cube ? "APPO / GRU 256" : "APPO / trajectory tracking";
  $("intro").textContent = cube
    ? "Rotate the cube to the target orientation and hold it for 13 consecutive control steps."
    : "The wrist is fixed while five fingers hand off the pen. The cyan translucent pen shows the reference position and axis. Watch the flip and finger handoff around 9–11 s.";
  const successful = runs[0].cases.filter((c) => c[3] > 0);
  const clips = (group, label) => {
    const rows = runs[0].cases.filter((c) => c[0] === group);
    return [rows.filter((c) => c[2]).length, `/ ${rows.length}`, label];
  };
  $("figures").innerHTML = (
    cube
      ? [
          [String(successful.length), "/ 200", "Fixed cases completed"],
          [
            mean(successful.map((c) => c[3] / 50)).toFixed(3),
            "s",
            "Mean successful completion time",
          ],
        ]
      : [
          clips("nominal", "Nominal trajectories"),
          clips("combined", "Combined trajectories"),
        ]
  )
    .map(([v, u, l]) => `<div><b>${v}</b><i>${u}</i><small>${l}</small></div>`)
    .join("");
  player.pause();
  player.poster = `showcase/${task}.jpg?v=1228aligned`;
  player.src = $("movieLink").href = `showcase/${task}.mp4?v=1228aligned`;
  player.load();
  $("play").hidden = false;
  $("movieLabel").textContent = cube
    ? "MotrixLab · Iteration  3,000  · EMA 0.40"
    : "MotrixLab · Iteration  2,000  · Trajectory  07";
  $("evalTitle").textContent = cube ? "Fixed-target completion" : "Multi-axis trajectory tracking";
  controls(
    $("filters"),
    cube ? ["All 200", "Holdout 100", "Common 100"] : ["Nominal", "Combined"],
    (i) => {
      subset = i;
      compare();
    }
  );
  controls(
    $("metrics"),
    cube ? ["Episode return", "Goals per episode"] : ["Episode return", "Episode length (steps)"],
    (i) => {
      metric = i;
      learn();
    }
  );
  $("protocol").textContent = cube
    ? "MotrixLab uses EMA 0.40; both MJLab runs use 0.30. All three policies start from the same initial states, with the same target orientations and at least 90° initial error. Each case gets one 14-second attempt. At 50 Hz, success requires error below 0.2 rad for 13 consecutive steps. Thirteen in-threshold steps after first entry count as direct hold."
    : "MotrixLab uses adaptive sampling kernel K=5 and a pen-axis torque limit during training. Recipe 03 contains nine trajectories and 8,918 control steps. Combined perturbation applies a 10 mm initial slide, 10° roll, and freezes three joint targets for five steps from frame 100. A position error above 50 mm or shaft error at 60° is a failure. The two engines sample at their native simulation steps; frame-by-frame phase equivalence was not verified.";
  const row = (name, fn) => [name, ...runs.map(fn)];
  const configRow = (name, values, differs = false) =>
    `<tr><th scope="row">${name}</th>${values
      .map((value, i) => `<td${differs && i > 0 && value !== values[0] ? ' class="diff"' : ''}>${value}</td>`)
      .join("")}</tr>`;
  const configRows = cube
    ? [
        configRow("Task", ["WujiHand2_Reorient", "WujiHand2_Reorient", "WujiHand2_Reorient"]),
        configRow("Reference targets", ["Fixed world-target set", "Fixed world-target set", "Fixed world-target set"]),
        configRow("Control frequency", runs.map(() => "50 Hz")),
        configRow("Physics frequency", runs.map((r) => `${r.physicsHz} Hz`), true),
        configRow("Environments", runs.map((r) => integer(r.envs)), true),
        configRow("Iterations", runs.map((r) => integer(r.iterations))),
        configRow("Control steps per iteration", runs.map((r) => integer(r.stepsPerEnv))),
        configRow("Training algorithm", ["APPO", "PPO", "PPO"], true),
        configRow("Action EMA", runs.map((r) => r.emaAlpha.toFixed(2)), true),
        configRow("Random seed", runs.map((r) => r.seed), true),
      ]
    : [
        configRow("Task", ["WujiHand2_PenSpin", "WujiHand2_PenSpin", "WujiHand2_PenSpin"]),
        configRow("Reference trajectory", ["03 · continuous_multi_axis", "03 · continuous_multi_axis", "03 · continuous_multi_axis"]),
        configRow("Control frequency", runs.map(() => "50 Hz")),
        configRow("Physics frequency", runs.map((r) => `${r.physicsHz} Hz`), true),
        configRow("Environments", runs.map((r) => integer(r.envs)), true),
        configRow("Iterations", runs.map((r) => integer(r.iterations))),
        configRow("Control steps per iteration", runs.map((r) => integer(r.stepsPerEnv))),
        configRow("Training algorithm", ["APPO", "PPO", "PPO"], true),
        configRow("Adaptive sampling kernel K", runs.map((r) => r.adaptiveSamplingKernelSize), true),
        configRow("Actor pen-pose history", ["3 frames", "—", "—"], true),
        configRow("Random seed", runs.map((r) => r.seed), true),
      ];
  $("configCompare").innerHTML = `<thead><tr><th scope="col">Configuration</th>${runs
    .map((r) => `<th scope="col">${r.comparison}<br>${integer(r.envs)} env</th>`)
    .join("")}</tr></thead><tbody>${configRows.join("")}</tbody>`;
  table("settings", [
    row("Framework", (r) => r.label),
    row(cube ? "EMA coefficient" : "Sampling kernel K", (r) => cube ? r.emaAlpha.toFixed(2) : r.adaptiveSamplingKernelSize),
    row("Physics backend", (_, i) => (i ? "MuJoCo Warp" : "MotrixSim")),
    row("Training algorithm", (_, i) => (i ? "PPO" : "APPO")),
    row("Physics frequency", (r) => r.physicsHz + " Hz"),
    row("Iterations", (r) => integer(r.iterations)),
    row("Samples (100M)", (r) => (r.samples / 1e8).toFixed(3)),
    row("Final-100 return", (r) => r.return100.toFixed(2)),
    row(cube ? "Goals per episode" : "Episode length", (r) => r.secondary100.toFixed(2)),
    row("Training seed", (r) => r.seed),
  ]);
  $("budgetNote").textContent = `MotrixLab is the reference. The same-sample MJLab run uses 4,096 environments and ${integer(runs[0].iterations)} iterations. The same-iteration run retains the official ${integer(runs[2].envs)} environments and aligns only the iteration count; its sample count is ${runs[2].samples/runs[0].samples} times the reference.`;
  $("sources").textContent = `wuji-mjlab v2026.12.25 · All three runs use 50 Hz control。${
    cube
      ? `In MotrixLab continuous cube evaluation, 64 environments completed an average of ${data.cube.continuousMotrixLab.goals_per_env.toFixed(
          2
        )} goals per 50 s, with ${data.cube.continuousMotrixLab.terminations_total} early terminations.`
      : "The same nine trajectories are used; scoring stops at the first failure."
  } Final-100 metrics come from each training log.`;
  draw();
}
for (const btn of document.querySelectorAll("button[data-task]"))
  btn.onclick = () => {
    history.replaceState(null, "", "#" + btn.dataset.task);
    render();
  };
$("jump").onclick = (e) => {
  e.preventDefault();
  $("performance").scrollIntoView();
};
$("play").onclick = () =>
  player.play().catch(() => {
    if (player.error) $("movieLabel").textContent = "Playback unavailable; download the video instead";
  });
player.onplay = () => {
  $("play").hidden = true;
};
player.onpause = () => {
  $("play").hidden = false;
};
window.addEventListener("hashchange", render);
render();
new ResizeObserver(draw).observe($("learning"));
