// Court calibration: pair landmarks on a half-court diagram with clicks on one video frame,
// or let the server propose them from the painted lines, preview the fitted court over the
// frame, and send the pairs with the analysis.
window.courtCalibration = (() => {
  const q = (s) => document.querySelector(s);
  const svgNS = 'http://www.w3.org/2000/svg';
  const scale = 6, pad = 14;  // diagram pixels per foot, margin
  let templates = null, standard = 'nba', marks = {}, selected = null, markedTime = null, fitted = null;
  // source: 'manual' | 'auto' (as proposed) | 'auto, whole clip' (found by an analysis, reopened here)
  // | 'auto, adjusted' (proposed or found, then moved, added or removed)
  let source = 'manual', notice = '', dragging = null, detecting = false;

  fetch('/assets/court-template.json').then(r => r.json()).then(data => { templates = data; renderDiagram(); update(); })
    .catch(() => { q('#courtStatus').textContent = 'The court diagram could not be loaded; court calibration is unavailable.'; });

  const court = () => templates && templates[standard];
  const game = () => q('#analysisMode').value === 'one_on_one';
  const active = () => marking === 'landmarks';
  const wholeClip = () => game() && !!q('#courtAutoClip').checked;
  const onFrame = () => markedTime == null || Math.abs(preview.currentTime - markedTime) < .02;

  // The video is letterboxed inside its element (object-fit: contain); map through the shown picture.
  function picture() {
    const r = canvas.getBoundingClientRect(), vw = preview.videoWidth || 16, vh = preview.videoHeight || 9;
    const s = Math.min(r.width / vw, r.height / vh);
    return {r, vw, vh, w: vw * s, h: vh * s, x: (r.width - vw * s) / 2, y: (r.height - vh * s) / 2};
  }

  // Least-squares homography (h33 = 1) on Hartley-normalized points: court feet -> video pixels.
  function normalizer(points) {
    const cx = points.reduce((a, p) => a + p[0], 0) / points.length, cy = points.reduce((a, p) => a + p[1], 0) / points.length;
    const d = points.reduce((a, p) => a + Math.hypot(p[0] - cx, p[1] - cy), 0) / points.length || 1;
    const s = Math.SQRT2 / d;
    return [[s, 0, -s * cx], [0, s, -s * cy], [0, 0, 1]];
  }
  const mul = (a, b) => a.map((row, i) => b[0].map((_, j) => row.reduce((acc, _, k) => acc + a[i][k] * b[k][j], 0)));
  const apply = (h, p) => { const w = h[2][0] * p[0] + h[2][1] * p[1] + h[2][2];
    return w > 1e-9 ? [(h[0][0] * p[0] + h[0][1] * p[1] + h[0][2]) / w, (h[1][0] * p[0] + h[1][1] * p[1] + h[1][2]) / w] : null; };
  function inverse3(m) {
    const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
    const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, det = a * A + b * B + c * C;
    if (Math.abs(det) < 1e-12) return null;
    return [[A / det, (c * h - b * i) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [C / det, (b * g - a * h) / det, (a * e - b * d) / det]];
  }
  function solve(a, b) {  // Gaussian elimination with partial pivoting
    const n = b.length, m = a.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
      if (Math.abs(m[p][c]) < 1e-12) return null;
      [m[c], m[p]] = [m[p], m[c]];
      for (let r = 0; r < n; r++) if (r !== c) { const f = m[r][c] / m[c][c]; for (let k = c; k <= n; k++) m[r][k] -= f * m[c][k]; }
    }
    return m.map((row, i) => row[n] / row[i]);
  }
  function homography(src, dst) {
    if (src.length < 4) return null;
    const ts = normalizer(src), td = normalizer(dst);
    const s = src.map(p => apply(ts, p)), d = dst.map(p => apply(td, p));
    const ata = Array.from({length: 8}, () => Array(8).fill(0)), atb = Array(8).fill(0);
    s.forEach(([x, y], i) => {
      const [u, v] = d[i];
      for (const [row, rhs] of [[[x, y, 1, 0, 0, 0, -u * x, -u * y], u], [[0, 0, 0, x, y, 1, -v * x, -v * y], v]]) {
        for (let r = 0; r < 8; r++) { atb[r] += row[r] * rhs; for (let c = 0; c < 8; c++) ata[r][c] += row[r] * row[c]; }
      }
    });
    const h = solve(ata, atb), tdInv = h && inverse3(td);
    if (!h || !tdInv) return null;
    return mul(mul(tdInv, [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]]), ts);
  }
  function generalPosition(points) {  // some 4 points with no 3 on one line (1 sq ft)
    const area = (a, b, c) => Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
    const n = points.length;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) for (let k = j + 1; k < n; k++) for (let l = k + 1; l < n; l++) {
      const quad = [points[i], points[j], points[k], points[l]];
      if ([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]].every(([a, b, c]) => area(quad[a], quad[b], quad[c]) > 1)) return true;
    }
    return false;
  }

  function computeFit() {
    fitted = null;
    const ids = Object.keys(marks), c = court();
    if (!c || ids.length < 4) return;
    const {vw, vh} = picture();
    const src = ids.map(id => c.landmarks[id].court), dst = ids.map(id => [marks[id][0] * vw, marks[id][1] * vh]);
    if (!generalPosition(src)) { fitted = {error: 'degenerate'}; return; }
    const h = homography(src, dst);
    if (!h) { fitted = {error: 'degenerate'}; return; }
    const errors = src.map((p, i) => { const q2 = apply(h, p); return q2 ? Math.hypot(q2[0] - dst[i][0], q2[1] - dst[i][1]) : Infinity; });
    let loo = null;
    if (ids.length >= 5) {
      loo = src.map((p, i) => {
        const keep = src.filter((_, j) => j !== i);
        if (!generalPosition(keep)) return null;
        const held = homography(keep, dst.filter((_, j) => j !== i)), q2 = held && apply(held, p);
        return q2 ? Math.hypot(q2[0] - dst[i][0], q2[1] - dst[i][1]) : null;
      });
    }
    fitted = {h, ids, errors, loo, far: Math.max(...src.map(p => p[1]))};
  }

  function renderDiagram() {
    const svg = q('#courtDiagram'), c = court();
    if (!svg || !c) return;
    const half = c.length / 2, w = c.width * scale + 2 * pad, h = half * scale + 2 * pad;
    const sx = x => (x + c.width / 2) * scale + pad, sy = y => y * scale + pad;
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    svg.replaceChildren();
    const floor = document.createElementNS(svgNS, 'rect');
    Object.entries({x: pad, y: pad, width: c.width * scale, height: half * scale, class: 'court-floor'}).forEach(([k, v]) => floor.setAttribute(k, v));
    svg.append(floor);
    for (const line of c.lines) {
      const pts = line.filter(([, y]) => y <= half + .01);
      if (pts.length < 2) continue;
      const path = document.createElementNS(svgNS, 'polyline');
      path.setAttribute('points', pts.map(([x, y]) => `${sx(x)},${sy(y)}`).join(' '));
      path.setAttribute('class', 'court-line');
      svg.append(path);
    }
    const rim = document.createElementNS(svgNS, 'circle');
    Object.entries({cx: sx(c.rim[0]), cy: sy(c.rim[1]), r: 3, class: 'court-rim'}).forEach(([k, v]) => rim.setAttribute(k, v));
    svg.append(rim);
    for (const [id, mark] of Object.entries(c.landmarks)) {
      const g = document.createElementNS(svgNS, 'g');
      g.setAttribute('class', 'court-landmark');
      g.setAttribute('tabindex', '0');
      g.setAttribute('role', 'button');
      g.dataset.id = id;
      const title = document.createElementNS(svgNS, 'title');
      title.textContent = mark.label;
      const hit = document.createElementNS(svgNS, 'circle');
      Object.entries({cx: sx(mark.court[0]), cy: sy(mark.court[1]), r: 11, class: 'hit'}).forEach(([k, v]) => hit.setAttribute(k, v));
      const dot = document.createElementNS(svgNS, 'circle');
      Object.entries({cx: sx(mark.court[0]), cy: sy(mark.court[1]), r: 5, class: 'dot'}).forEach(([k, v]) => dot.setAttribute(k, v));
      g.append(title, hit, dot);
      const choose = () => { selected = id; marking = 'landmarks'; update(); };
      g.addEventListener('click', choose);
      g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); choose(); } });
      svg.append(g);
    }
    update();
  }

  function update() {
    const panel = q('#courtPanel');
    q('#markLandmarks').classList.toggle('hidden', !game());
    if (!game()) { panel.classList.add('hidden'); if (active()) marking = 'rim'; }
    q('#courtDiagram')?.querySelectorAll('.court-landmark').forEach(g => {
      g.classList.toggle('selected', g.dataset.id === selected);
      g.classList.toggle('placed', g.dataset.id in marks);
      g.setAttribute('aria-label', `${court()?.landmarks[g.dataset.id].label}${g.dataset.id in marks ? ' (marked)' : ''}`);
    });
    computeFit();
    q('#courtRemove').disabled = !(selected && selected in marks && onFrame());
    q('#courtAuto').disabled = detecting;
    q('#courtAuto').textContent = detecting ? 'Detecting…' : 'Auto-detect court';
    q('#courtStatus').textContent = statusText();
    q('#courtReturn').classList.toggle('hidden', onFrame());
    if (typeof drawBox === 'function') drawBox();
  }

  function statusText() {
    const c = court(), n = Object.keys(marks).length;
    if (!c) return '';
    if (detecting) return 'Looking for the painted court lines on this frame…';
    const lead = notice ? `${notice} ` : '';
    const pick = selected
      ? `Now click “${c.landmarks[selected].label}” on the video${selected in marks ? ', or drag its point' : ''}.`
      : 'Pick a landmark on the diagram, then click the same spot on the video.';
    if (!onFrame()) return `${lead}Court marks belong to the frame at ${markedTime.toFixed(2)} s. Return to it to see or add to them.`;
    if (n < 4) {
      const fallback = n ? ' Fewer than 4 marks are not used' : '';
      const auto = wholeClip()
        ? `${fallback || ' Without marks'}, Ballform calibrates the court automatically from frames across the clip.`
        : (fallback ? `${fallback}.` : '');
      return `${lead}${pick} ${n} of at least 4 marked (5 or more lets Ballform check the fit).${auto}`;
    }
    if (fitted?.error) return `${lead}${pick} These marks cannot define the floor yet: 4 of them must not lie on one line.`;
    // A point the fit puts behind the camera gets an infinite error (usually a swapped left/right pair).
    if (!fitted.errors.every(Number.isFinite)) return `${lead}${pick} These marks do not form a consistent view of the floor: check left/right pairs and misclicks.`;
    const rms = Math.sqrt(fitted.errors.reduce((a, e) => a + e * e, 0) / n);
    let text = `${lead}${pick}`;
    if (source === 'auto' || source === 'auto, whole clip') {
      // Proposed points all come from one fitted court, so their click and leave-one-out errors are ~0 and say nothing.
      text += ' The proposed points sit exactly on the fitted court, so there is no click error to show: judge the fit by whether the drawn lines follow the paint.';
    } else {
      text += ` Error on the ${source === 'manual' ? 'clicked' : 'marked'} points: ${rms.toFixed(1)} px RMS, ${Math.max(...fitted.errors).toFixed(1)} px max.`;
      if (!fitted.loo) text += ' With exactly 4 points the fit always passes through them, so its error cannot be checked; add a fifth.';
      else {
        const valid = fitted.loo.map((e, i) => [e, fitted.ids[i]]).filter(([e]) => e != null);
        if (valid.length) {
          const [worst, id] = valid.reduce((a, b) => (b[0] > a[0] ? b : a));
          text += ` Leaving each point out moves it by up to ${worst.toFixed(0)} px (${c.landmarks[id].label}); `
            + 'a large value is expected for a lone far landmark, but next to other marks it suggests a misclick.';
        }
      }
    }
    if (wholeClip()) text += ' These marks are used instead of the automatic whole-clip calibration.';
    if (fitted.far < c.length / 4) text += ' All marks are near the basket, so far-court distances are extrapolated; add a half-court or far-sideline landmark if one is visible.';
    return text + ' Check that the drawn lines sit on the court.';
  }

  const adjusted = () => { if (source === 'auto' || source === 'auto, whole clip') source = 'auto, adjusted'; };
  function normalized(e) {
    const {r, w, h, x, y} = picture();
    return [(e.clientX - r.left - x) / w, (e.clientY - r.top - y) / h];
  }
  function nearestMark(e) {  // a placed point within 12 screen px of the pointer
    const {r, w, h, x, y} = picture();
    let best = null, bestD = 12;
    for (const [id, [nx, ny]] of Object.entries(marks)) {
      const d = Math.hypot(r.left + x + nx * w - e.clientX, r.top + y + ny * h - e.clientY);
      if (d <= bestD) { best = id; bestD = d; }
    }
    return best;
  }

  function place(e) {
    if (!court() || detecting) return;
    if (onFrame() && Object.keys(marks).length) {
      const hit = nearestMark(e);
      if (hit) { dragging = hit; selected = hit; canvas.setPointerCapture?.(e.pointerId); update(); return; }
    }
    if (!selected) { q('#courtStatus').textContent = 'Pick a landmark on the diagram first, or drag a placed point.'; return; }
    if (!onFrame()) return;
    const [nx, ny] = normalized(e);
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
    markedTime ??= preview.currentTime;
    if (Object.keys(marks).length) adjusted();
    marks[selected] = [nx, ny];
    // Move on to the next unmarked landmark so pairs can be placed quickly.
    const ids = Object.keys(court().landmarks);
    selected = ids.slice(ids.indexOf(selected) + 1).find(id => !(id in marks)) || null;
    update();
  }

  function move(e) {
    if (!dragging) return;
    const [nx, ny] = normalized(e);
    marks[dragging] = [Math.min(1, Math.max(0, nx)), Math.min(1, Math.max(0, ny))];
    adjusted();
    update();
  }
  function release() { dragging = null; }

  function remove() {
    if (!selected || !(selected in marks) || !onFrame()) return;
    delete marks[selected];
    adjusted();
    if (!Object.keys(marks).length) { markedTime = null; source = 'manual'; notice = ''; }
    update();
  }

  // Ask the local server for landmarks fitted to the painted lines of the current frame.
  async function autoDetect() {
    const c = court(), vw = preview.videoWidth, vh = preview.videoHeight;
    if (!c || !vw || !vh || detecting) return;
    const count = Object.keys(marks).length;
    if (count && typeof confirm === 'function'
        && !confirm(`Replace the ${count} court marks with landmarks proposed for this frame?`)) return;
    const time = preview.currentTime;
    detecting = true; update();
    let result;
    try {
      const frame = document.createElement('canvas');
      frame.width = vw; frame.height = vh;
      frame.getContext('2d').drawImage(preview, 0, 0, vw, vh);
      const blob = await new Promise(resolve => frame.toBlob(resolve, 'image/jpeg', .92));
      const form = new FormData();
      form.append('frame', blob, 'frame.jpg');
      form.append('standard', standard);
      const response = await fetch(apiUrl('/api/court/detect'), {method: 'POST', body: form});
      result = await response.json().catch(() => ({}));
      if (!response.ok) result = {ok: false, reason: result.detail || `Auto-detect failed (HTTP ${response.status}).`};
    } catch (error) {
      result = {ok: false, reason: `Auto-detect failed: ${error.message || error}.`};
    }
    detecting = false;
    applyProposal(result, time);
  }

  function applyProposal(result, time) {
    const c = court();
    if (!c) return;
    if (!result?.ok) {
      notice = `Auto-detect found no usable court on this frame: ${result?.reason || 'no reason given.'} Your marks are unchanged.`;
      update();
      return;
    }
    marks = {};
    for (const {id, image} of result.points || []) if (c.landmarks[id]) marks[id] = image;
    markedTime = time; selected = null; source = 'auto';
    notice = `Auto-detect proposed ${Object.keys(marks).length} landmarks; ${Math.round(result.confidence * 100)}% of the `
      + 'court lines expected in view lie on painted lines. Check the drawn court against the paint, drag any point '
      + 'that is off, or select one on the diagram and remove it. Nothing is used until you analyze.';
    update();
  }

  function draw(ctx) {
    if (!court() || !Object.keys(marks).length || !onFrame()) return;
    const {vw, vh, w, h, x, y} = picture(), d = devicePixelRatio;
    const toCanvas = ([px, py]) => [(x + px / vw * w) * d, (y + py / vh * h) * d];
    ctx.save();
    if (fitted?.h) {
      ctx.strokeStyle = 'rgba(80,212,237,.9)'; ctx.lineWidth = 1.5 * d; ctx.setLineDash([]);
      for (const line of court().lines) {
        ctx.beginPath();
        let open = false;
        for (let i = 0; i + 1 < line.length; i++) {
          const [a, b] = [line[i], line[i + 1]], steps = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1])));
          for (let s = 0; s <= steps; s++) {
            const p = apply(fitted.h, [a[0] + (b[0] - a[0]) * s / steps, a[1] + (b[1] - a[1]) * s / steps]);
            if (!p || Math.abs(p[0] - vw / 2) > 2 * vw || Math.abs(p[1] - vh / 2) > 2 * vh) { open = false; continue; }
            const [cx, cy] = toCanvas(p);
            if (open) ctx.lineTo(cx, cy); else ctx.moveTo(cx, cy);
            open = true;
          }
        }
        ctx.stroke();
      }
    }
    ctx.font = `${11 * d}px DM Mono, monospace`;
    Object.entries(marks).forEach(([id, [nx, ny]], i) => {
      const [cx, cy] = toCanvas([nx * vw, ny * vh]);
      ctx.fillStyle = '#fa5a24'; ctx.beginPath(); ctx.arc(cx, cy, (id === selected ? 6 : 4) * d, 0, Math.PI * 2); ctx.fill();
      if (id === selected) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 * d; ctx.stroke(); }
      ctx.fillStyle = '#fff'; ctx.fillText(String(i + 1), cx + 6 * d, cy - 6 * d);
    });
    ctx.restore();
  }

  // Result page: name the new metrics and say how the calibration held up.
  Object.assign(labels, {shot_distance_ft: 'Shot distance (floor)', shot_zone: 'Shot zone',
    shooter_court_x_ft: 'Shooter across court (from lane centre)', shooter_court_y_ft: 'Shooter from baseline',
    separation_ft: 'Floor separation at release', contest_clearance_ft: 'Contest clearance (approx., feet)',
    visible_hand_clearance_ft: 'Visible hand clearance (approx., feet)'});
  // Ball flight, fitted in the vertical plane from the shooter to the rim (app/ball_flight.py).
  Object.assign(labels, {release_height_ft: 'Ball height at release', apex_height_ft: 'Top of the arc',
    launch_angle_deg: 'Launch angle', entry_angle_deg: 'Entry angle at the rim', release_speed_ft_s: 'Release speed',
    flight_time_s: 'Flight time to the rim', rim_depth_ft: 'Short (−) or long (+) of the rim centre'});
  function report(result) {
    const summary = result.court_calibration, auto = result.court_auto_calibration, note = q('#courtNote');
    note.classList.toggle('hidden', !summary && !auto);
    note.replaceChildren();
    if (!summary && !auto) return;
    let text;
    if (summary) {
      const placed = {auto: ' (proposed automatically and accepted)', 'auto, adjusted': ' (proposed automatically, adjusted by hand)'}[summary.landmark_source] || '';
      // Landmarks found from the whole clip lie exactly on one fitted court, so they have no click error to show.
      const how = summary.landmark_source === 'auto, whole clip'
        ? ', found automatically from the whole clip' + (auto
          ? `: ${auto.frames_agreeing} of the ${auto.frames_tried} frames fitted agree on where the camera stands, and `
            + `the landmarks were read off the frame at ${Number(summary.anchor_time_s ?? 0).toFixed(2)} s`
          : ' in an earlier analysis')
        : `${placed}, ${summary.clicked_error_px.rms} px RMS error on the marked points`;
      text = `Court calibration: ${summary.standard.toUpperCase()} lines, ${summary.points} landmarks${how}. `
        + `The floor mapping held on ${summary.reliable_frames} of `
        + `${summary.frames} analyzed frames. Metrics in feet are measured on the floor; the torso-length metrics are `
        + 'unchanged. Check the court lines drawn in the video.';
    } else {
      text = `Automatic court calibration found no court to use: ${auto.reason}. Distances, zones and spacing are `
        + 'not reported in feet. Mark the court by hand on a frame where the floor lines are clear to get them.';
    }
    const paragraph = document.createElement('p');
    paragraph.textContent = text;
    note.append(paragraph);
    const names = (summary?.landmarks || []).map(p => templates?.[summary.standard]?.landmarks[p.id]?.label || p.id);
    if (names.length) {
      const details = document.createElement('details'), title = document.createElement('summary');
      title.textContent = `Landmarks used (${names.length})`;
      details.append(title, names.join(' · '));
      note.append(details);
    }
    // The clip is still loaded on this page (not after reconnecting to a job), so it can be calibrated again.
    if (typeof file !== 'undefined' && file && result.mode === 'one_on_one') {
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'ghost';
      button.textContent = summary ? 'Adjust court marks' : 'Calibrate court by hand';
      button.addEventListener('click', () => reopen(summary, result.video?.fps || 30));
      note.append(button);
    }
  }

  // Back from the results to the clip with the court panel open: the landmarks the analysis used are
  // placed on their frame to adjust, or, when none were found, the user marks them.
  function reopen(summary, fps) {
    q('#results').classList.add('hidden');
    ['#workspace', '#markStep', '#settings'].forEach(s => q(s).classList.remove('hidden'));
    q('#progressStep').classList.add('hidden');
    marking = 'landmarks';
    q('#courtPanel').classList.remove('hidden');
    if (summary?.landmarks?.length && templates?.[summary.standard]) {
      if (standard !== summary.standard) { standard = summary.standard; q('#courtStandard').value = standard; renderDiagram(); }
      // A quarter frame in, so the browser shows the anchor frame and the server rounds back to it.
      markedTime = (summary.anchor_frame + .25) / fps;
      marks = Object.fromEntries(summary.landmarks.filter(p => court().landmarks[p.id]).map(p => [p.id, p.image]));
      selected = null; source = summary.landmark_source || 'manual';
      notice = 'These are the landmarks the analysis used, on the frame they were read from. Drag any point that is '
        + 'off, or select one on the diagram and remove it, then analyze again.';
      preview.currentTime = markedTime;
    } else {
      notice = 'Scrub to a frame where the floor lines are clear, then mark the landmarks or press Auto-detect court, and analyze again.';
    }
    update();
    q('#courtPanel').scrollIntoView?.({behavior: 'smooth', block: 'start'});
  }

  function clear() { marks = {}; markedTime = null; selected = null; source = 'manual'; notice = ''; dragging = null; update(); }

  // Marks that define the floor are sent; without them the analysis may calibrate from the whole clip.
  function append(form) {
    if (!game()) return;
    if (court() && fitted?.h) {
      form.append('court_landmarks', JSON.stringify({standard, time_s: markedTime, source,
        points: Object.entries(marks).map(([id, image]) => ({id, image}))}));
      return;
    }
    form.append('court_auto', wholeClip() ? '1' : '0');
    form.append('court_standard', standard);
  }

  q('#markLandmarks').addEventListener('click', () => { marking = 'landmarks'; q('#courtPanel').classList.remove('hidden'); update(); });
  q('#courtStandard').addEventListener('change', e => { standard = e.target.value; marks = {}; markedTime = null; selected = null; source = 'manual'; notice = ''; renderDiagram(); });
  q('#courtClear').addEventListener('click', clear);
  q('#courtAuto').addEventListener('click', () => { marking = 'landmarks'; autoDetect(); });
  q('#courtRemove').addEventListener('click', remove);
  q('#courtReturn').addEventListener('click', () => { if (markedTime != null) preview.currentTime = markedTime; });
  q('#analysisMode').addEventListener('change', update);
  preview.addEventListener('seeked', update);
  preview.addEventListener('loadedmetadata', clear);
  return {place, move, release, remove, draw, clear, append, report, reopen, applyProposal, refresh: update,
    source: () => source};
})();
