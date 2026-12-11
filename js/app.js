// CivicLens phone app: screens and buttons. The model is in vision.js, the rules in rules.js.
"use strict";

const $ = (id) => document.getElementById(id);
const SCREENS = ["new", "result", "complaint", "reports", "report"];
const STATUSES = { submitted: "Submitted", in_progress: "In progress", resolved: "Resolved", rejected: "Rejected" };
const draft = { img: null, photo: null, gps: null, report: null, texts: {}, lang: "en" };
let modelReady = false;
let photoUrl = null;   // draft photo
let savedUrls = [];    // photos shown in My reports

// Small helper: el("p", {className: "hint"}, "text", child). Text is never treated as HTML.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

let toastTimer;
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3500);
}

// ---- Moving between screens (uses the address hash, so the phone's back button works) ----
async function showScreen() {
  let [name, id] = location.hash.slice(1).split("/");
  if (!SCREENS.includes(name)) name = "new";
  if (["result", "complaint"].includes(name) && !draft.report) return void location.replace("#new");
  if (name === "reports") await drawList();
  if (name === "report" && !(await drawReport(Number(id)))) return void location.replace("#reports");
  for (const s of SCREENS) $(s).hidden = s !== name;
  const tab = name.startsWith("report") ? "reports" : "new";
  for (const a of document.querySelectorAll("nav a")) {
    if (a.dataset.tab === tab) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  scrollTo(0, 0);
}

// ---- Screen 1: new report ----
function showProblems(title, messages = []) {
  $("problems").hidden = !title;
  $("problems").replaceChildren(title || "", ...(messages.length ? [el("ul", {}, ...messages.map((m) => el("li", {}, m)))] : []));
  if (title) $("problems").scrollIntoView({ block: "center" });
}

// A smaller JPEG for saving and sharing (the model uses the full photo, not this copy).
function smallCopy(img, longSide = 1280) {
  const full = el("canvas", { width: img.width, height: img.height });
  full.getContext("2d").putImageData(img, 0, 0);
  const s = Math.min(1, longSide / Math.max(img.width, img.height));
  const small = el("canvas", { width: Math.round(img.width * s), height: Math.round(img.height * s) });
  const ctx = small.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(full, 0, 0, small.width, small.height);
  full.width = full.height = 0;
  return new Promise((resolve, reject) =>
    small.toBlob((b) => (b ? resolve(b) : reject(new Error("no image"))), "image/jpeg", 0.85));
}

async function pickPhoto(event) {
  const file = event.target.files[0];
  event.target.value = ""; // so the same photo can be chosen again
  if (!file) return;
  showProblems(null);
  try {
    const img = await Vision.decode(file);
    const photo = await smallCopy(img);
    if (draft.report) { // the last photo was already checked, so this one may be from another place
      draft.gps = null;
      $("locate-status").textContent = "Use this only if you are standing at the spot.";
    }
    Object.assign(draft, { img, photo, report: null });
  } catch {
    return showProblems("This photo could not be opened. Please use a JPG or PNG photo.");
  }
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = URL.createObjectURL(draft.photo);
  $("photo").src = $("result-photo").src = photoUrl;
  $("photo").hidden = false;
  $("photo-empty").hidden = true;
  updateAnalyse();
}

function updateAnalyse() { $("analyse").disabled = !(modelReady && draft.img); }

function locate() {
  const status = $("locate-status"), button = $("locate");
  if (!navigator.geolocation) return void (status.textContent = "Location is not available. Please type the address.");
  button.disabled = true;
  status.textContent = "Finding your location…";
  navigator.geolocation.getCurrentPosition((pos) => {
    draft.gps = { lat: pos.coords.latitude, lon: pos.coords.longitude };
    status.textContent = `Location added: ${draft.gps.lat.toFixed(5)}, ${draft.gps.lon.toFixed(5)} `
      + `(within about ${Math.round(pos.coords.accuracy)} m).`;
    showProblems(null);
    button.disabled = false;
  }, (err) => {
    status.textContent = err.code === 1
      ? "Location permission is off. Allow it in the phone's settings, or type the address."
      : "Could not find your location. Please check that location is on, or type the address.";
    button.disabled = false;
  }, { enableHighAccuracy: true, timeout: 20000, maximumAge: 30000 });
}

function today() {
  const d = new Date(), two = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`;
}

async function analyse(event) {
  event.preventDefault();
  if ($("analyse").disabled) return;
  const address = $("address").value.trim();
  if (!address && !draft.gps) return showProblems("Add an address or your location, so the authority can find the problem.");
  showProblems(null);
  $("analyse").disabled = true;
  $("analyse").textContent = "Checking…";
  await new Promise((r) => setTimeout(r, 50)); // let the button redraw before the heavy work
  try {
    const r = await Vision.analyse(draft.img);
    if (r.status === "reupload") return showProblems("Please take a clearer photo.", r.quality.messages);
    const report = {
      date: today(), labels: r.labels, confidence: r.confidence,
      location: { address: address || null, lat: draft.gps?.lat ?? null, lon: draft.gps?.lon ?? null },
      road_type: $("road").value, duration: $("duration").value, near_school_or_hospital: $("near").checked,
      model_checkpoint: Vision.config.checkpoint,
    };
    report.severity = Rules.severity(report, Vision.config);
    Object.assign(draft, { report, texts: {}, lang: "en" });
    drawResult();
    location.hash = "result";
  } catch (e) {
    console.error(e);
    showProblems("The check did not finish. Please try again, or use a smaller photo.");
  } finally {
    $("analyse").textContent = "Check this road";
    updateAnalyse();
  }
}

// ---- Screen 2: result ----
function severityBlock(sev) {
  return [el("h2", {}, "Severity"), el("span", { className: `level ${sev.level}` }, sev.level),
    el("ul", { className: "reasons" }, ...sev.reasons.map((r) => el("li", {}, r)))];
}

function drawResult() {
  const r = draft.report, damaged = r.labels.includes("damaged");
  $("verdict").textContent = damaged ? "Road damage found" : "No road damage found";
  $("write").hidden = !damaged;
  if (!damaged) {
    $("finding").replaceChildren(el("p", {},
      "The model sees a normal road here. If that is wrong, take a closer photo of the damage."));
    return;
  }
  const p = r.confidence.damaged;
  const parts = [el("p", {}, `Model confidence: ${Math.round(p * 100)}%`)];
  if (p < 0.5) {
    parts.push(el("p", { className: "notice" }, "The model is not sure. It reports possible damage so that a "
      + "hazard is not missed; an inspector should confirm it."));
  }
  $("finding").replaceChildren(...parts, ...severityBlock(r.severity));
}

// ---- Screen 3: complaint ----
function setLanguage(lang) {
  draft.lang = lang;
  draft.texts[lang] ??= Rules.complaint(draft.report, lang);
  $("text").value = draft.texts[lang];
  $("text").lang = lang;
  for (const b of document.querySelectorAll("[data-lang]")) b.setAttribute("aria-pressed", b.dataset.lang === lang);
}

async function save() {
  const complaint = $("text").value.trim();
  if (!complaint) return toast("The complaint is empty.");
  $("save").disabled = true;
  try {
    const id = await Store.add({ ...draft.report, created_at: new Date().toISOString(), photo: draft.photo,
      complaint, language: draft.lang, status: "submitted" });
    resetDraft();
    history.replaceState(null, "", "#reports"); // back goes to the list, not to the finished draft
    location.hash = `report/${id}`;
    toast("Report saved on this phone.");
  } catch (e) {
    console.error(e);
    toast("Could not save. The phone's storage may be full.");
  } finally {
    $("save").disabled = false;
  }
}

function resetDraft() {
  Object.assign(draft, { img: null, photo: null, gps: null, report: null, texts: {}, lang: "en" });
  $("details").reset();
  $("photo").hidden = true;
  $("photo-empty").hidden = false;
  $("locate-status").textContent = "Use this only if you are standing at the spot.";
  showProblems(null);
  updateAnalyse();
}

// ---- Screens 4 and 5: saved reports ----
function photoOf(report) {
  const url = URL.createObjectURL(report.photo);
  savedUrls.push(url);
  return url;
}

function clearSavedPhotos() {
  savedUrls.forEach((u) => URL.revokeObjectURL(u));
  savedUrls = [];
}

async function drawList() {
  clearSavedPhotos();
  const reports = await Store.all();
  if (!reports.length) {
    return $("list").replaceChildren(el("p", {}, "No reports yet. Take a photo of a damaged road to make your first one."));
  }
  $("list").replaceChildren(...reports.map((r) => {
    const item = el("button", { className: "item", type: "button", onclick: () => { location.hash = `report/${r.id}`; } },
      el("img", { src: photoOf(r), alt: "" }),
      el("div", {}, el("strong", {}, Rules.locationText(r.location)),
        el("span", { className: "hint" }, `${r.date}, ${r.severity.level} severity, ${STATUSES[r.status].toLowerCase()}`)));
    return item;
  }));
}

// The complaint plus a map link when GPS is known, so the authority can find the exact spot.
function shareText(r) {
  const { lat, lon } = r.location;
  return r.complaint + (lat == null ? "" : `\n\nMap: https://maps.google.com/?q=${lat.toFixed(5)},${lon.toFixed(5)}`);
}

function toBase64(blob) {
  return new Promise((resolve, reject) => {
    const f = new FileReader();
    f.onload = () => resolve(f.result.split(",")[1]);
    f.onerror = () => reject(f.error);
    f.readAsDataURL(blob);
  });
}

async function copy(r) {
  try {
    await navigator.clipboard.writeText(shareText(r));
    toast("Complaint copied.");
  } catch {
    toast("Could not copy. Press and hold the text to select it.");
  }
}

async function share(r) {
  const { Share, Filesystem } = window.Capacitor?.Plugins ?? {};
  if (!Share || !Filesystem) return copy(r); // in a normal browser
  try {
    const file = await Filesystem.writeFile({ path: `civiclens-report-${r.id}.jpg`, data: await toBase64(r.photo), directory: "CACHE" });
    await Share.share({ title: "Road damage complaint", text: shareText(r), files: [file.uri] });
  } catch (e) {
    if (!/cancel/i.test(e?.message ?? "")) toast("Could not open sharing. Try Copy text instead.");
  }
}

async function drawReport(id) {
  const r = id ? await Store.get(id) : null;
  if (!r) return false;
  clearSavedPhotos();
  const status = el("select", { id: "status" },
    ...Object.entries(STATUSES).map(([k, name]) => el("option", { value: k, selected: k === r.status }, name)));
  status.onchange = async () => {
    r.status = status.value;
    await Store.put(r);
    toast("Status updated.");
  };
  const gps = r.location.lat == null ? [] : [el("p", { className: "hint" },
    `Sharing also adds a map link for ${r.location.lat.toFixed(5)}, ${r.location.lon.toFixed(5)}.`)];
  $("report").replaceChildren(
    el("h1", {}, Rules.locationText(r.location)),
    el("img", { className: "shot", src: photoOf(r), alt: "Reported road" }),
    ...severityBlock(r.severity),
    el("h2", {}, "Complaint"),
    el("div", { className: "letter", lang: r.language }, r.complaint), ...gps,
    el("div", { className: "row" },
      el("button", { className: "primary", type: "button", onclick: () => share(r) }, "Share"),
      el("button", { type: "button", onclick: () => copy(r) }, "Copy text")),
    el("label", { htmlFor: "status" }, "Status (only for your own tracking)"), status,
    el("button", { className: "danger wide", type: "button", onclick: async () => {
      if (!confirm("Delete this report from the phone?")) return;
      await Store.remove(r.id);
      location.replace("#reports");
    } }, "Delete report"));
  return true;
}

// ---- Start ----
$("take").onclick = () => $("camera").click();
$("choose").onclick = () => $("gallery").click();
$("camera").onchange = $("gallery").onchange = pickPhoto;
$("locate").onclick = locate;
$("details").onsubmit = analyse;
$("retake").onclick = () => { location.hash = "new"; };
$("write").onclick = () => { setLanguage(draft.lang); location.hash = "complaint"; };
$("text").oninput = () => { draft.texts[draft.lang] = $("text").value; };
for (const b of document.querySelectorAll("[data-lang]")) b.onclick = () => setLanguage(b.dataset.lang);
$("save").onclick = save;
addEventListener("hashchange", showScreen);
showScreen();

Vision.load().then(() => {
  modelReady = true;
  $("model-status").textContent = "The photo is checked on this phone. Nothing is uploaded.";
  updateAnalyse();
}).catch((e) => {
  console.error(e);
  $("model-status").textContent = "The model could not be loaded. Please close the app and open it again.";
});
