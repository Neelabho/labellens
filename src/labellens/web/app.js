"use strict";

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const ORDER = [
  ["energy_kcal"], ["protein_g"], ["carbohydrate_g"], ["total_sugars_g", true], ["added_sugars_g", true],
  ["fiber_g", true], ["total_fat_g"], ["saturated_fat_g", true], ["trans_fat_g", true], ["cholesterol_mg"], ["sodium_mg"],
];
let sampleBlob = null;

// ---------- tabs & status ----------
document.querySelectorAll("button.tab").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("button.tab").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".view").forEach((v) => (v.hidden = v.id !== "view-" + b.dataset.view));
    if (b.dataset.view === "bench") loadBench();
  })
);

(async () => {
  try {
    const h = await (await fetch("/api/health")).json();
    const sel = $("#method");
    for (const [k, v] of Object.entries(h.methods)) {
      const needs = k === "cascade" ? ["gemma3:4b", "qwen3:8b"] : [k.split(":").slice(1).join(":")].filter(Boolean);
      const ok = needs.every((m) => h.models.includes(m));
      sel.insertAdjacentHTML("beforeend", `<option value="${esc(k)}" ${ok ? "" : "disabled"}>${esc(v)}${ok ? "" : " — not installed"}</option>`);
    }
    sel.value = h.default_method;
    if (sel.selectedOptions[0]?.disabled) sel.value = "ocr+rules";
    $("#status").textContent = `${h.models.length} local models · OCR ${h.ocr ? "on" : "off"}`;
  } catch {
    $("#status").textContent = "server offline";
  }
})();

// ---------- image input ----------
const drop = $("#drop");
$("#image").addEventListener("change", () => showPreview($("#image").files[0]));
["dragover", "dragenter"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, () => drop.classList.remove("over")));
drop.addEventListener("drop", (ev) => {
  ev.preventDefault();
  const f = ev.dataTransfer.files[0];
  if (f) { sampleBlob = f; showPreview(f); }
});
function showPreview(file) {
  if (!file) return;
  $("#preview").src = URL.createObjectURL(file);
  $("#preview").hidden = false;
  $("#drop-hint").hidden = true;
}
document.querySelectorAll("[data-sample]").forEach((b) =>
  b.addEventListener("click", async () => {
    sampleBlob = await (await fetch("/api/sample/" + b.dataset.sample)).blob();
    showPreview(sampleBlob);
    $("#scan-form").requestSubmit();
  })
);

// ---------- scan ----------
$("#scan-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("#image").files[0] || sampleBlob;
  if (!file) return;
  const fd = new FormData();
  fd.append("image", file, file.name || "label.jpg");
  if ($("#ingredients").files[0]) fd.append("ingredients", $("#ingredients").files[0]);
  fd.append("method", $("#method").value);
  fd.append("drink", $("#drink").checked);
  $("#go").disabled = true;
  $("#go").textContent = "Reading…";
  try {
    const r = await fetch("/api/scan", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.statusText);
    render(d);
  } catch (err) {
    $("#out").hidden = false;
    $("#lights").innerHTML = "";
    $("#facts").innerHTML = `<tr><td>Could not read this label: ${esc(err.message)}</td></tr>`;
  } finally {
    $("#go").disabled = false;
    $("#go").textContent = "Read label";
  }
});

function render(d) {
  $("#out").hidden = false;
  const drink = $("#drink").checked;
  $("#unit").textContent = drink ? "ml" : "g";
  const names = { fat: "Fat", saturates: "Saturates", sugars: "Sugars", salt: "Salt" };
  const lights = Object.fromEntries(d.traffic_lights.map((t) => [t.nutrient, t]));
  $("#lights").innerHTML = Object.keys(names)
    .map((k) => {
      const t = lights[k];
      return t
        ? `<div class="light ${t.level}"><div class="n">${names[k]}</div><div class="v">${t.value} g</div><div class="l">${t.level.toUpperCase()}</div></div>`
        : `<div class="light na"><div class="n">${names[k]}</div><div class="v">–</div><div class="l">not on label</div></div>`;
    })
    .join("");
  $("#facts").innerHTML = ORDER.map(([k, sub]) => {
    const v = d.per_100[k];
    const shown = v == null ? "—" : `${+v.toFixed(2)} ${d.units[k]}`;
    return `<tr class="${sub ? "sub" : ""} ${v == null ? "missing" : ""}"><td>${esc(d.labels[k])}</td><td>${shown}</td></tr>`;
  }).join("");
  $("#meta").textContent = `${d.method} · ${d.seconds}s · read from the ${d.basis} column${d.serving_size_g ? `, serving ${d.serving_size_g} g` : ""}`;
  $("#warnings").innerHTML = d.warnings.length
    ? d.warnings.map((w) => `<li>⚠ ${esc(w)} — likely a misread, check the pack.</li>`).join("")
    : `<li class="ok">✓ Numbers are consistent (macros ≤ 100 g, energy matches 4·P + 4·C + 9·F).</li>`;
  $("#flags").innerHTML = d.ingredients_text == null
    ? `<p class="muted" style="font-size:13.5px">Add an ingredients photo to check allergens, palm oil, sweeteners and additives.</p>`
    : `<h2>Allergens</h2><div class="chips">${d.allergens.map((a) => `<span class="chip warn">${esc(a)}</span>`).join("") || '<span class="chip">none found</span>'}</div>
       <h2>Worth knowing</h2><div class="chips">${d.flags.map((a) => `<span class="chip">${esc(a)}</span>`).join("") || '<span class="chip">nothing flagged</span>'}</div>`;
  $("#out").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------- benchmark ----------
let benchLoaded = false;
async function loadBench() {
  if (benchLoaded) return;
  benchLoaded = true;
  const r = await fetch("/api/benchmark");
  if (!r.ok) { $("#bench").textContent = "No benchmark results yet. Run `labellens bench`."; return; }
  const d = await r.json();
  const pct = (x) => (x == null ? "–" : `${(100 * x).toFixed(0)}%`);
  const rows = d.results.sort((a, b) => b.field_accuracy - a.field_accuracy).map((m) => `
    <tr><td>${esc(m.method)}</td>
      <td><span class="bar" style="width:${80 * m.field_accuracy}px"></span>${pct(m.field_accuracy)}</td>
      <td>${pct(m.label_accuracy)}</td><td>${pct(m.per_field.energy_kcal)}</td><td>${pct(m.per_field.total_sugars_g)}</td>
      <td>${pct(m.per_field.total_fat_g)}</td><td>${pct(m.per_field.sodium_mg)}</td><td>${m.median_seconds.toFixed(1)}s</td></tr>`).join("");
  $("#bench").innerHTML = `<table><thead><tr><th>reader</th><th>fields correct</th><th>whole label correct</th><th>energy</th><th>sugars</th><th>fat</th><th>sodium</th><th>median time</th></tr></thead><tbody>${rows}</tbody></table>`;
  const o = d.off_agreement;
  $("#off").innerHTML = `<b>${pct(o.products_fully_matching)}</b> of products have Open Food Facts numbers that fully match the label in their own photo (${pct(o.field_agreement)} of individual fields, ${o.products} products). Crowd data is a noisy ground truth, which is why this benchmark is scored against the photos themselves.`;
}
