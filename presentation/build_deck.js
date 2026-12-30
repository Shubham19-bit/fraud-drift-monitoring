// Builds presentation/CCWC2027_fraud_drift.pptx (15 slides) from the camera-ready paper's numbers.
// Run from the repository root: node presentation/build_deck.js
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const FIG = (f) => path.join(__dirname, "..", "results", "figures", f);
const OUT = path.join(__dirname, "CCWC2027_fraud_drift.pptx");

const THEME = {
  name: "Fraud Drift",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2933", lt1: "FFFFFF", dk2: "14213D", lt2: "EEF2F6",
    accent1: "1F7A8C", accent2: "E07A2F", accent3: "8A96A3",
    accent4: "2E9E6E", accent5: "C0392B", accent6: "5B6B7F",
    hlink: "1F7A8C", folHlink: "5B6B7F",
  },
};
const HEX = { navy: "14213D", teal: "1F7A8C", amber: "E07A2F", grey: "8A96A3", light: "EEF2F6" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Monitoring Banking Fraud Models under Mimicry and Drift";
pres.author = "Sonam Raj Gupta, Shubham Raj Gupta, S M Zia Ur Rashid, Deepa Gurung, Suman Rath";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Dark",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.3, w: 8.8, h: 1.6,
        fontSize: 34, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.05, w: 8.8, h: 1.9,
        fontSize: 16, color: C.background2, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.75,
        fontSize: 28, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } },
  ],
  slideNumber: { x: 9.2, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3 },
});

const tb = (slide, text, opts) => slide.addText(text, { isTextBox: true, margin: 0, ...opts });

// A numbered circle with a heading and one line under it: the deck's motif.
function point(slide, n, x, y, w, head, body, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color: color || C.accent1 },
    line: { color: color || C.accent1 }, objectName: `badge ${n}` });
  tb(slide, String(n), { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
  tb(slide, head, { x: x + 0.7, y: y - 0.02, w: w - 0.7, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  if (body) tb(slide, body, { x: x + 0.7, y: y + 0.38, w: w - 0.7, h: 0.6, fontSize: 14, color: C.text1, valign: "top" });
}
// A big number with a label: stat callout.
function stat(slide, x, y, w, value, label, color, size) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.7, rectRadius: 0.12, fill: { color: C.background2 },
    line: { color: C.background2 }, objectName: `stat ${value}` });
  tb(slide, value, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.8, fontSize: size || 36, bold: true, color: color || C.accent1, align: "center", fontFace: THEME.headFontFace });
  tb(slide, label, { x: x + 0.2, y: y + 0.95, w: w - 0.4, h: 0.65, fontSize: 13, color: C.text1, align: "center", valign: "top" });
}
const content = (section, title) => {
  const s = pres.addSlide({ masterName: "Content", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
};

// ---------------- 1. Title
pres.addSection({ title: "Motivation" });
let s = pres.addSlide({ masterName: "Dark", sectionTitle: "Motivation" });
s.addText("Monitoring Banking Fraud Models under Mimicry and Drift", { placeholder: "title" });
s.addText([
  { text: "Sonam Raj Gupta, Shubham Raj Gupta, S M Zia Ur Rashid, Deepa Gurung, Suman Rath", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "IEEE CCWC 2027", options: { color: HEX.amber, bold: true } },
], { placeholder: "body" });
s.addNotes("Introduce the question: can the drift monitors banks rely on notice when fraudsters start to look like good customers?");

// ---------------- 2. Setting
s = content("Motivation", "Banks watch fraud models with drift monitors");
point(s, 1, 0.6, 1.4, 4.9, "Input monitors", "Compare features (income, device, ...) with a normal month: PSI, KS");
point(s, 2, 0.6, 2.5, 4.9, "Score monitors", "Compare model scores or the share flagged: KS on scores, alert rate");
point(s, 3, 0.6, 3.6, 4.9, "Both pool every application", "They ask: has the whole customer base changed?");
// 100 applications, one of them fraud
for (let r = 0; r < 10; r++) for (let c = 0; c < 10; c++) {
  const fraud = r === 3 && c === 6;
  s.addShape(pres.shapes.OVAL, { x: 6.15 + c * 0.3, y: 1.4 + r * 0.3, w: 0.2, h: 0.2,
    fill: { color: fraud ? C.accent2 : C.accent3 }, line: { color: fraud ? C.accent2 : C.accent3 },
    objectName: fraud ? "fraud dot" : `dot ${r}-${c}` });
}
tb(s, [
  { text: "1 in 100", options: { bold: true, color: C.accent2, fontSize: 20, breakLine: true } },
  { text: "applications is fraud (1.10% in BAF)", options: { fontSize: 14, color: C.text1 } },
], { x: 5.9, y: 4.5, w: 3.5, h: 0.7, align: "center" });
s.addNotes([
  "Banks monitor fraud models with tools built to catch the whole customer base changing.",
  "Input monitors compare application features with a normal month; score monitors compare the model's scores, or simply the share of applications flagged (the alert rate).",
  "Example: a bank gets 10,000 applications a week, 100 of them fraud. In a normal week 558 are flagged: 500 good customers and 58 frauds.",
  "Both kinds of monitor pool all 10,000 applications. If only the 100 frauds change, the 9,900 unchanged customers dominate every comparison.",
  "Say: these monitors ask whether everyone changed. Fraud is 1 in 100, so when only fraud changes, they barely see it.",
].join("\n\n"));

// ---------------- 3. Mimicry
s = content("Motivation", "Mimicry hurts the model, but monitors stay quiet");
tb(s, "Mimicry: fraudsters copy good customers on the features the model relies on.",
  { x: 0.6, y: 1.15, w: 8.8, h: 0.4, fontSize: 16, color: C.text1 });
[
  ["What the bank loses", "58 \u2192 42", "frauds caught, out of 100", "More than a quarter of the catches are gone", C.accent2],
  ["What the monitor sees", "558 \u2192 542", "applications flagged, out of 10,000", "A normal week already varies by about \u00B123", C.accent1],
].forEach(([h, v, unit, note, col], i) => {
  const x = 0.6 + i * 4.55;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.75, w: 4.25, h: 2.45, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: `panel ${h}` });
  tb(s, h, { x: x + 0.25, y: 1.9, w: 3.75, h: 0.4, fontSize: 18, bold: true, color: C.text2, align: "center" });
  tb(s, v, { x: x + 0.25, y: 2.35, w: 3.75, h: 0.75, fontSize: 38, bold: true, color: col, align: "center", fontFace: THEME.headFontFace });
  tb(s, unit, { x: x + 0.25, y: 3.1, w: 3.75, h: 0.35, fontSize: 14, color: C.text1, align: "center" });
  tb(s, note, { x: x + 0.25, y: 3.6, w: 3.75, h: 0.4, fontSize: 14, italic: true, color: C.accent6, align: "center" });
});
tb(s, [
  { text: "On BAF: ", options: { bold: true, color: C.accent2 } },
  { text: "mimicking 5 features cuts fraud recall by 0.16 to 0.25", options: { color: C.text1 } },
], { x: 0.6, y: 4.4, w: 8.8, h: 0.4, fontSize: 16 });
tb(s, "Panels: illustrative week with 1% fraud.", { x: 0.6, y: 4.9, w: 8.3, h: 0.3, fontSize: 11, color: C.accent6 });
s.addNotes([
  "Mimicry means fraudsters change their applications to look like good customers on the features the model uses.",
  "Same bank as before: 10,000 applications a week, 100 of them fraud. Before mimicry the model catches 58 of the 100 frauds. Afterwards it catches 42.",
  "The monitor has no labels, so it cannot see 58 become 42. It sees only the total flagged: 500 good customers plus the caught frauds, so 558 becomes 542.",
  "The total flagged varies by about 23 (one standard deviation) in ordinary weeks, so a drop of 16 looks like any other week.",
  "The weekly figures are illustrative. The measured result on BAF is a recall drop of 0.161 in Base, 0.196 in Variant IV and 0.247 in Variant V.",
  "Say: the bank loses more than a quarter of its catches, and the dashboard shows an ordinary week.",
].join("\n\n"));

// ---------------- 4. Question and contributions
s = content("Motivation", "Question and contributions");
tb(s, "How large a window does a monitor need to notice mimicry, and which monitors are least blind?",
  { x: 0.6, y: 1.2, w: 8.8, h: 0.7, fontSize: 18, italic: true, color: C.accent1 });
const cards = [
  ["Scaling law", "Detection window grows with 1/(fraud rate)\u00B2"],
  ["FWDT", "A score test weighted toward where mimicking fraud moves"],
  ["BAF evaluation", "Power, attackers, natural drift, cost and fairness"],
];
cards.forEach(([h, b], i) => {
  const x = 0.6 + i * 3.0;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.2, w: 2.7, h: 2.5, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: `card ${h}` });
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 2.45, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { color: C.accent1 } });
  tb(s, String(i + 1), { x: x + 0.25, y: 2.45, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
  tb(s, h, { x: x + 0.25, y: 3.1, w: 2.2, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  tb(s, b, { x: x + 0.25, y: 3.55, w: 2.2, h: 1.0, fontSize: 14, color: C.text1, valign: "top" });
});

// ---------------- 5. Scaling law
pres.addSection({ title: "Method" });
s = content("Method", "Why monitors go blind: the 1/\u03C0\u00B2 law");
point(s, 1, 0.6, 1.4, 4.6, "Signal shrinks with \u03C0", "A fraud-only shift moves each bin by \u03C0 times the fraud change");
point(s, 2, 0.6, 2.5, 4.6, "Window grows as \u03C0\u207B\u00B2", "PSI, KS and alert-rate monitors share this exponent");
point(s, 3, 0.6, 3.6, 4.6, "Labels buy one power", "A monitor reading delayed outcomes needs only \u03C0\u207B\u00B9");
stat(s, 5.8, 1.5, 3.6, "10\u00D7 rarer", "fraud needs about 100\u00D7 more applications to detect", C.accent2);
s.addNotes("Derived for population-level, first-moment monitors. n* = lambda / (pi^2 D).");

// ---------------- 6. Synthetic confirmation
s = content("Method", "A synthetic generator confirms the exponent");
s.addImage({ path: FIG("fig_scaling_gaussian.png"), x: 0.5, y: 1.15, w: 4.9, h: 3.98, altText: "Minimum detectable window against fraud prevalence for six detectors" });
stat(s, 5.9, 1.4, 3.5, "-2.27 to -1.84", "pooled log\u2013log slopes, theory predicts -2");
tb(s, "Tested on synthetic data only, not on BAF.", { x: 5.9, y: 3.4, w: 3.5, h: 0.8, fontSize: 14, italic: true, color: C.accent6 });

// ---------------- 7. FWDT
s = content("Method", "FWDT: aim the monitor where fraud moves");
point(s, 1, 0.6, 1.4, 5.0, "Weight score bins", "Weights point from fraud scores toward legitimate scores");
point(s, 2, 0.6, 2.5, 5.0, "One-sided alarm", "Alarms when the window drifts in that direction");
point(s, 3, 0.6, 3.6, 5.0, "Cheap to run", "One pass over the scores plus 20 multiplications");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.1, y: 1.45, w: 3.3, h: 3.1, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "needs card" });
tb(s, "Needs", { x: 6.35, y: 1.65, w: 2.8, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
tb(s, [
  { text: "One labelled reference month to fit the weights", options: { bullet: true, breakLine: true } },
  { text: "No labels at detection time (FWDT-static)", options: { bullet: true, breakLine: true } },
  { text: "FWDT-delayed: also one earlier labelled window", options: { bullet: true } },
], { x: 6.35, y: 2.1, w: 2.85, h: 2.3, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 6 });

// ---------------- 8. Setup
pres.addSection({ title: "Results" });
s = content("Results", "Experimental setup on Bank Account Fraud (BAF)");
const months = [["0\u20134", "Train", C.accent3], ["5", "Validate", C.accent1], ["6\u20137", "Test", C.accent2]];
const widths = [3.8, 2.4, 2.6];
let mx = 0.6;
months.forEach(([m, lab, col], i) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: mx, y: 1.4, w: widths[i] - 0.1, h: 0.8, rectRadius: 0.1, fill: { color: col }, line: { color: col }, objectName: `months ${m}` });
  tb(s, `${lab}  \u00B7  month${m.length > 1 ? "s" : ""} ${m}`, { x: mx, y: 1.4, w: widths[i] - 0.1, h: 0.8, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle" });
  mx += widths[i];
});
point(s, 1, 0.6, 2.6, 4.3, "1M applications per variant", "8 months, 1.10% fraud; Base, IV and V");
point(s, 2, 0.6, 3.7, 4.3, "LightGBM model", "Alert threshold at 5% false positives");
point(s, 3, 5.2, 2.6, 4.3, "Windows of 1k to 50k", "Fraud rate 0.2% to 3%, five seeds");
point(s, 4, 5.2, 3.7, 4.3, "Nine monitors", "PSI, KS, MMD, C2ST, BBSD, alert rate, FWDT \u00D72, labelled");

// ---------------- 9. Headline table
s = content("Results", "Standard monitors miss mimicry");
const hdr = { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 14, align: "center" };
const cell = (t, o = {}) => ({ text: t, options: { fontSize: 14, color: C.text1, align: "center", ...o } });
s.addTable([
  [{ text: "Detector", options: { ...hdr, align: "left" } }, { text: "Base", options: hdr }, { text: "IV", options: hdr }, { text: "V", options: hdr }],
  [cell("PSI, KS, MMD, C2ST, BBSD", { align: "left" }), cell(">50,000", { color: C.accent5, bold: true }), cell(">50,000", { color: C.accent5, bold: true }), cell(">50,000", { color: C.accent5, bold: true })],
  [cell("Alert rate", { align: "left" }), cell("21,515"), cell("28,476"), cell("9,983")],
  [cell("FWDT-static", { align: "left", bold: true, color: C.accent1 }), cell("13,335", { bold: true, color: C.accent1 }), cell("10,874", { bold: true, color: C.accent1 }), cell("5,596", { bold: true, color: C.accent1 })],
  [cell("Labelled (uses outcomes)", { align: "left", color: C.accent6 }), cell("1,996", { color: C.accent6 }), cell("1,479", { color: C.accent6 }), cell("\u22641,000", { color: C.accent6 })],
], { x: 0.6, y: 1.35, w: 8.8, colW: [3.7, 1.7, 1.7, 1.7], rowH: 0.5, border: { type: "solid", pt: 0.5, color: "D5DBE3" }, fill: { color: "FFFFFF" } });
tb(s, "Applications needed for 80% detection at 3% fraud. None of the five standard monitors gets there within 50,000.",
  { x: 0.6, y: 4.3, w: 8.8, h: 0.6, fontSize: 14, italic: true, color: C.accent6 });

// ---------------- 10. Power vs window
s = content("Results", "At 1% fraud, standard monitors stay near chance");
s.addImage({ path: FIG("fig_power_vs_window.png"), x: 0.5, y: 1.2, w: 9.0, h: 3.78, altText: "Detection power against window size for Base, IV and V at 1% fraud" });
tb(s, "Base, IV, V (left to right). Dashed: labelled monitor. FWDT-static reaches 0.27\u20130.51 at n = 20,000; input monitors stay \u2264 0.10.",
  { x: 0.6, y: 5.0, w: 8.5, h: 0.4, fontSize: 12, color: C.accent6 });

// ---------------- 11. FWDT vs alert rate
s = content("Results", "FWDT leads the alert rate, but not significantly");
stat(s, 0.6, 1.5, 2.7, "15 of 15", "seed pairs where FWDT-static beats the alert rate");
stat(s, 3.65, 1.5, 2.7, "+0.05\u20130.23", "power gain at n = 20,000, 3% fraud", null, 28);
stat(s, 6.7, 1.5, 2.7, "p \u2265 0.0625", "smallest possible sign-test p with five seeds", C.accent2);
tb(s, "Consistent in direction, not a demonstrated difference. The alert rate already weights the region where most of the mimicry signal lies.",
  { x: 0.6, y: 3.6, w: 8.8, h: 0.9, fontSize: 16, color: C.text1 });

// ---------------- 12. Blind spots
s = content("Results", "Blind spots: FWDT targets only the fraud direction");
s.addImage({ path: FIG("fig_fwdt_angle.png"), x: 0.5, y: 1.2, w: 5.3, h: 3.55, altText: "Alarm cosine between FWDT weights and the observed shift, natural drift and mimicry" });
point(s, 1, 6.1, 1.4, 3.4, "Population shift", "FPR rises to 10\u201316%; FWDT stays silent by design");
point(s, 2, 6.1, 2.6, 3.4, "Natural drift", "Shift has the opposite sign: cosine -0.70 to -0.60");
point(s, 3, 6.1, 3.8, 3.4, "So pair monitors", "A population monitor covers what FWDT ignores");

// ---------------- 13. Attackers
s = content("Results", "Adaptive attackers");
const atk = [
  ["Naive mimicry", "Input monitors power \u2264 0.13", "Evaded easily", C.accent2],
  ["Monitor-aware", "Same as naive: inputs were already blind", "No extra gain", C.accent2],
  ["Model-aware", "Evades 99\u2013100% of caught fraud, but score monitors reach \u2265 0.73", "Most harmful, most visible", C.accent1],
];
atk.forEach(([h, b, tag, col], i) => {
  const x = 0.6 + i * 3.0;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.4, w: 2.7, h: 3.1, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: `attacker ${h}` });
  tb(s, h, { x: x + 0.25, y: 1.6, w: 2.2, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  tb(s, b, { x: x + 0.25, y: 2.15, w: 2.2, h: 1.4, fontSize: 14, color: C.text1, valign: "top" });
  tb(s, tag, { x: x + 0.25, y: 3.75, w: 2.2, h: 0.5, fontSize: 14, bold: true, color: col });
});
tb(s, "Power at n = 20,000, 1% fraud. No stealth-constrained score attacker was tested.", { x: 0.6, y: 4.7, w: 8.8, h: 0.4, fontSize: 12, color: C.accent6 });

// ---------------- 14. Cost and fairness
s = content("Results", "Drift-triggered retraining saves little");
stat(s, 0.6, 1.5, 2.7, "\u2264 3.4%", "change in operating cost from any policy (test months 6\u20137)");
stat(s, 3.65, 1.5, 2.7, "1.8\u20133.4%", "saving of the best retraining policy");
stat(s, 6.7, 1.5, 2.7, "Wider gap", "retraining widened the age-group FPR gap in every variant", C.accent2);
tb(s, "FWDT-delayed retrains least and is the only alarm policy cheaper than a fixed threshold in Variants III and V. One simulated setting; descriptive only.",
  { x: 0.6, y: 3.6, w: 8.8, h: 0.9, fontSize: 16, color: C.text1 });

// ---------------- 15. Takeaways
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "Dark", sectionTitle: "Conclusion" });
s.addText("Take-aways", { placeholder: "title" });
s.addText([
  { text: "Label-free monitors need windows that grow as 1/\u03C0\u00B2, so fraud-only change hides", options: { bullet: true, breakLine: true } },
  { text: "Run a population monitor and a directional score monitor; confirm with delayed labels", options: { bullet: true, breakLine: true } },
  { text: "One benchmark so far: a second dataset is next", options: { bullet: true, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "github.com/Shubham19-bit/fraud-drift-monitoring", options: { color: HEX.amber, bold: true } },
], { placeholder: "body", paraSpaceAfter: 6 });
s.addNotes("Thank the audience and invite questions.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
