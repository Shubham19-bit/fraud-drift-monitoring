// Builds presentation/CCWC2027_talk.pptx: 14 low-text slides plus 2 backup; the explanation lives in the notes.
// NODE_PATH needs pptxgenjs, react, react-dom, react-icons, sharp. PPTX_SKILL points at the pptx skill.
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const OUT = path.join(__dirname, "CCWC2027_talk.pptx");
const HEX = { ink: "1F2933", navy: "14213D", teal: "1F7A8C", orange: "D9601A", grey: "A9B4C0", mid: "55636F", light: "EEF2F6", white: "FFFFFF" };
const THEME = {
  name: "Fraud Talk", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: HEX.ink, lt1: HEX.white, dk2: HEX.navy, lt2: HEX.light, accent1: HEX.teal, accent2: HEX.orange,
    accent3: HEX.grey, accent4: "2E9E6E", accent5: "C0392B", accent6: HEX.mid, hlink: HEX.teal, folHlink: HEX.mid },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Monitoring Banking Fraud Models under Mimicry and Drift";
pres.author = "Sonam Raj Gupta, Shubham Raj Gupta, S M Zia Ur Rashid, Deepa Gurung, Suman Rath";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const TEAL = C.accent1, ORANGE = C.accent2, GREY = C.accent3, MID = C.accent6, NAVY = C.text2, INK = C.text1, WHITE = C.background1, LIGHT = C.background2;

pres.defineSlideMaster({ title: "Dark", background: { color: NAVY }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.35, w: 8.6, h: 1.5, fontSize: 36, bold: true, color: WHITE, align: "left", valign: "bottom", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.1, w: 8.6, h: 1.2, fontSize: 16, color: LIGHT, align: "left", valign: "top", margin: 0 }, text: "" } },
] });
pres.defineSlideMaster({ title: "Closing", background: { color: NAVY }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.45, w: 8.8, h: 0.8, fontSize: 30, bold: true, color: WHITE, align: "left", valign: "middle", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 4.2, w: 8.8, h: 0.9, fontSize: 14, color: LIGHT, align: "center", valign: "middle", margin: 0 }, text: "" } },
] });
pres.defineSlideMaster({ title: "Content", background: { color: WHITE }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 8.8, h: 0.75, fontSize: 30, bold: true, color: NAVY, align: "left", valign: "middle", margin: 0 }, text: "" } },
], slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.25, fontSize: 10, color: MID, align: "right" } });

let section = "";
const sec = (t) => { section = t; pres.addSection({ title: t }); };
const slide = (title, notes) => {
  const s = pres.addSlide({ masterName: "Content", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes.join("\n\n"));
  return s;
};
const tb = (s, text, o) => s.addText(text, { isTextBox: true, margin: 0, color: INK, fontSize: 18, valign: "middle", ...o });
const card = (s, x, y, w, h, name, color) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: color || LIGHT }, line: { color: color || LIGHT }, objectName: name });
async function icon(s, Icon, x, y, size, circle, alt) {
  s.addShape(pres.shapes.OVAL, { x, y, w: size, h: size, fill: { color: circle }, line: { color: circle }, objectName: `icon circle ${alt}` });
  const png = await sharp(Buffer.from(renderToStaticMarkup(React.createElement(Icon, { color: "#FFFFFF", size: "256" })))).png().toBuffer();
  const p = size * 0.25;
  s.addImage({ data: "image/png;base64," + png.toString("base64"), x: x + p, y: y + p, w: size - 2 * p, h: size - 2 * p, altText: alt });
}
const arrow = (s, x, y, w) => s.addShape(pres.shapes.RIGHT_ARROW, { x, y, w, h: 0.32, fill: { color: GREY }, line: { color: GREY }, objectName: "arrow" });
const chartBase = () => ({
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  catAxisLabelFontSize: 14, catAxisLabelColor: INK, dataLabelFontSize: 16, dataLabelFontBold: true, dataLabelColor: INK,
  showValue: true, dataLabelPosition: "outEnd", valAxisHidden: true, valAxisLineShow: false, valAxisMinVal: 0,
  valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, legendFontSize: 14, legendColor: INK,
});

(async () => {
  let s;
  // 1 ------------------------------------------------------------------
  sec("The problem");
  s = pres.addSlide({ masterName: "Dark", sectionTitle: section });
  s.addText("Monitoring Banking Fraud Models under Mimicry and Drift", { placeholder: "title" });
  s.addText([
    { text: "Sonam Raj Gupta, Shubham Raj Gupta, S M Zia Ur Rashid, Deepa Gurung, Suman Rath", options: { breakLine: true } },
    { text: "Presenter: Sonam Raj Gupta", options: { bold: true, breakLine: true } },
    { text: "IEEE CCWC 2027", options: {} },
  ], { placeholder: "body", paraSpaceAfter: 8 });
  s.addNotes([
    "Hello everyone. I am Sonam Raj Gupta from Arkansas State University, presenting on behalf of my co-authors. This talk is about one question: if fraudsters learn to look like good customers, will the bank notice?",
    "NEXT: Let me start with how a bank uses a fraud model.",
  ].join("\n\n"));

  // 2 ------------------------------------------------------------------
  s = slide("A model scores every application", [
    "When someone applies for a bank account, a model gives the application a fraud score. High scores are flagged for review; the rest go through.",
    "We measure the model by how many frauds it catches. On our benchmark it catches about 55 out of every 100 frauds, while wrongly flagging 5% of good customers.",
    "The technical name for 'frauds caught out of 100' is recall. I will simply say 'frauds caught'.",
    "Detail if asked: LightGBM model, Base version of the Bank Account Fraud benchmark, recall 0.548 on month 5.",
    "NEXT: But fraudsters do not stand still.",
  ]);
  const flow = [[fa.FaFileAlt, "Application", NAVY], [fa.FaCogs, "Model", NAVY], [fa.FaTachometerAlt, "Fraud score", NAVY], [fa.FaFlag, "Flag if high", ORANGE]];
  for (let i = 0; i < 4; i++) {
    const x = 0.9 + i * 2.3;
    await icon(s, flow[i][0], x, 1.5, 1.1, flow[i][2], flow[i][1]);
    tb(s, flow[i][1], { x: x - 0.4, y: 2.7, w: 1.9, h: 0.4, align: "center", bold: true, color: NAVY });
    if (i < 3) arrow(s, x + 1.35, 1.89, 0.7);
  }
  card(s, 0.6, 3.6, 8.8, 1.15, "result card");
  tb(s, [{ text: "55 of 100", options: { fontSize: 32, bold: true, color: TEAL, fontFace: "Cambria" } }, { text: "   frauds are caught", options: { fontSize: 20 } }],
    { x: 0.6, y: 3.6, w: 8.8, h: 1.15, align: "center" });

  // 3 ------------------------------------------------------------------
  s = slide("Fraudsters learn to look normal", [
    "We call this mimicry: a fraudster copies good customers on the things the model looks at most.",
    "These are the five features the model relies on most. For example, a fraudster might have only 2 months at the current address, while a comparable good customer has 40. In our test, fraud moves halfway, so 2 becomes 21.",
    "We did not choose the five features ourselves. They are the model's own top five by importance.",
    "Detail if asked: housing_status, device_os, name_email_similarity, credit_risk_score, current_address_months_count, in Base. In Variant IV customer age enters the list. In Variant V the top two are x1 and x2, two extra columns added by the benchmark.",
    "Categories such as device cannot move halfway, so about half of the frauds get a value drawn from good customers. The 2, 40 and 21 months are an illustration.",
    "NEXT: What does this do to the model?",
  ]);
  tb(s, [{ text: "Mimicry: ", options: { bold: true, color: ORANGE } }, { text: "copying good customers on the model\u2019s top 5 features" }], { x: 0.6, y: 1.25, w: 8.8, h: 0.5, fontSize: 20 });
  const feats = [[fa.FaHome, "Housing\nstatus"], [fa.FaMobileAlt, "Device\nsystem"], [fa.FaEnvelope, "Name and\nemail match"], [fa.FaChartLine, "Credit risk\nscore"], [fa.FaMapMarkerAlt, "Time at\naddress"]];
  for (let i = 0; i < 5; i++) {
    const x = 0.6 + i * 1.8;
    card(s, x, 2.15, 1.6, 2.35, `feature ${i + 1}`);
    await icon(s, feats[i][0], x + 0.4, 2.4, 0.8, NAVY, feats[i][1].replace("\n", " "));
    tb(s, feats[i][1], { x: x + 0.05, y: 3.4, w: 1.5, h: 0.8, fontSize: 16, align: "center", bold: true, color: NAVY });
  }

  // 4 ------------------------------------------------------------------
  s = slide("The model then misses more fraud", [
    "Before mimicry the model caught 55 of 100 frauds. After mimicry it catches 39. So 16 more frauds out of every 100 get through.",
    "Nothing in the model is broken. The fraud simply looks more ordinary.",
    "Detail if asked: recall falls from 0.548 to 0.386 in Base, a drop of 0.161 before rounding. The drop is 0.196 in Variant IV and 0.247 in Variant V.",
    "NEXT: This costs the bank money. So would the bank notice?",
  ]);
  s.addChart(pres.charts.BAR, [{ name: "Frauds caught out of 100", labels: ["Before mimicry", "After mimicry"], values: [55, 39] }], {
    ...chartBase(), x: 0.6, y: 1.35, w: 5.2, h: 3.7, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.teal, HEX.orange], valAxisMaxVal: 65,
    dataLabelFontSize: 24, catAxisLabelFontSize: 16, showTitle: true, title: "Frauds caught, out of 100", titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.mid,
    altText: "Column chart: 55 frauds caught before mimicry, 39 after" });
  tb(s, "+16", { x: 6.2, y: 2.0, w: 3.2, h: 1.0, fontSize: 60, bold: true, color: ORANGE, fontFace: "Cambria", align: "center" });
  tb(s, "more frauds get through, out of every 100", { x: 6.4, y: 3.1, w: 2.8, h: 0.8, fontSize: 18, align: "center" });

  // 5 ------------------------------------------------------------------
  s = slide("Would the bank notice?", [
    "Nobody knows today which applications are fraud. That is confirmed later, sometimes much later. So the bank cannot simply count missed frauds.",
    "Instead it uses drift monitors, which compare this batch of applications with a normal period. Some watch the applicant details, some watch the model's scores, and the simplest just counts how many applications are flagged.",
    "The small names on the slide are the standard tests of each kind. You do not need to know how each one works. All of them ask one thing: has anything changed?",
    "Detail if asked: PSI, KS, MMD and C2ST watch the inputs. BBSD, which is a KS test on the score, watches the scores. The alert rate counts the flags.",
    "NEXT: The trouble is who they are looking at.",
  ]);
  tb(s, "Fraud is confirmed late, so banks watch for change instead", { x: 0.6, y: 1.25, w: 8.8, h: 0.5, fontSize: 20 });
  const mons = [[fa.FaUser, "Applicant details", "PSI, KS, MMD, C2ST"], [fa.FaTachometerAlt, "Model scores", "BBSD"], [fa.FaFlag, "Number flagged", "Alert rate"]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 3.05;
    card(s, x, 2.1, 2.7, 1.9, mons[i][1]);
    await icon(s, mons[i][0], x + 0.9, 2.3, 0.9, NAVY, mons[i][1]);
    tb(s, mons[i][1], { x, y: 3.22, w: 2.7, h: 0.35, align: "center", bold: true, color: NAVY });
    tb(s, mons[i][2], { x, y: 3.57, w: 2.7, h: 0.3, fontSize: 14, align: "center", color: MID });
  }
  tb(s, "\u201CHas anything changed?\u201D", { x: 0.6, y: 4.3, w: 8.8, h: 0.6, fontSize: 24, italic: true, color: TEAL, align: "center" });

  // 6 ------------------------------------------------------------------
  s = slide("Fraud is 1 in 100", [
    "Each dot is an application. One of them is fraud.",
    "When fraudsters change, one dot changes and the other 99 stay the same. The monitor looks at all 100 together, so the picture hardly moves.",
    "That is why the model can get clearly worse while the monitor stays quiet.",
    "Detail if asked: the fraud rate in the benchmark is 1.10%.",
    "NEXT: Could we fix this by simply looking at more applications?",
  ]);
  for (let r = 0; r < 10; r++) for (let c = 0; c < 10; c++) {
    const f = r === 4 && c === 6;
    s.addShape(pres.shapes.OVAL, { x: 0.9 + c * 0.37, y: 1.35 + r * 0.37, w: 0.25, h: 0.25, fill: { color: f ? ORANGE : GREY }, line: { color: f ? ORANGE : GREY }, objectName: f ? "fraud dot" : `dot ${r}-${c}` });
  }
  tb(s, "1 changes", { x: 5.5, y: 1.9, w: 3.9, h: 0.7, fontSize: 34, bold: true, color: ORANGE, fontFace: "Cambria" });
  tb(s, "99 do not", { x: 5.5, y: 2.6, w: 3.9, h: 0.7, fontSize: 34, bold: true, color: MID, fontFace: "Cambria" });
  tb(s, "Monitors look at everyone together", { x: 5.5, y: 3.55, w: 3.9, h: 0.5, fontSize: 18 });

  // 7 ------------------------------------------------------------------
  sec("Why it happens and our idea");
  s = slide("Rarer fraud needs far more data", [
    "Yes, more data helps, but the price climbs quickly. This is our first contribution.",
    "If fraud becomes 10 times rarer, the monitor needs about 100 times more applications to notice the same change. The rule is one over the fraud rate, squared.",
    "The reason is simple. Rarer fraud gives a weaker signal, and beating random noise takes data that grows with the square of how weak the signal is.",
    "We derived this mathematically and checked it on simulated data: theory predicts a power of 2, and we measured between 1.84 and 2.27. We could not test it on the bank benchmark.",
    "Detail if asked: it covers monitors that look at the pooled population, such as PSI, KS on one feature and the alert rate. A monitor that has true labels needs only 1 over the fraud rate.",
    "NEXT: So instead of only collecting more data, we look in a smarter place.",
  ]);
  s.addChart(pres.charts.BAR, [{ name: "Data needed", labels: ["3% fraud", "1% fraud", "0.3% fraud"], values: [1, 9, 100] }], {
    ...chartBase(), x: 0.6, y: 1.3, w: 5.4, h: 3.75, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.teal, HEX.teal, HEX.orange], valAxisMaxVal: 115,
    dataLabelFontSize: 22, dataLabelFormatCode: '0"\u00D7"', catAxisLabelFontSize: 16, showTitle: true, title: "Applications needed (relative)", titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.mid,
    altText: "Column chart of relative data needed: 1x at 3% fraud, 9x at 1%, 100x at 0.3%" });
  tb(s, "10\u00D7 rarer", { x: 6.3, y: 1.9, w: 3.1, h: 0.65, fontSize: 32, bold: true, color: NAVY, fontFace: "Cambria", align: "center" });
  tb(s, "100\u00D7 more data", { x: 6.3, y: 2.6, w: 3.1, h: 0.65, fontSize: 32, bold: true, color: ORANGE, fontFace: "Cambria", align: "center" });
  tb(s, "Theory, supported by simulation", { x: 6.3, y: 3.6, w: 3.1, h: 0.4, fontSize: 14, color: MID, align: "center" });

  // 8 ------------------------------------------------------------------
  s = slide("Our idea: watch where fraud moves", [
    "This is our second contribution, the Fraud-Weighted Drift Test, or FWDT.",
    "Imagine lining up all applications by score, from low to high. Fraud normally sits on the right. When it mimics good customers, it slides to the left.",
    "Ordinary monitors treat every part of this line the same. FWDT gives each part a weight based on how fraud-heavy it normally is. So most of its attention goes to the highest scores, which fraud leaves when it mimics.",
    "It is like guarding a building when you know which door the thief uses: you watch that door.",
    "It needs one past month with confirmed labels to learn the weights. After that it needs no labels, and it is very cheap to run.",
    "Detail if asked: 20 score bins. Each weight is the difference between the fraud and good-customer shares of that bin, divided by the overall share. The shading is a sketch, not measured weights. The alarm is one-sided. It assumes fraud moves toward good customers, which is how our mimicry works, so these results are a best case.",
    "NEXT: Does it work? Here is how we tested it.",
  ]);
  tb(s, [{ text: "FWDT: ", options: { bold: true, color: TEAL } }, { text: "Fraud-Weighted Drift Test" }], { x: 0.6, y: 1.25, w: 8.8, h: 0.5, fontSize: 20 });
  s.addShape(pres.shapes.LEFT_ARROW, { x: 2.2, y: 2.15, w: 5.6, h: 0.75, fill: { color: ORANGE }, line: { color: ORANGE }, objectName: "mimicry arrow" });
  tb(s, "fraud slides this way when it mimics", { x: 2.6, y: 2.15, w: 5.2, h: 0.75, fontSize: 16, bold: true, color: WHITE, align: "center" });
  const fade = [82, 82, 82, 82, 80, 76, 68, 52, 30, 0]; // schematic: weight rises with score
  for (let i = 0; i < 10; i++) s.addShape(pres.shapes.RECTANGLE, { x: 0.6 + i * 0.885, y: 3.1, w: 0.835, h: 0.8, fill: { color: TEAL, transparency: fade[i] }, line: { color: WHITE }, objectName: `score band ${i + 1}` });
  tb(s, "Low score", { x: 0.6, y: 4.0, w: 2.5, h: 0.35, fontSize: 16, color: MID });
  tb(s, "High score", { x: 6.9, y: 4.0, w: 2.5, h: 0.35, fontSize: 16, color: MID, align: "right" });
  tb(s, "Darker = FWDT pays more attention", { x: 0.6, y: 4.5, w: 8.8, h: 0.4, fontSize: 18, bold: true, color: TEAL, align: "center" });

  // 9 ------------------------------------------------------------------
  sec("What we found");
  s = slide("How we tested it", [
    "The test has three steps. Take a batch of applications. Make its fraud mimic good customers. Then see whether each monitor raises an alarm.",
    "We repeat this hundreds of times for most monitors and count how often each one alarms. That is the number on the next slides.",
    "The data is Bank Account Fraud, a public benchmark with 1 million applications per version. We use three versions: Base, IV and V. IV and V have extra changes over time built in.",
    "Every monitor is set to give a false alarm about 5% of the time, so the comparison is fair.",
    "Detail if asked: five seeds, 300 batches per setting (100 for MMD and 50 for C2ST), batches of 1,000 to 50,000. Training is on months 0 to 4, alarm levels are set on month 5, and months 6 and 7 are used for natural change.",
    "NEXT: First result.",
  ]);
  const steps = [[fa.FaLayerGroup, "Take a batch"], [fa.FaTheaterMasks, "Make its fraud mimic"], [fa.FaBell, "Does the alarm ring?"]];
  for (let i = 0; i < 3; i++) {
    const x = 1.25 + i * 3.05;
    await icon(s, steps[i][0], x, 1.5, 1.3, i === 1 ? ORANGE : NAVY, steps[i][1]);
    tb(s, steps[i][1], { x: x - 0.65, y: 2.95, w: 2.6, h: 0.4, align: "center", bold: true, color: NAVY });
    if (i < 2) arrow(s, x + 1.75, 1.99, 0.85);
  }
  card(s, 0.6, 3.8, 8.8, 0.95, "data card");
  tb(s, "Bank Account Fraud: 3 versions (Base, IV, V), 1 million applications each", { x: 0.6, y: 3.8, w: 8.8, h: 0.95, align: "center", fontSize: 18 });

  // 10 -----------------------------------------------------------------
  s = slide("Standard monitors mostly miss it", [
    "This shows how often each monitor raised the alarm, out of 100 batches where fraud was mimicking.",
    "The five standard monitors, in grey, alarm between 8 and 25 times. Remember that 5 would happen by pure chance.",
    "Simply counting flagged applications, the alert rate, does much better, at 78. FWDT is highest at 91.",
    "This is at 3% fraud. At 1% fraud, closer to real life, everyone struggles: FWDT alarms 27 times and the flag count 23. That is the rarity problem from before.",
    "Detail if asked: Base version, batches of 20,000. In IV FWDT reaches 96 against 73 for the flag count, and in V 100 against 95. At 1% fraud FWDT reaches 31 in IV and 51 in V.",
    "NEXT: Another way to compare them is to ask how much data each one needs.",
  ]);
  s.addChart(pres.charts.BAR, [{ name: "Alarms per 100 batches", labels: ["FWDT (ours)", "Number flagged", "KS", "PSI", "BBSD", "MMD", "C2ST"], values: [91, 78, 25, 20, 17, 8, 8] }], {
    ...chartBase(), x: 0.6, y: 1.7, w: 6.0, h: 3.35, barDir: "bar", catAxisOrientation: "maxMin", barGapWidthPct: 35, valAxisMaxVal: 100,
    chartColors: [HEX.teal, HEX.navy, HEX.grey, HEX.grey, HEX.grey, HEX.grey, HEX.grey], catAxisLabelFontSize: 16,
    altText: "Bar chart of alarms per 100 batches: FWDT 91, number flagged 78, KS 25, PSI 20, BBSD 17, MMD 8, C2ST 8" });
  tb(s, [{ text: "Alarms per 100 batches, " }, { text: "at 3% fraud", options: { bold: true, color: ORANGE } }], { x: 0.6, y: 1.2, w: 6.0, h: 0.4, fontSize: 18 });
  card(s, 6.9, 1.7, 2.5, 2.9, "1% fraud card");
  tb(s, "At 1% fraud", { x: 6.9, y: 1.85, w: 2.5, h: 0.4, bold: true, color: ORANGE, align: "center" });
  [["FWDT", "27", TEAL], ["Number flagged", "23", NAVY], ["All others", "\u2264 10", MID]].forEach(([n, v, col], i) => {
    tb(s, n, { x: 7.05, y: 2.45 + i * 0.65, w: 1.45, h: 0.5, fontSize: 14 });
    tb(s, v, { x: 8.45, y: 2.45 + i * 0.65, w: 0.8, h: 0.5, fontSize: 20, bold: true, color: col, align: "right" });
  });

  // 11 -----------------------------------------------------------------
  s = slide("FWDT needs less data", [
    "Here a lower bar is better. It shows how many applications a monitor needs to catch mimicry 80% of the time.",
    "FWDT needs roughly half the data of simply counting flags. The five standard monitors are not on the chart, because they did not get there even with 50,000 applications.",
    "I want to be honest about this result. At batches of 20,000, FWDT alarmed more often than the flag count in all 15 paired runs, but with only five repeats per version we cannot call the difference statistically significant.",
    "Detail if asked: at 3% fraud. FWDT 13,335, 10,874 and 5,596; alert rate 21,515, 28,476 and 9,983. These are interpolated between tested batch sizes, so I show rounded values. A monitor that has the true labels needs only about 2,000 or fewer, but those labels arrive late.",
    "NEXT: FWDT is good at one job. It also has a clear weakness.",
  ]);
  s.addChart(pres.charts.BAR, [
    { name: "Number flagged", labels: ["Base", "IV", "V"], values: [22, 28, 10] },
    { name: "FWDT (ours)", labels: ["Base", "IV", "V"], values: [13, 11, 6] },
  ], { ...chartBase(), x: 0.6, y: 1.25, w: 5.7, h: 3.8, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [C.text2, C.accent1], valAxisMaxVal: 33,
    dataLabelFormatCode: '0"k"', catAxisLabelFontSize: 16, showLegend: true, legendPos: "b", showTitle: true, title: "Applications needed to catch mimicry 80% of the time, at 3% fraud", titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.mid,
    altText: "Column chart in thousands. Number flagged: Base 22, IV 28, V 10. FWDT: Base 13, IV 11, V 6" });
  card(s, 6.6, 1.6, 2.8, 1.75, "standard monitors card");
  tb(s, "> 50k", { x: 6.6, y: 1.75, w: 2.8, h: 0.7, fontSize: 34, bold: true, color: ORANGE, fontFace: "Cambria", align: "center" });
  tb(s, "for all five standard monitors", { x: 6.8, y: 2.45, w: 2.4, h: 0.7, fontSize: 16, align: "center" });
  tb(s, "Ahead in 15 of 15 runs, but not yet statistically significant", { x: 6.6, y: 3.65, w: 2.8, h: 0.9, fontSize: 14, color: MID, align: "center" });

  // 12 -----------------------------------------------------------------
  s = slide("But no single monitor sees everything", [
    "There are two kinds of change. On the left, only fraud changes. On the right, the whole customer base changes, for example because a new kind of customer starts applying.",
    "Standard monitors mostly miss the first and catch the second. That is PSI, KS, MMD, C2ST and BBSD. FWDT is mostly the other way round, as long as it has enough data.",
    "Why does FWDT miss the second? In that case good customers drift toward higher scores. That is the opposite direction to the one FWDT watches, so it stays silent.",
    "So these are not competitors. They cover for each other.",
    "Detail if asked: when we shift good customers, the standard monitors alarm in 100% of batches and FWDT in 0%. Under the natural change in months 6 and 7, FWDT practically never alarms in Base or IV. In V it does alarm at 3% fraud with large batches. The number flagged reacts to both.",
    "NEXT: Before I conclude, three limits of this work.",
  ]);
  const cols = [["Only fraud changes", 3.6], ["Everyone changes", 6.6]];
  cols.forEach(([t, x]) => tb(s, t, { x, y: 1.35, w: 2.8, h: 0.5, bold: true, color: NAVY, align: "center" }));
  const rows = [["Standard\nmonitors", false, true, 2.0], ["FWDT", true, false, 3.5]];
  for (const [name, a, b, y] of rows) {
    tb(s, name, { x: 0.6, y, w: 2.7, h: 1.3, fontSize: 20, bold: true, color: NAVY });
    for (const [ok, x] of [[a, 3.6], [b, 6.6]]) {
      card(s, x, y, 2.8, 1.3, `${name.replace("\n", " ")} ${ok ? "sees" : "misses"}`);
      await icon(s, ok ? fa.FaCheck : fa.FaTimes, x + 0.35, y + 0.3, 0.7, ok ? TEAL : ORANGE, ok ? "sees it" : "misses it");
      tb(s, ok ? "Mostly\nsees it" : "Mostly\nmisses it", { x: x + 1.25, y, w: 1.45, h: 1.3, fontSize: 18, bold: true, color: ok ? TEAL : ORANGE });
    }
  }

  // 13 -----------------------------------------------------------------
  s = slide("Three limits of this work", [
    "First, all our bank results come from one public benchmark. Testing a second dataset is our next step.",
    "Second, we ran five repeats. FWDT's lead over the flag count is consistent, but not yet statistically significant.",
    "Third, our mimicry is simulated, and it moves in the direction FWDT expects. A fraudster who deliberately hides from FWDT is still an open question.",
    "Detail if asked: IEEE-CIS is a candidate second dataset. With five seeds the smallest possible sign-test p-value is 0.0625.",
    "NEXT: So what should a bank do?",
  ]);
  const lims = [[fa.FaDatabase, "One benchmark", "a second dataset is next"], [fa.FaRedo, "Five repeats", "FWDT\u2019s lead is not yet significant"], [fa.FaUserSecret, "Simulated mimicry", "a hiding attacker is not tested"]];
  for (let i = 0; i < 3; i++) {
    const y = 1.45 + i * 1.15;
    await icon(s, lims[i][0], 0.8, y, 0.85, NAVY, lims[i][1]);
    tb(s, lims[i][1], { x: 2.0, y, w: 3.0, h: 0.85, fontSize: 22, bold: true, color: NAVY });
    tb(s, lims[i][2], { x: 5.0, y, w: 4.4, h: 0.85, fontSize: 18 });
  }

  // 14 -----------------------------------------------------------------
  sec("What to do");
  s = pres.addSlide({ masterName: "Closing", sectionTitle: section });
  s.addText("Watch everyone, watch fraud, then confirm", { placeholder: "title" });
  const act = [[fa.FaUsers, "Standard monitor", "for changes in everyone"], [fa.FaCrosshairs, "FWDT", "for changes in fraud"], [fa.FaCheckDouble, "Late labels", "to confirm the alarm"]];
  for (let i = 0; i < 3; i++) {
    const x = 0.7 + i * 2.95;
    await icon(s, act[i][0], x + 0.85, 1.7, 1.0, i === 1 ? ORANGE : TEAL, act[i][1]);
    tb(s, act[i][1], { x, y: 2.85, w: 2.7, h: 0.45, fontSize: 20, bold: true, color: WHITE, align: "center" });
    tb(s, act[i][2], { x, y: 3.3, w: 2.7, h: 0.4, fontSize: 16, color: LIGHT, align: "center" });
  }
  s.addText([
    { text: "Thank you. Questions?", options: { bold: true, fontSize: 20, breakLine: true } },
    { text: "github.com/Shubham19-bit/fraud-drift-monitoring", options: { fontSize: 14 } },
  ], { placeholder: "body" });
  s.addNotes([
    "Three things to take home. Use a standard monitor to notice when everyone changes. Use a targeted monitor like FWDT to notice when only fraud changes. And when the true labels arrive, use them to confirm.",
    "Thank you. I am happy to take questions.",
  ].join("\n\n"));

  sec("Backup");
  // 15 (backup) -----------------------------------------------------------------
  s = slide("Backup: smarter attackers", [
    "BACKUP: show only if someone asks about smarter attackers.",
    "We tried three attackers. The first just copies good customers. The second also knows what the monitors check. The third knows the model itself and changes whatever lowers its score most.",
    "The orange bars show how much fraud gets past the model. The third attacker is devastating: 99 of 100 frauds the model used to catch now get through.",
    "But look at the teal bars. FWDT catches that attack almost every time, because pushing scores that low leaves a visible mark.",
    "Knowing the monitors did not help the second attacker, because the standard monitors were nearly blind already.",
    "One caution: our strongest attacker did not try to hide. A careful attacker who stays under the alarm level is still an open question.",
    "Detail if asked: Base, batches of 20,000, 1% fraud, full-strength attack on 5 features. FWDT power is 0.64, 0.65 and 0.98.",
    "Why these numbers are higher than in the main talk: here fraud copies good customers fully, not halfway, and we count only frauds the model used to catch.",
  ]);
  s.addChart(pres.charts.BAR, [
    { name: "Caught frauds that now get through (of 100)", labels: ["Copies customers", "Knows the monitors", "Knows the model"], values: [62, 61, 99] },
    { name: "FWDT raises the alarm (of 100)", labels: ["Copies customers", "Knows the monitors", "Knows the model"], values: [64, 65, 98] },
  ], { ...chartBase(), x: 0.6, y: 1.65, w: 8.8, h: 3.45, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: [C.accent2, C.accent1], valAxisMaxVal: 115,
    catAxisLabelFontSize: 16, dataLabelFontSize: 18, showLegend: true, legendPos: "b",
    altText: "Column chart. Frauds that get through: 62, 61, 99. FWDT alarms: 64, 65, 98" });
  tb(s, "Full copying (not halfway), 1% fraud", { x: 0.6, y: 1.2, w: 8.8, h: 0.4, fontSize: 18 });

  // 16 (backup) -----------------------------------------------------------------
  s = slide("Backup: retraining is not a cure", [
    "BACKUP: show only if someone asks whether the bank should retrain.",
    "A natural reaction to an alarm is to retrain the model. We simulated that, and it changed the total cost by at most 3.4% compared with doing nothing.",
    "It also had a side effect. Older customers, aged 50 and over, are already wrongly flagged more often than younger ones, and retraining made that gap wider in all four versions we tested.",
    "This is one simulated setting with assumed costs, so treat it as a warning, not a general rule.",
    "Detail if asked: costs are measured on months 6 and 7, in Base, II, III and V. The gap in false positive rate grew by 0.001 to 0.027.",
  ]);
  const st = [["\u2264 3.4%", "change in cost from retraining", TEAL, fa.FaCoins], ["Wider gap", "in false alarms between older and younger customers", ORANGE, fa.FaBalanceScale]];
  for (let i = 0; i < 2; i++) {
    const x = 0.6 + i * 4.55;
    card(s, x, 1.45, 4.25, 2.9, st[i][0]);
    await icon(s, st[i][3], x + 1.75, 1.65, 0.75, st[i][2], st[i][0]);
    tb(s, st[i][0], { x, y: 2.5, w: 4.25, h: 0.75, fontSize: 38, bold: true, color: st[i][2], fontFace: "Cambria", align: "center" });
    tb(s, st[i][1], { x: x + 0.5, y: 3.3, w: 3.25, h: 0.75, fontSize: 16, align: "center" });
  }
  tb(s, "One simulated setting", { x: 0.6, y: 4.6, w: 8.2, h: 0.3, fontSize: 12, color: MID });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
