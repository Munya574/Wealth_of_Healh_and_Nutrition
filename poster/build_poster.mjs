import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = "/Users/cocoyang/Wealth_of_Healh_and_Nutrition";
const SKILL_DIR = "/Users/cocoyang/.codex/plugins/cache/openai-primary-runtime/presentations/26.921.10847/skills/presentations";
const TMP_DIR = path.join(workspaceDir, "poster", ".build");
const FINAL_PPTX = path.join(workspaceDir, "poster", "Wealth_of_Nutrition_and_Body_Poster.pptx");
const RUNTIME_PYTHON = "/Users/cocoyang/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3";
await fs.mkdir(TMP_DIR, { recursive: true });

const presentation = Presentation.create({ slideSize: { width: 1920, height: 1080 } });
const slide = presentation.slides.add();
slide.background.fill = "#F4F7F8";

function rect(left, top, width, height, fill, radius = 0) {
  return slide.shapes.add({
    geometry: radius ? "roundRect" : "rect",
    position: { left, top, width, height },
    fill,
    line: { fill: "none", width: 0 },
    ...(radius ? { borderRadius: radius } : {}),
  });
}

function textBox(text, left, top, width, height, opts = {}) {
  const box = slide.shapes.add({
    geometry: "textbox",
    position: { left, top, width, height },
    fill: "none",
    line: { fill: "none", width: 0 },
  });
  box.text = text;
  box.text.style = {
    typeface: "Arial",
    fontSize: opts.fontSize ?? 24,
    bold: opts.bold ?? false,
    color: opts.color ?? "#17343B",
    autoFit: "shrinkText",
    verticalAlignment: opts.verticalAlignment ?? "top",
    ...(opts.alignment ? { alignment: opts.alignment } : {}),
  };
  return box;
}

// Header
rect(0, 0, 1920, 178, "#123B43");
textBox("WEALTH OF NUTRITION & BODY", 72, 35, 1230, 68, {
  fontSize: 48, bold: true, color: "#FFFFFF",
});
textBox("Identifying current metabolic-health status and translating observed gaps into safe, practical guidance", 76, 102, 1350, 42, {
  fontSize: 23, color: "#DCEDEF",
});
textBox("AI4ALL Ignite  |  Group 12C", 1480, 50, 360, 38, {
  fontSize: 22, bold: true, color: "#75E1D0", alignment: "right",
});
textBox("NHANES 2011–2018", 1480, 96, 360, 34, {
  fontSize: 20, color: "#FFFFFF", alignment: "right",
});

// Research question band
rect(54, 202, 1812, 104, "#DDEDEA", 18);
textBox("RESEARCH QUESTION", 82, 222, 270, 26, { fontSize: 18, bold: true, color: "#147B73" });
textBox("What can the data support about current metabolic-health status, and what should the system refuse to claim?", 82, 254, 1720, 36, {
  fontSize: 27, bold: true, color: "#123B43",
});

// Left column: problem, approach, findings
textBox("WHY IT MATTERS", 68, 346, 420, 34, { fontSize: 22, bold: true, color: "#147B73" });
textBox("Metabolic syndrome combines abnormalities in waist, blood pressure, blood lipids, and blood sugar. Consumer tools often provide generic advice without stating what the available evidence can support.", 68, 388, 505, 122, { fontSize: 21 });

textBox("OUR APPROACH", 68, 536, 420, 34, { fontSize: 22, bold: true, color: "#147B73" });
textBox("We built tiered logistic-regression models for current-status assessment and a separate recommendation engine that uses observed, changeable gaps, official guidance, and safety checks.", 68, 578, 505, 118, { fontSize: 21 });

textBox("KEY FINDINGS", 68, 728, 420, 34, { fontSize: 22, bold: true, color: "#147B73" });
textBox("• Behavior-only prediction reached a real ceiling.\n• Adding broad food-pattern variables did not improve ranking.\n• Richer measured information supported stronger assessment.\n• Assessment and recommendations require different evidence.", 68, 770, 505, 176, { fontSize: 21 });

// Middle column: evidence image and result metrics
textBox("EVIDENCE", 625, 346, 390, 34, { fontSize: 22, bold: true, color: "#147B73" });
const aucBytes = await fs.readFile(path.join(workspaceDir, "figures/technical/validation/development_vs_external_auc.png"));
slide.images.add({
  blob: aucBytes,
  contentType: "image/png",
  alt: "Development and external-cycle ROC-AUC by information tier",
  fit: "contain",
  position: { left: 615, top: 388, width: 650, height: 410 },
});
textBox("0.850", 650, 810, 180, 58, { fontSize: 40, bold: true, color: "#123B43", alignment: "center" });
textBox("R3 external ROC-AUC", 630, 866, 220, 34, { fontSize: 18, color: "#53666B", alignment: "center" });
textBox("0.896", 1006, 810, 180, 58, { fontSize: 40, bold: true, color: "#123B43", alignment: "center" });
textBox("R4-D3 external ROC-AUC", 978, 866, 236, 34, { fontSize: 18, color: "#53666B", alignment: "center" });
textBox("Untouched NHANES 2011–2012 cycle. Temporal external-cycle evidence, not clinical validation.", 630, 917, 590, 52, { fontSize: 17, color: "#53666B", alignment: "center" });

// Right column: prototype + safeguards
textBox("PROTOTYPE", 1322, 346, 390, 34, { fontSize: 22, bold: true, color: "#147B73" });
const appBytes = await fs.readFile(path.join(workspaceDir, "figures/product/results_page.png"));
slide.images.add({
  blob: appBytes,
  contentType: "image/jpeg",
  alt: "Local Streamlit prototype results page",
  fit: "contain",
  position: { left: 1322, top: 388, width: 500, height: 420 },
});
textBox("RESPONSIBLE-AI BOUNDARIES", 1322, 820, 500, 34, { fontSize: 22, bold: true, color: "#147B73" });
textBox("The prototype reports qualitative bands or Inconclusive, avoids exact personal percentages, audits subgroup performance, and limits recommendations to observed gaps. It is an educational research prototype, not diagnosis, future-risk prediction, or treatment advice.", 1322, 862, 500, 118, { fontSize: 19 });

// Footer
rect(0, 1000, 1920, 80, "#123B43");
textBox("Ethan Rodriguez  ·  Grace Pimentel  ·  Coco Yang  ·  Bonnie Chen  ·  Torhira Aminu  ·  Chilawo Munene  ·  Ransford Antwi", 52, 1018, 1390, 28, {
  fontSize: 17, color: "#FFFFFF",
});
textBox("github.com/Munya574/Wealth_of_Healh_and_Nutrition", 1450, 1018, 420, 28, {
  fontSize: 17, bold: true, color: "#75E1D0", alignment: "right",
});

slide.speakerNotes.textFrame.setText([
  "Sources:",
  "Project repository and final-showcase-release branch: https://github.com/Munya574/Wealth_of_Healh_and_Nutrition",
  "CDC NHANES: https://www.cdc.gov/nchs/nhanes/",
  "Alberti et al. (2009), Harmonizing the Metabolic Syndrome, Circulation.",
  "External-cycle AUC values and limitations: reports/final_project/VALIDATION_REPORT.md in the project repository.",
].join("\n"));

const candidatePath = path.join(TMP_DIR, "candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

const { finalizePresentation } = await import(pathToFileURL(
  path.join(SKILL_DIR, "container_tools/artifact_tool_utils.mjs")
).href);
const result = await finalizePresentation({
  explicitTotalSlideCount: 1,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
  workspaceDir,
  candidatePath,
  finalPath: FINAL_PPTX,
  pythonExecutable: RUNTIME_PYTHON,
  integrityValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "18288000,10287000", "--validate-heading-fit"],
  fontPolicy: { basis: "design", families: ["Arial"] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(workspaceDir, ".poster-build", "poster.validation.json"),
});
console.log(JSON.stringify(result, null, 2));
