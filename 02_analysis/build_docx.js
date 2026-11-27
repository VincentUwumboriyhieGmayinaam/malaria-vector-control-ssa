// Builds the Lancet-style results document with APA tables/figures from report_content.json
const fs = require("fs");
const path = require("path");
const ML = path.join(process.env.MALARIA_SSA_WORK || path.join(__dirname, "..", "work"), "ml");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, BorderStyle, AlignmentType,
  ImageRun, PageBreak, PageOrientation, HeadingLevel, Footer, PageNumber, ShadingType, VerticalAlign,
} = require("docx");

const C = JSON.parse(fs.readFileSync(path.join(ML, "report_content.json"), "utf8"));
const FONT = "Arial";
const PORTRAIT_W = 11906 - 2 * 1300;   // A4 content width (DXA) with 1300 margins
const LAND_W = 16838 - 2 * 1100;
const RULE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
const THIN = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };

function runs(list, base = {}) {
  return list.map(r => new TextRun({ text: r.text, bold: r.bold || base.bold, italics: r.italics || base.italics, font: FONT, size: base.size || 22 }));
}
function para(text, opt = {}) {
  return new Paragraph({
    spacing: { after: opt.after ?? 120, before: opt.before ?? 0, line: opt.line ?? 300 },
    alignment: opt.align || AlignmentType.LEFT, keepNext: opt.keepNext || false,
    children: Array.isArray(text) ? runs(text, opt) : [new TextRun({ text, bold: opt.bold, italics: opt.italics, font: FONT, size: opt.size || 22 })],
  });
}
function heading(b) {
  const lvl = b.level === 1 ? HeadingLevel.HEADING_1 : HeadingLevel.HEADING_2;
  return new Paragraph({ heading: lvl, children: [new TextRun({ text: b.text, font: FONT })] });
}

function cell(text, w, o = {}) {
  const align = o.first ? AlignmentType.LEFT : AlignmentType.CENTER;
  return new TableCell({
    width: { size: w, type: WidthType.DXA },
    borders: { top: o.top || NONE, bottom: o.bottom || NONE, left: NONE, right: NONE },
    margins: { top: 30, bottom: 30, left: 70, right: 70 },
    verticalAlign: o.header ? VerticalAlign.BOTTOM : VerticalAlign.CENTER,
    shading: o.shade ? { fill: "F2F2F2", type: ShadingType.CLEAR, color: "auto" } : undefined,
    children: [new Paragraph({
      alignment: align, spacing: { after: 0, before: 0, line: 240 },
      children: [new TextRun({ text: String(text ?? ""), font: FONT, size: o.size || 17, bold: o.bold, italics: o.italics })],
    })],
  });
}

function apaTable(b, totalW) {
  const sum = b.widths.reduce((a, x) => a + x, 0);
  const widths = b.widths.map(x => Math.floor(x * totalW / sum));
  widths[0] += totalW - widths.reduce((a, x) => a + x, 0);
  const out = [];
  out.push(new Paragraph({ keepNext: true, spacing: { before: 120, after: 40 }, children: [new TextRun({ text: `Table ${b.num}`, bold: true, font: FONT, size: 22 })] }));
  out.push(new Paragraph({ keepNext: true, spacing: { after: 120 }, children: [new TextRun({ text: b.title, italics: true, font: FONT, size: 22 })] }));
  const rows = [];
  rows.push(new TableRow({
    tableHeader: true,
    children: b.header.map((h, i) => cell(h, widths[i], { header: true, first: i === 0, top: RULE, bottom: THIN, bold: false })),
  }));
  b.rows.forEach((r, k) => {
    const last = k === b.rows.length - 1;
    rows.push(new TableRow({
      cantSplit: true,
      children: r.cells.map((t, i) => cell(t, widths[i], {
        first: i === 0, bottom: last ? RULE : undefined,
        bold: r.bold || (r.group && i === 0), italics: r.sub && i === 0 && !r.group ? false : false,
        shade: r.group,
      })),
    }));
  });
  out.push(new Table({ width: { size: totalW, type: WidthType.DXA }, columnWidths: widths, rows }));
  out.push(new Paragraph({
    spacing: { before: 80, after: 240, line: 240 },
    children: [new TextRun({ text: "Note. ", italics: true, font: FONT, size: 17 }), new TextRun({ text: b.note, font: FONT, size: 17 })],
  }));
  return out;
}

function figure(b) {
  const img = fs.readFileSync(b.path);
  // read PNG size from IHDR
  const w = img.readUInt32BE(16), h = img.readUInt32BE(20);
  const wPx = Math.round(b.width_in * 96), hPx = Math.round(wPx * h / w);
  return [
    new Paragraph({ keepNext: true, spacing: { before: 120, after: 40 }, children: [new TextRun({ text: `Figure ${b.num}`, bold: true, font: FONT, size: 22 })] }),
    new Paragraph({ keepNext: true, spacing: { after: 120 }, children: [new TextRun({ text: b.title, italics: true, font: FONT, size: 22 })] }),
    new Paragraph({ keepNext: true, alignment: AlignmentType.CENTER, spacing: { after: 80 },
      children: [new ImageRun({ type: "png", data: img, transformation: { width: wPx, height: hPx },
        altText: { title: `Figure ${b.num}`, description: b.title, name: `Figure ${b.num}` } })] }),
    new Paragraph({ spacing: { after: 240, line: 240 },
      children: [new TextRun({ text: "Note. ", italics: true, font: FONT, size: 17 }), new TextRun({ text: b.caption, font: FONT, size: 17 })] }),
  ];
}

const footer = () => new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] });
const portrait = { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1300, right: 1300 } } };
const landscape = { page: { size: { width: 11906, height: 16838, orientation: PageOrientation.LANDSCAPE }, margin: { top: 1100, bottom: 1100, left: 1100, right: 1100 } } };

// ---------- assemble sections ----------
const sections = [];
let cur = [];
function flush(props) { if (cur.length) { sections.push({ properties: props, footers: { default: footer() }, children: cur }); cur = []; } }

// Title page + narrative
cur.push(new Paragraph({ spacing: { after: 200, line: 320 }, children: [new TextRun({ text: C.title, bold: true, font: FONT, size: 30 })] }));
cur.push(para(C.subtitle, { italics: true, size: 22 }));
cur.push(para(C.meta, { size: 20, after: 240 }));
const narrative = C.blocks.filter(b => b.type === "heading" || b.type === "para");
const tables = C.blocks.filter(b => b.type === "table");
const figs = C.blocks.filter(b => b.type === "figure");
narrative.forEach(b => {
  if (b.type === "heading") cur.push(heading(b));
  else cur.push(para(b.runs, { line: 320, after: 140 }));
});
// Tables
cur.push(new Paragraph({ children: [new PageBreak()] }));
cur.push(heading({ text: "Tables", level: 1 }));
let tLand = false;
tables.forEach((b, i) => {
  if (b.landscape) {
    const hd = i === 0 ? cur.pop() : null;
    if (i === 0) cur.pop();
    flush(portrait);
    if (hd) cur.push(hd);
    apaTable(b, LAND_W).forEach(x => cur.push(x));
    flush(landscape);
    tLand = true;
  } else {
    if (i > 0 && !tLand) cur.push(new Paragraph({ children: [new PageBreak()] }));
    tLand = false;
    apaTable(b, PORTRAIT_W).forEach(x => cur.push(x));
  }
});
// Figures
if (!tLand) cur.push(new Paragraph({ children: [new PageBreak()] }));
cur.push(heading({ text: "Figures", level: 1 }));
figs.forEach((b, i) => {
  if (i > 0) cur.push(new Paragraph({ children: [new PageBreak()] }));
  figure(b).forEach(x => cur.push(x));
});
// Appendix
let afterLand = false;
cur.push(new Paragraph({ children: [new PageBreak()] }));
C.appendix.forEach(b => {
  if (b.type === "heading") cur.push(heading(b));
  else if (b.type === "para") cur.push(para(b.runs, { line: 300 }));
  else if (b.type === "figure") {
    if (!afterLand) cur.push(new Paragraph({ children: [new PageBreak()] }));
    afterLand = false;
    figure(b).forEach(x => cur.push(x));
  }
  else if (b.type === "table") {
    if (b.landscape) {
      flush(portrait);
      apaTable(b, LAND_W).forEach(x => cur.push(x));
      flush(landscape);
      afterLand = true;
    } else {
      if (!afterLand) cur.push(new Paragraph({ children: [new PageBreak()] }));
      afterLand = false;
      apaTable(b, PORTRAIT_W).forEach(x => cur.push(x));
    }
  }
});
flush(portrait);

const doc = new Document({
  creator: "Dr. Klu's Project", title: "Paper 1 results",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 300, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true }, paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  sections,
});
Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(path.join(ML, "report", "Paper1_Results_Tables_Figures.docx"), buf);
  console.log("written", sections.length, "sections");
});
