// Severity points and complaint text: the same rules as src/civiclens/severity.py and the template
// in src/civiclens/complaint.py, for the one issue this version detects (damaged road).
// Points come from model/config.json; scripts/test_mobile.py compares the results with Python.
"use strict";

const Rules = (() => {
  const ROAD_NAMES = { highway: "a highway", main_road: "a main road", lane: "a lane" };
  const DURATION_NAMES = { under_week: "less than a week", one_to_four_weeks: "1 to 4 weeks", over_month: "more than a month" };

  function severity(report, cfg) {
    const s = cfg.severity;
    if (!report.labels.includes("damaged")) {
      return { level: "None", score: 0, reasons: ["No road issue was detected."], damage_level: null };
    }
    const p = report.confidence.damaged, est = s.damage_level_estimate, reasons = [];
    const severe = p >= est.severe_min_probability, level = severe ? "severe" : "minor";
    const base = s.base[`damaged_${level}`];
    let score = base;
    reasons.push(`Damaged road, ${level} (estimated from ${severe ? "high " : ""}model confidence ${p.toFixed(2)}) (+${base})`);
    const add = (points, text) => {
      if (points > 0) {
        score += points;
        reasons.push(`${text} (+${points})`);
      }
    };
    add(s.road_type[report.road_type] || 0, `On ${ROAD_NAMES[report.road_type]} with more traffic`);
    if (report.near_school_or_hospital) add(s.near_school_or_hospital, "Near a school or hospital");
    add(s.duration[report.duration] || 0, `Present for ${DURATION_NAMES[report.duration]}`);
    if (!severe && p >= s.high_confidence.min_probability) {
      add(s.high_confidence.points, `The model is very confident (${p.toFixed(2)})`);
    }
    let band = "Low";
    for (const [name, cut] of Object.entries(s.levels).sort((a, b) => a[1] - b[1])) if (score >= cut) band = name;
    return { level: band, score, reasons, damage_level: level };
  }

  const ISSUE = { en: "damaged road surface (potholes / cracks)", hi: "टूटी हुई सड़क (गड्ढे / दरारें)" };
  const ROAD = {
    en: { highway: "a highway", main_road: "a main road", lane: "a local lane" },
    hi: { highway: "राजमार्ग", main_road: "मुख्य सड़क", lane: "गली" },
  };
  const DURATION = {
    en: DURATION_NAMES,
    hi: { under_week: "एक सप्ताह से कम", one_to_four_weeks: "1 से 4 सप्ताह", over_month: "एक महीने से अधिक" },
  };
  const LEVEL_HI = { Low: "कम", Medium: "मध्यम", High: "उच्च", Critical: "गंभीर" };

  function locationText(loc) {
    if (loc.address) return loc.address.trim();
    if (loc.lat != null && loc.lon != null) return `GPS ${loc.lat.toFixed(5)}, ${loc.lon.toFixed(5)}`;
    return "";
  }

  function complaint(report, lang) {
    if (!report.labels.includes("damaged")) return "";
    const where = locationText(report.location), road = ROAD[lang][report.road_type];
    const dur = DURATION[lang][report.duration], level = report.severity.level, near = report.near_school_or_hospital;
    if (lang === "hi") {
      let b = `महोदय/महोदया, मैं ${where || "नीचे दिए गए स्थान"} पर ${ISSUE.hi} की सूचना देना चाहता/चाहती हूँ`;
      b += road ? `, जो ${road} पर है।` : "।";
      if (dur) b += ` यह समस्या ${dur} से है।`;
      b += ` इसकी गंभीरता ${LEVEL_HI[level]} आँकी गई है।`;
      if (near) b += " पास में स्कूल या अस्पताल होने के कारण यह विशेष रूप से खतरनाक है।";
      b += ` कृपया जल्द से जल्द निरीक्षण और मरम्मत कराएँ। (सूचना तिथि: ${report.date})`;
      return `विषय: सड़क की मरम्मत हेतु शिकायत – ${ISSUE.hi}\n\n${b}\n\nधन्यवाद।`;
    }
    let b = `I wish to report ${ISSUE.en} at ${where || "the location given below"}`;
    b += road ? `, on ${road}.` : ".";
    if (dur) b += ` The problem has been present for ${dur}.`;
    b += ` It has been assessed as ${level} severity.`;
    if (near) b += " As a school or hospital is nearby, it is a particular risk to children and patients.";
    b += ` I request you to kindly arrange an inspection and repair at the earliest. (Reported on ${report.date}.)`;
    return `Subject: Request for inspection and repair of ${ISSUE.en}\n\n${b}\n\nThank you.`;
  }

  return { severity, complaint, locationText };
})();
