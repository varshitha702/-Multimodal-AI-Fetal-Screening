"""Decision-level fusion: one **Fetal health summary**, organised heart first (brief 3).

Rule-based and deliberately simple, so every output can be traced to a rule. The heart model (FOCUS), the head
models (HC18, FETAL_PLANES_DB) and the CTG model (UCI Cardiotocography) were trained on DIFFERENT patients, so there
is no paired data to learn or calibrate the fused output: these rules are illustrative, and learned (feature-level)
fusion with calibration is Phase-2 work that needs paired clinical data.

Sections and rules, in display order (most severe level wins overall):

Heart
  R1  CTG fetal heart-rate class = Pathological        -> Urgent review   (a pathological CTG always escalates)
  R2  CTG fetal heart-rate class = Suspect             -> Review recommended
  R3  Cardiothoracic AREA ratio >= 0.34 on a reliable measurement -> Review recommended (heart may be enlarged).
      ASE 2023 fetal echocardiography guideline (Moon-Grady et al., J Am Soc Echocardiogr 36:679-723, Table 3,
      p. 686): "measurement of cardiothoracic area ratio (normal <0.34)"; ISUOG 2023 (Carvalho et al., Ultrasound
      Obstet Gynecol 61:788-803): "A normal heart is usually no larger than one-third of the area of the chest."
      Not applied when TTA flags the measurement (R5 asks for a re-scan instead). The DIAMETER ratio (FOCUS CTR)
      stays information only: its published reference (Sirilert et al. 2019) depends on gestational age and its
      measurement method is not confirmed to match the FOCUS minor-axis definition.
  R4  Heart image, but the heart or thorax could not be found (no CTR) -> Review recommended (re-acquire)
  R5  CTR flagged low reliability by TTA               -> Review recommended (re-scan)
Growth
  R6  HC below the 3rd or above the 97th centile       -> Review recommended (INTERGROWTH-21st, |z| > 1.88)
Image quality
  R7  Ultrasound view not recognised (routing: re-acquire), or head image whose trans-thalamic plane was not
      confirmed (incl. measured with override or withheld) -> Review recommended (re-acquire)
  R8  HC measurement flagged low reliability by TTA    -> Review recommended (re-scan)
  R9  everything that was assessed is unremarkable     -> Routine
No input at all -> "Insufficient data". Inputs that were not provided are listed as "not assessed", never assumed
normal.
"""
from __future__ import annotations

from dataclasses import dataclass, field

LEVELS = ["Routine", "Review recommended", "Urgent review"]
SECTIONS = ["Heart", "Growth", "Image quality"]
Z_P3_P97 = 1.88       # INTERGROWTH-21st: 3rd / 97th centile = mean -/+ 1.88 SD (Papageorghiou et al., 2014)
RULES_VERSION = "fetal-health-rules-3"
# ASE 2023, Table 3 p. 686: "measurement of cardiothoracic area ratio (normal <0.34)"
CTAR_NORMAL_BELOW = 0.34
RULES = [
    "R1 Heart: CTG fetal heart-rate class Pathological -> Urgent review (a pathological CTG always escalates)",
    "R2 Heart: CTG fetal heart-rate class Suspect -> Review recommended",
    "R3 Heart: cardiothoracic area ratio >= 0.34 (ASE 2023: normal < 0.34) on a reliable measurement -> Review "
    "recommended (heart may be enlarged); the diameter ratio is reported for information only",
    "R4 Heart: heart image but heart or thorax not found (no CTR) -> Review recommended (re-acquire)",
    "R5 Heart: CTR flagged low reliability by TTA -> Review recommended (re-scan)",
    "R6 Growth: HC below the 3rd or above the 97th INTERGROWTH-21st centile (|z| > 1.88) -> Review recommended",
    "R7 Image quality: view not recognised, or trans-thalamic plane not confirmed -> Review recommended (re-acquire)",
    "R8 Image quality: HC flagged low reliability by TTA -> Review recommended (re-scan)",
    "R9 Everything assessed is unremarkable -> Routine; inputs not provided are listed as not assessed",
]
CAVEATS = [
    "The heart (FOCUS), head (HC18, FETAL_PLANES_DB) and CTG (UCI Cardiotocography) models were trained on different "
    "patients; there is no paired data, so these fusion rules are illustrative and the combined level is not "
    "calibrated. Learned fusion and its calibration are Phase-2 work requiring paired clinical data.",
    "Heart size uses the cardiothoracic area ratio against the ASE 2023 limit (normal < 0.34); the diameter ratio "
    "has no gestational-age-matched reference here and is shown for information. Detecting congenital heart "
    "disease from images is Phase-2 (needs hospital data and clinical validation).",
    "Academic research prototype, not a medical device; not for clinical decisions.",
]


@dataclass
class ScreeningInput:
    # ultrasound routing (None = no ultrasound image analysed)
    analysis_type: str | None = None             # "heart" | "head" | "rejected"
    # heart image
    heart_detected: bool | None = None           # heart and thorax both found
    ctr: float | None = None
    ctr_sd: float | None = None
    ctar: float | None = None
    heart_low_reliability: bool | None = None    # TTA flag on the CTR; None = TTA not run
    # head image
    plane_status: str | None = None              # "pass" | "warn" | "unavailable"
    plane_overridden: bool = False
    measurement_withheld: bool = False
    hc_mm: float | None = None
    hc_z_score: float | None = None              # needs gestational age + pixel spacing
    hc_centile: float | None = None
    low_reliability: bool | None = None          # TTA flag on the HC; None = TTA not run
    # CTG (fetal heart rate)
    ctg_class: str | None = None                 # "Normal" | "Suspect" | "Pathological"
    ctg_probability: float | None = None         # probability of ctg_class


@dataclass
class Driver:
    input: str
    finding: str
    level: str          # level this input alone implies ("Routine" for unremarkable findings)
    rule: str
    section: str = "Heart"


@dataclass
class Section:
    name: str
    findings: list[Driver]
    informational: list[str]
    not_assessed: list[str]


@dataclass
class ScreeningSummary:
    level: str
    drivers: list[Driver]                         # inputs that raised the level, most severe first
    unremarkable: list[Driver] = field(default_factory=list)
    not_assessed: list[str] = field(default_factory=list)
    informational: list[str] = field(default_factory=list)  # reported, not classified (e.g. CTR)
    sections: list[Section] = field(default_factory=list)   # Heart -> Growth -> Image quality
    caveats: list[str] = field(default_factory=lambda: list(CAVEATS))
    rules_version: str = RULES_VERSION


def _validate(s: ScreeningInput) -> None:
    if s.analysis_type not in (None, "heart", "head", "rejected"):
        raise ValueError(f"Unknown analysis type: {s.analysis_type}")
    if s.ctg_class not in (None, "Normal", "Suspect", "Pathological"):
        raise ValueError(f"Unknown CTG class: {s.ctg_class}")
    if s.plane_status not in (None, "pass", "warn", "unavailable"):
        raise ValueError(f"Unknown plane status: {s.plane_status}")


def summarize(s: ScreeningInput) -> ScreeningSummary:
    _validate(s)
    found: list[Driver] = []
    info: dict[str, list[str]] = {n: [] for n in SECTIONS}
    missing: dict[str, list[str]] = {n: [] for n in SECTIONS}
    heart_image = s.analysis_type == "heart"
    head_image = s.analysis_type == "head" or (s.analysis_type is None and s.plane_status is not None)

    # ---------------- Heart: CTG heart rate (R1, R2) ----------------
    if s.ctg_class is None:
        missing["Heart"].append("Fetal heart rate (no CTG submitted)")
    else:
        p = f" (p = {s.ctg_probability:.2f})" if s.ctg_probability is not None else ""
        level, rule = {"Pathological": ("Urgent review", "R1"), "Suspect": ("Review recommended", "R2"),
                       "Normal": ("Routine", "R9")}[s.ctg_class]
        found.append(Driver("Fetal heart rate (CTG)", f"{s.ctg_class}{p}", level, rule, "Heart"))

    # ---------------- Heart: ultrasound CTR (R3 area ratio, R4, R5) ----------------
    if not heart_image:
        missing["Heart"].append("Heart ultrasound (no four-chamber image analysed)")
    elif not s.heart_detected or s.ctr is None:
        found.append(Driver("Heart ultrasound", "Heart or thorax not found on the heart image; no CTR; re-acquire",
                            "Review recommended", "R4", "Heart"))
    else:
        sd = f" ± {s.ctr_sd:.3f}" if s.ctr_sd is not None else ""
        info["Heart"].append(f"Cardiothoracic diameter ratio {s.ctr:.3f}{sd}: no gestational-age-matched reference "
                             "applied, so not classified")
        if s.ctar is None:
            missing["Heart"].append("Heart size (area ratio not measured)")
        elif s.heart_low_reliability:
            info["Heart"].append(f"Area ratio {s.ctar:.3f}: not classified because the measurement is unreliable (R5)")
        else:
            checked = "" if s.heart_low_reliability is False else "; uncertainty not checked"
            if s.ctar >= CTAR_NORMAL_BELOW:
                found.append(Driver("Heart size", f"Area ratio {s.ctar:.3f} at or above 0.34 (ASE 2023: normal "
                                    f"< 0.34); heart may be enlarged{checked}", "Review recommended", "R3", "Heart"))
            else:
                found.append(Driver("Heart size", f"Area ratio {s.ctar:.3f} below 0.34 (ASE 2023 normal){checked}",
                                    "Routine", "R9", "Heart"))
        if s.heart_low_reliability is None:
            missing["Heart"].append("Heart measurement uncertainty (TTA not run)")
        elif s.heart_low_reliability:
            found.append(Driver("Heart measurement reliability", "CTR varies across augmented passes; re-scan",
                                "Review recommended", "R5", "Heart"))
        else:
            found.append(Driver("Heart measurement reliability", "CTR consistent across augmented passes",
                                "Routine", "R9", "Heart"))

    # ---------------- Growth: HC centile (R6) ----------------
    if s.hc_z_score is None:
        why = ("measurement withheld" if s.measurement_withheld else
               "needs a head image with HC in mm and gestational age")
        missing["Growth"].append(f"HC centile ({why})")
    else:
        c = f"centile {s.hc_centile:.1f}, " if s.hc_centile is not None else ""
        if abs(s.hc_z_score) > Z_P3_P97:
            side = "below the 3rd" if s.hc_z_score < 0 else "above the 97th"
            found.append(Driver("HC for gestational age", f"HC {side} centile ({c}z = {s.hc_z_score:+.2f})",
                                "Review recommended", "R6", "Growth"))
        else:
            found.append(Driver("HC for gestational age", f"HC within 3rd-97th centile ({c}z = {s.hc_z_score:+.2f})",
                                "Routine", "R9", "Growth"))

    # ---------------- Image quality (R7, R8) ----------------
    if s.analysis_type == "rejected":
        found.append(Driver("Ultrasound view", "Not recognised as a four-chamber heart or trans-thalamic head view; "
                            "re-acquire", "Review recommended", "R7", "Image quality"))
    elif heart_image:
        found.append(Driver("Ultrasound view", "Heart (thorax / four-chamber) view recognised", "Routine", "R9",
                            "Image quality"))
    if head_image:
        if s.plane_status in (None, "unavailable"):
            missing["Image quality"].append("Standard-plane check")
        elif s.plane_status == "warn":
            how = " (measurement withheld)" if s.measurement_withheld else (" (measured with override)"
                                                                           if s.plane_overridden else "")
            found.append(Driver("Plane check", f"Trans-thalamic plane not confirmed{how}; re-acquire",
                                "Review recommended", "R7", "Image quality"))
        else:
            found.append(Driver("Plane check", "Trans-thalamic plane confirmed", "Routine", "R9", "Image quality"))
        if s.low_reliability is None:
            missing["Image quality"].append("HC measurement uncertainty (TTA not run)")
        elif s.low_reliability:
            found.append(Driver("HC measurement reliability", "Low reliability across augmented passes; re-scan",
                                "Review recommended", "R8", "Image quality"))
        else:
            found.append(Driver("HC measurement reliability", "Consistent across augmented passes", "Routine", "R9",
                                "Image quality"))
    elif s.analysis_type is None:
        missing["Image quality"].append("Ultrasound image (none analysed)")

    sections = [Section(n, [f for f in found if f.section == n], info[n], missing[n]) for n in SECTIONS]
    not_assessed = [m for n in SECTIONS for m in missing[n]]
    informational = [i for n in SECTIONS for i in info[n]]
    if not found and not informational:
        return ScreeningSummary(level="Insufficient data", drivers=[], not_assessed=not_assessed, sections=sections)
    level = max((f.level for f in found), key=LEVELS.index) if found else "Routine"
    order = {n: i for i, n in enumerate(SECTIONS)}
    drivers = sorted((f for f in found if f.level != "Routine"),
                     key=lambda f: (-LEVELS.index(f.level), order[f.section]))
    return ScreeningSummary(level=level, drivers=drivers, unremarkable=[f for f in found if f.level == "Routine"],
                            not_assessed=not_assessed, informational=informational, sections=sections)
