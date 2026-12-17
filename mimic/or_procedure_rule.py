"""Rule that decides whether an ICD procedure code counts as an operating-room operation (MIMIC-IV cohort definition).

Fixed in the pre-specification (mimic/사전계획서_외부검증.md, section 3) before any outcome was examined.
Running this file prints only code-level counts over the whole procedures table (no patient rows, no outcomes).
"""
import re

# ICD-10-PCS: section 0 = Medical and Surgical. Character 3 = root operation, 5 = approach, 7 = qualifier.
PCS_NEVER = set("2JPW")        # Change, Inspection, Removal (of device), Revision (of device)
PCS_OPEN_ONLY = set("9H")      # Drainage, Insertion: count only when open (0) or percutaneous endoscopic (4)
# ICD-9-CM procedures: chapters 00-86 are operations; 87-99 are diagnostic and non-operative procedures.
ICD9_EXCLUDE = re.compile(
    r"^(?:000|001|002|003|004|009"      # 00.0-00.4, 00.9: adjunct, imaging and pharmaceutical codes
    r"|0331"                            # lumbar puncture
    r"|332"                             # bronchoscopy and other diagnostic procedures on lung
    r"|3404|3491"                       # chest tube, thoracentesis
    r"|372"                             # cardiac catheterisation and electrophysiology studies
    r"|389"                             # venous and arterial catheterisation, puncture of vessel
    r"|3995"                            # haemodialysis
    r"|4223|4224|4413|4414|4513|4514|4516|4523|4524|4525"   # diagnostic gastrointestinal endoscopy and biopsy
    r"|5491"                            # paracentesis
    r"|0066|360"                        # percutaneous coronary angioplasty and coronary stents
    r"|511|518"                         # endoscopic (ERCP) procedures on the biliary tract
    r"|72|73|75"                        # obstetric delivery procedures other than caesarean section (74)
    r"|0390|3734|4131|4311|5732"        # epidural catheter, endovascular cardiac ablation, marrow biopsy, PEG, cystoscopy
    r"|8191"                            # arthrocentesis
    r"|8604|8605|8607|8659)")           # skin incision and drainage, vascular access device, skin suture


def is_or_procedure(code, version):
    code = str(code).strip().upper()
    if str(version) == "10":
        if len(code) != 7 or code[0] != "0":
            return False
        root, approach, qualifier = code[2], code[4], code[6]
        if root in PCS_NEVER or approach in "78X" or qualifier == "X":
            return False        # 7, 8 = via natural or artificial opening (endoscopy); X approach = external; X qualifier = biopsy
        if code.startswith("027"):
            return False        # percutaneous coronary intervention (dilation of coronary artery)
        if root in PCS_OPEN_ONLY and approach not in "04":
            return False
        return True
    if not code[:2].isdigit() or int(code[:2]) > 86:
        return False
    return ICD9_EXCLUDE.match(code) is None


if __name__ == "__main__":
    import pandas as pd
    from pathlib import Path
    R = Path(__file__).resolve().parent / "mimic-iv-3.1" / "hosp"
    p = pd.read_csv(R / "procedures_icd.csv.gz", dtype=str, usecols=["icd_code", "icd_version"])
    d = pd.read_csv(R / "d_icd_procedures.csv.gz", dtype=str)
    g = p.groupby(["icd_code", "icd_version"]).size().rename("n").reset_index()
    g["or"] = [is_or_procedure(c, v) for c, v in zip(g.icd_code, g.icd_version)]
    g = g.merge(d, on=["icd_code", "icd_version"], how="left")
    print("procedure rows", int(g.n.sum()), "| counted as operation", int(g.loc[g["or"], "n"].sum()),
          f"({100 * g.loc[g['or'], 'n'].sum() / g.n.sum():.1f}%)")
    print(g.groupby(["icd_version", "or"]).n.sum().to_string())
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 70)
    for flag, lab in ((False, "NOT counted (top 25)"), (True, "counted as operation (top 25)")):
        print("\n--", lab)
        print(g[g["or"] == flag].sort_values("n", ascending=False).head(25)[["icd_code", "icd_version", "n", "long_title"]].to_string(index=False))
