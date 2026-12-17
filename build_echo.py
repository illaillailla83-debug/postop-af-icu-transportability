"""검사 파일의 심초음파 결과보고서를 보고서당 1행으로 묶고, af_dataset.csv에 환자별 수술 전·후 값을 붙인다.

먼저 build_af_dataset.py를 실행해 af_dataset.csv가 있어야 한다. 표준 라이브러리만 사용.

출력:
  echo_long.csv   심초음파 보고서당 1행 (이름·등록번호 등 식별 항목은 옮기지 않음)
  af_dataset.csv  echo_* 열을 추가해 다시 씀 (다시 실행하면 기존 echo_* 열을 교체)
"""
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date

csv.field_size_limit(2**31 - 1)
HERE = os.path.dirname(os.path.abspath(__file__))
EXAM = os.path.join(HERE, "dt_1743_검사_4047576.csv")
SURG = os.path.join(HERE, "dt_1743_수술_시술_28487.csv")
DATASET = os.path.join(HERE, "af_dataset.csv")

# 보고서 1건을 구분하는 열은 판독식별자다 (진료서식 식별자는 서식 종류라서 여러 검사가 합쳐진다)
C_PID, C_READ, C_DT, C_TEST, C_ITEM, C_PATH, C_TXT, C_NUM = 1, 6, 9, 11, 33, 34, 37, 38
S_PID, S_DATE, S_DEST = 1, 7, 28
PRE_DAYS, POST_DAYS = 365, 30

# 숫자 항목: 진료서식 항목누적명이 이 문자열로 시작하면 해당 열로
NUM_ITEMS = [
    ("% <- by Biplane: <- LVEF", "lvef_biplane"),
    ("% <- by 2D mode: <- LVEF", "lvef_2d"),
    ("mm <- LVEDD", "lvedd"),
    ("mm <- LVESD", "lvesd"),
    ("mm <- LA (A-P)", "la_ap"),
    ("ml/m² <- LA Vol index", "la_vol_index"),
    ("E/E':", "e_over_e"),
    ("mmHg <- RVSP", "rvsp"),
    ("m/sec <- TR jet", "tr_jet"),
]
# 문자 항목: 진료서식 항목명이 정확히 일치하면 해당 열로
TXT_ITEMS = {
    "1. Comments :": "comments",
    "Diagnosis/Description": "comments",
    "2. Regional Wall Motion Abnormality :": "rwma",
    "8. Systolic :": "systolic",
    "7. Diastolic function :": "diastolic",
    "MR :": "mr", "AR :": "ar", "TR :": "tr", "AS :": "as", "MS:": "ms",
    "6. Pericardial effusion :": "pericardial_effusion",
}
FIELDS = ["comments", "lvef_biplane", "lvef_2d", "lvedd", "lvesd", "la_ap", "la_vol_index",
          "e_over_e", "rvsp", "tr_jet", "rwma", "systolic", "diastolic", "mr", "ar", "tr",
          "as", "ms", "pericardial_effusion"]
SCMP = re.compile(r"tak[oa][- ]?tsubo|stress[- ]?(induced[- ]?)?(cardiomyopathy|CMP)"
                  r"|apical ballooning|\bS[I]?CMP\b", re.I)


def to_date(s):
    return date(int(s[0:4]), int(s[5:7]), int(s[8:10]))


def check_header(header, expected):
    for idx, name in expected.items():
        if header[idx] != name:
            sys.exit(f"열 위치가 예상과 다릅니다: {idx}번 열이 '{header[idx]}' (예상 '{name}')")


if not os.path.exists(DATASET):
    sys.exit("af_dataset.csv가 없습니다. build_af_dataset.py를 먼저 실행하세요.")

# 기준일 (build_af_dataset.py와 같은 정의)
with open(SURG, newline="", encoding="utf-8-sig") as f:
    r = csv.reader(f)
    check_header(next(r), {S_PID: "환자식별자", S_DATE: "수술/시술 시작일자", S_DEST: "수술후퇴실장소"})
    rows = list(r)
dest = rows[0][S_DEST]
index_date = {}
for row in rows:
    if row[S_DEST] == dest and row[S_DATE]:
        if row[S_PID] not in index_date or row[S_DATE] < index_date[row[S_PID]]:
            index_date[row[S_PID]] = row[S_DATE]

# 보고서(판독식별자) 단위로 묶기
reports = {}
with open(EXAM, newline="", encoding="utf-8-sig") as f:
    r = csv.reader(f)
    check_header(next(r), {C_PID: "환자식별자", C_DT: "시행일자", C_TEST: "검사명", C_READ: "판독식별자",
                           C_ITEM: "진료서식 항목명", C_PATH: "진료서식 항목누적명",
                           C_TXT: "검사결과(문자)", C_NUM: "검사결과(숫자)"})
    for row in r:
        path = row[C_PATH]
        if "심초음파 결과보고서" not in path and "Echocardiolography Report" not in path:
            continue
        if not row[C_READ]:
            continue
        key = (row[C_PID], row[C_READ])
        rep = reports.get(key)
        if rep is None:
            rep = reports[key] = {"pid": row[C_PID], "dt": row[C_DT], "test": row[C_TEST]}
        col = TXT_ITEMS.get(row[C_ITEM])
        val = row[C_TXT].strip()
        if col is None:
            for prefix, name in NUM_ITEMS:
                if path.startswith(prefix):
                    col = name
                    val = (row[C_NUM] or row[C_TXT]).strip()
                    try:
                        val = format(float(val), "g")
                    except ValueError:
                        val = ""
                    break
        if col and val and not rep.get(col):
            rep[col] = val

by_patient = defaultdict(list)
for rep in reports.values():
    pid = rep["pid"]
    rep["p"] = pid.split("-")[0]
    rep["k"] = (to_date(rep["dt"]) - to_date(index_date[pid])).days if pid in index_date and rep["dt"] else None
    rep["lvef"] = rep.get("lvef_biplane") or rep.get("lvef_2d") or ""
    rep["scmp_text"] = int(bool(SCMP.search(rep.get("comments", ""))))
    if rep["k"] is not None:
        by_patient[rep["p"]].append(rep)
for reps in by_patient.values():
    reps.sort(key=lambda x: x["k"])

LONG_COLS = ["pid", "p", "dt", "k", "test", "lvef"] + FIELDS[1:] + ["scmp_text", "comments"]
with open(os.path.join(HERE, "echo_long.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=LONG_COLS, extrasaction="ignore")
    w.writeheader()
    for rep in sorted(reports.values(), key=lambda x: (x["pid"], x["dt"])):
        w.writerow({c: ("" if rep.get(c) is None else rep.get(c, "")) for c in LONG_COLS})
print(f"echo_long.csv: 보고서 {len(reports):,}건, 환자 {len({r['pid'] for r in reports.values()}):,}명")

SNAP = ["k", "lvef", "lvedd", "lvesd", "la_ap", "la_vol_index", "e_over_e", "rvsp", "rwma", "mr"]
NEW = (["echo_pre"] + [f"echo_pre_{c}" for c in SNAP] + ["echo_txt_pre", "echo_post"]
       + [f"echo_post_{c}" for c in SNAP]
       + ["echo_post_lvef_min", "echo_scmp_pre", "echo_scmp_post", "echo_txt_post"])

with open(DATASET, newline="", encoding="utf-8") as f:
    r = csv.DictReader(f)
    base_cols = [c for c in r.fieldnames if not c.startswith("echo_")]
    data = list(r)

tot = Counter()
for row in data:
    reps = by_patient.get(row["p"], [])
    pre = [x for x in reps if -PRE_DAYS <= x["k"] <= 0]
    post = [x for x in reps if 1 <= x["k"] <= POST_DAYS]
    out = dict.fromkeys(NEW, "")
    out["echo_pre"], out["echo_post"] = int(bool(pre)), int(bool(post))
    if pre:
        last = pre[-1]  # 수술 전 가장 가까운 보고서
        for c in SNAP:
            out[f"echo_pre_{c}"] = last.get(c, "")
        out["echo_txt_pre"] = f"{last['k']}:{last.get('comments', '')}"
    if post:
        first = post[0]  # 수술 후 첫 보고서
        for c in SNAP:
            out[f"echo_post_{c}"] = first.get(c, "")
        efs = [float(x["lvef"]) for x in post if x["lvef"]]
        out["echo_post_lvef_min"] = format(min(efs), "g") if efs else ""
        out["echo_txt_post"] = " / ".join(f"{x['k']}:{x.get('comments', '')}" for x in post)
    out["echo_scmp_pre"] = int(any(x["scmp_text"] for x in reps if x["k"] <= 0))
    out["echo_scmp_post"] = int(any(x["scmp_text"] for x in post))
    row.update(out)
    for c in ("echo_pre", "echo_post", "echo_scmp_pre", "echo_scmp_post"):
        tot[c] += out[c]
    tot["pre_lvef"] += bool(out["echo_pre_lvef"])
    tot["post_lvef"] += bool(out["echo_post_lvef"])
    if out["echo_scmp_post"]:
        tot[f"scmp_post & 진단코드={row.get('Outcome_27662_o_status')}"] += 1

with open(DATASET, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=base_cols + NEW, extrasaction="ignore")
    w.writeheader()
    w.writerows(data)
print(f"af_dataset.csv: {len(data):,}행, 열 {len(base_cols) + len(NEW)}개")
for k, v in tot.items():
    print(f"  {k}: {v:,}")
