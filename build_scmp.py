"""af_dataset.csv에 기준 수술 정보와 심초음파 기반 SCMP 후보 라벨을 붙인다.

build_af_dataset.py, build_echo.py 다음에 실행한다. 표준 라이브러리만 사용.

추가 열:
  surg_dept, surg_name, surg_emergency, surg_cardiac, surg_asa, surg_anesthesia, adm_route
  scmp_basis  A = 수술 전 심초음파 정상(LVEF>=50, 국소벽운동이상 없음)
              B = 수술 전 심초음파 없음 + 심부전·허혈성심질환 과거력 없음
              빈칸 = 수술 전 심기능 이상이거나 판단 불가
  scmp_echo   scmp_basis가 A/B이고, 기준 수술이 심장·대동맥 수술이 아니며(surg_cardiac=0),
              수술 후 30일 내 심초음파에서 최저 LVEF<50 또는 코멘트에 global hypokinesia가
              있으면 1, 아니면 0
              (수술 후 심초음파가 없는 환자와 심장·대동맥 수술 환자도 0이므로
               echo_post, surg_cardiac 열과 함께 볼 것)
"""
import csv
import os
import re
import sys
from collections import Counter

csv.field_size_limit(2**31 - 1)
HERE = os.path.dirname(os.path.abspath(__file__))
SURG = os.path.join(HERE, "dt_1743_수술_시술_28487.csv")
VISIT = os.path.join(HERE, "dt_1743_내원_641834.csv")
DATASET = os.path.join(HERE, "af_dataset.csv")
GLOBAL_HYPO = re.compile(r"global\s+(LV\s+)?hypokinesi", re.I)
LVEF_CUT = 50
# 이름에 "심장혈관"이 들어가지만 폐·식도·종격동 수술을 하는 과: 심장·대동맥 수술로 보지 않는다
THORACIC_DEPTS = {"심장혈관흉부외과(암센터)", "심장혈관흉부외과(폐센터)"}
NEW = ["surg_dept", "surg_name", "surg_emergency", "surg_cardiac", "surg_asa", "surg_anesthesia",
       "adm_route", "scmp_basis", "scmp_echo"]

with open(SURG, newline="", encoding="utf-8-sig") as f:
    r = csv.reader(f)
    h = next(r)
    for i, name in {1: "환자식별자", 5: "내원식별자", 7: "수술/시술 시작일자", 8: "수술/시술 시작일시",
                    12: "집도과", 13: "접수구분", 16: "수술/시술명", 17: "마취종류/방법",
                    28: "수술후퇴실장소", 33: "ASA Score"}.items():
        if h[i] != name:
            sys.exit(f"수술 파일 {i}번 열이 '{h[i]}' (예상 '{name}')")
    rows = list(r)
dest = rows[0][28]
index = {}  # 환자별 기준 수술: 중환자실로 나간 수술 중 가장 이른 것
for row in rows:
    if row[28] == dest and row[7]:
        cur = index.get(row[1])
        if cur is None or (row[7], row[8]) < (cur[7], cur[8]):
            index[row[1]] = row
visits = {row[5] for row in index.values()}
route = {}
with open(VISIT, newline="", encoding="utf-8-sig") as f:
    r = csv.reader(f)
    h = next(r)
    if h[4] != "내원식별자" or h[17] != "내원최초도착경로":
        sys.exit("내원 파일 열 위치가 예상과 다릅니다")
    for row in r:
        if row[4] in visits:
            route[row[4]] = row[17]
by_p = {pid.split("-")[0]: row for pid, row in index.items()}

with open(DATASET, newline="", encoding="utf-8") as f:
    r = csv.DictReader(f)
    if "echo_pre" not in r.fieldnames:
        sys.exit("echo_* 열이 없습니다. build_echo.py를 먼저 실행하세요.")
    base_cols = [c for c in r.fieldnames if c not in NEW]
    data = list(r)

tab = Counter()
depts = Counter()
for row in data:
    s = by_p.get(row["p"])
    row["surg_dept"] = s[12] if s else ""
    row["surg_name"] = s[16] if s else ""
    row["surg_emergency"] = int(s[13] == "응급수술") if s else ""
    row["surg_cardiac"] = int("심장혈관" in s[12] and s[12] not in THORACIC_DEPTS) if s else ""
    row["surg_asa"] = s[33] if s else ""
    row["surg_anesthesia"] = s[17] if s else ""
    row["adm_route"] = route.get(s[5], "") if s else ""

    pre = float(row["echo_pre_lvef"]) if row["echo_pre_lvef"] else None
    if pre is not None and pre >= LVEF_CUT and row["echo_pre_rwma"] != "Yes":
        basis = "A"
    elif row["echo_pre"] != "1" and row["hf"] == "N" and row["ihd"] == "N":
        basis = "B"
    else:
        basis = ""
    pmin = float(row["echo_post_lvef_min"]) if row["echo_post_lvef_min"] else None
    low = (pmin is not None and pmin < LVEF_CUT) or bool(GLOBAL_HYPO.search(row["echo_txt_post"]))
    row["scmp_basis"] = basis
    row["scmp_echo"] = int(bool(basis) and low and row["surg_cardiac"] == 0)
    tab[(basis or "-", "제외된 심장·대동맥수술 후보")] += bool(basis) and low and row["surg_cardiac"] == 1
    depts[(row["surg_dept"], row["surg_cardiac"])] += 1

    g = basis or "-"
    tab[(g, "전체")] += 1
    tab[(g, "응급수술")] += row["surg_emergency"] == 1
    tab[(g, "심장·대동맥수술")] += row["surg_cardiac"] == 1
    tab[(g, "수술후 초음파")] += row["echo_post"] == "1"
    if row["scmp_echo"]:
        tab[(g, "SCMP 후보")] += 1
        tab[(g, "후보: 응급수술")] += row["surg_emergency"] == 1
        tab[(g, "후보: 심장·대동맥수술")] += row["surg_cardiac"] == 1
        tab[(g, "후보: 비심장수술")] += row["surg_cardiac"] == 0
        tab[(g, "후보: 비심장+정규수술")] += row["surg_cardiac"] == 0 and row["surg_emergency"] == 0
        tab[(g, "후보: new_af")] += row["new_af"] == "1"

with open(DATASET, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=base_cols + NEW, extrasaction="ignore")
    w.writeheader()
    w.writerows(data)
print(f"af_dataset.csv: {len(data):,}행, 열 {len(base_cols) + len(NEW)}개")
keys = ["전체", "응급수술", "심장·대동맥수술", "수술후 초음파", "제외된 심장·대동맥수술 후보",
        "SCMP 후보", "후보: 응급수술", "후보: 비심장+정규수술", "후보: new_af"]
print(f"{'':<22}{'A':>8}{'B':>8}{'제외':>8}")
for k in keys:
    print(f"{k:<22}{tab[('A', k)]:>8,}{tab[('B', k)]:>8,}{tab[('-', k)]:>8,}")
print("집도과별 심장·대동맥 판정 (1=제외 대상):")
for (dept, flag), n in depts.most_common():
    if flag == 1 or "혈관" in dept or "흉부" in dept:
        print(f"  {flag}  {n:>6,}  {dept}")
