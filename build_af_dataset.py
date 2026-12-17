"""HRS Jupyter 노트북(JN147)의 세 셀을 이 PC에서 그대로 재현한다. 표준 라이브러리만 사용.

입력 (이 스크립트와 같은 폴더):
  dt_1743_검사_4047576.csv, dt_1743_수술_시술_28487.csv, FT467_result.csv
출력:
  ecg_long.csv    판독 결론(Conclusion) 행, 판독문당 1행
  af_dataset.csv  FT467 + 심전도 기반 열, 환자당 1행
"""
import csv
import os
import sys
from collections import Counter, defaultdict
from datetime import date

csv.field_size_limit(2**31 - 1)
HERE = os.path.dirname(os.path.abspath(__file__))
EXAM = os.path.join(HERE, "dt_1743_검사_4047576.csv")
SURG = os.path.join(HERE, "dt_1743_수술_시술_28487.csv")
FT = os.path.join(HERE, "FT467_result.csv")

# 검사 파일 열 위치 (노트북의 usecols=[1,9,11,33,37])
C_PID, C_DT, C_TEST, C_ITEM, C_TXT = 1, 9, 11, 33, 37
# 수술 파일 열 위치 (노트북의 iloc[:,1], iloc[:,7], iloc[:,28])
S_PID, S_DATE, S_DEST = 1, 7, 28


def to_date(s):
    return date(int(s[0:4]), int(s[5:7]), int(s[8:10]))


def check_header(header, expected):
    for idx, name in expected.items():
        if header[idx] != name:
            sys.exit(f"열 위치가 예상과 다릅니다: {idx}번 열이 '{header[idx]}' (예상 '{name}')")


# 1) 기준일: 수술 후 퇴실장소가 첫 행과 같은 수술 중 환자별 가장 이른 시작일
with open(SURG, newline="", encoding="utf-8-sig") as f:
    r = csv.reader(f)
    h = next(r)
    check_header(h, {S_PID: "환자식별자", S_DATE: "수술/시술 시작일자", S_DEST: "수술후퇴실장소"})
    rows = list(r)
dest = rows[0][S_DEST]
index_date = {}
for row in rows:
    if row[S_DEST] == dest and row[S_DATE]:
        if row[S_PID] not in index_date or row[S_DATE] < index_date[row[S_PID]]:
            index_date[row[S_PID]] = row[S_DATE]
print(f"수술후퇴실장소 기준값: {dest!r} / 기준일이 있는 환자: {len(index_date):,}")

# 2) 판독 결론 행 추출
long_rows = []
tests = Counter()
no_index = 0
with open(EXAM, newline="", encoding="utf-8-sig") as f:
    r = csv.reader(f)
    h = next(r)
    check_header(h, {C_PID: "환자식별자", C_DT: "시행일자", C_TEST: "검사명",
                     C_ITEM: "진료서식 항목명", C_TXT: "검사결과(문자)"})
    for row in r:
        if "onclusion" not in row[C_ITEM]:
            continue
        pid, dt, test, item, txt = row[C_PID], row[C_DT], row[C_TEST], row[C_ITEM], row[C_TXT]
        tests[test] += 1
        if pid in index_date and dt:
            k = (to_date(dt) - to_date(index_date[pid])).days
        else:
            k = None
            no_index += 1
        af = "atrial fib" in txt.lower()
        long_rows.append([pid, dt, test, item, txt, k, af, pid.split("-")[0]])
print(f"판독 결론 행: {len(long_rows):,} (기준일을 못 붙인 행 {no_index:,})")
print("검사명 분포 (상위 15):")
for name, n in tests.most_common(15):
    print(f"  {n:>8,}  {name}")

# 3) 환자 단위 집계
pre_af, post_af, post_any = set(), set(), set()
txt_pre, txt_post = defaultdict(list), defaultdict(list)
for pid, dt, test, item, txt, k, af, p in long_rows:
    if k is None:
        continue
    if af and k <= 0:
        pre_af.add(p)
    if 1 <= k <= 30:
        post_any.add(p)
        if af:
            post_af.add(p)
        txt_post[p].append((k, f"{k}:{txt}"))
    if -90 <= k <= 0:
        txt_pre[p].append((k, f"{k}:{txt}"))


def joined(d, p):
    return " / ".join(z for _, z in sorted(d[p], key=lambda x: x[0])) if p in d else ""


with open(os.path.join(HERE, "ecg_long.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["pid", "dt", "test", "item", "txt", "k", "af", "p", "z"])
    for pid, dt, test, item, txt, k, af, p in long_rows:
        w.writerow([pid, dt, test, item, txt, "" if k is None else k, af, p,
                    f"{'' if k is None else k}:{txt}"])

totals = Counter()
n = 0
with open(FT, newline="", encoding="utf-8-sig") as f, \
        open(os.path.join(HERE, "af_dataset.csv"), "w", newline="", encoding="utf-8") as g:
    r = csv.DictReader(f)
    cols = r.fieldnames + ["p", "ecg_af_pre", "ecg_af_post", "ecg_post", "new_af",
                           "ecg_txt_pre", "ecg_txt_post"]
    w = csv.DictWriter(g, fieldnames=cols)
    w.writeheader()
    for row in r:
        p = row["person_id"].split("-")[0]
        row["p"] = p
        row["ecg_af_pre"] = int(p in pre_af)
        row["ecg_af_post"] = int(p in post_af)
        row["ecg_post"] = int(p in post_any)
        row["new_af"] = int(row["ecg_af_post"] and not row["ecg_af_pre"] and row["prioraf"] == "N")
        row["ecg_txt_pre"] = joined(txt_pre, p)
        row["ecg_txt_post"] = joined(txt_post, p)
        for c in ("ecg_af_pre", "ecg_af_post", "ecg_post", "new_af"):
            totals[c] += row[c]
        w.writerow(row)
        n += 1
print(f"af_dataset.csv: {n:,}행")
for c in ("ecg_af_pre", "ecg_af_post", "ecg_post", "new_af"):
    print(f"  {c}: {totals[c]:,}")
