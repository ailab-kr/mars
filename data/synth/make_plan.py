# Builds plan.json (per-document assignment) and manifest.json for the synthetic corpus.
import json, random, os
root = os.path.dirname(os.path.abspath(__file__))
DOMAINS = [
 "종합병원 내과 병동", "선박 수리 조선소", "초등학교", "사과 농가 협동조합", "시 상수도 사업소",
 "게임 개발 스튜디오", "법률사무소", "베이커리 체인", "대학 물리학 실험실", "아파트 건설 현장",
 "신용협동조합", "아마추어 축구 리그", "지역 향토 박물관", "택배 영업소", "태양광 발전소 운영사",
 "통신사 고객센터(콜센터)", "헌책방", "출판사", "여행사", "영화 촬영팀",
 "소방서 안전센터", "수제 맥주 양조장", "위성 지상국", "공공 도서관", "동물병원",
 "지하철 차량 정비팀", "예식장", "어항 수산물 위판장", "데이터센터", "농촌 마을회",
]
KINDS = [("minutes", "회의록"), ("manual", "운영 매뉴얼"), ("incident", "사고·장애 보고서"), ("policy", "규정·정책 문서"),
         ("email", "이메일 스레드"), ("faq", "FAQ"), ("worklog", "업무 일지"), ("plan", "계획·로드맵"),
         ("contract", "계약 요약"), ("retro", "회고·리뷰"), ("spec", "가격표·사양표"), ("onboarding", "신규자 안내서")]
LENS = [("short", "900~1,200자"), ("short", "900~1,200자"), ("short", "1,000~1,300자"), ("mid", "1,300~1,700자"),
        ("mid", "1,300~1,700자"), ("mid", "1,500~1,900자"), ("long", "1,900~2,300자"), ("long", "1,900~2,300자")]
LAYOUTS = ["소제목 없이 거의 평문(문단 위주)", "소제목 없이 날짜·시각별 짧은 항목 나열", "소제목(##) 2개 + 문단",
           "소제목(##) 3개 + 글머리표 혼합", "소제목(##) 4개, 일부는 번호 목록", "마크다운 표 1개 + 설명 문단",
           "소제목(##) 2~3개 + 표 1개", "문답 또는 발신·수신 형식에 맞춘 자유 구성"]
rng = random.Random(20261209)
plan = []
for d in range(30):
    dropped = {(d + o) % 12 for o in (0, 1, 5, 7)}
    kinds = [k for i, k in enumerate(KINDS) if i not in dropped]
    rng.shuffle(kinds)
    lens = LENS[:]; rng.shuffle(lens)
    lay = LAYOUTS[:]; rng.shuffle(lay)
    author = "claude" if d < 15 else "codex"
    for k in range(8):
        plan.append({"file": f"s{d:03d}_{k}.md", "domain_id": d, "domain": DOMAINS[d], "kind": kinds[k][0],
                     "kind_ko": kinds[k][1], "length": lens[k][1], "layout": lay[k], "author": author})
json.dump(plan, open(os.path.join(root, "plan.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
man = {p["file"]: {"domain": p["domain"], "kind": p["kind"], "author": p["author"]} for p in plan}
json.dump(man, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for sub in ("corpus", "questions", "log"):
    os.makedirs(os.path.join(root, sub), exist_ok=True)
print(len(plan))
