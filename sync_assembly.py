"""
모난돌 (MoNanDol) - 열린국회정보 Open API + Gemini AI 요약 -> Supabase 자동 적재 스크립트
"""

import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from supabase import Client, create_client

load_dotenv()

ASSEMBLY_API_KEY = os.getenv("ASSEMBLY_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")

ASSEMBLY_MEMBERS_URL = "https://open.assembly.go.kr/portal/openapi/nwvrqwxyaytdsfvhu"
ASSEMBLY_BILLS_URL = "https://open.assembly.go.kr/portal/openapi/nzmimeepazxkubdpn"
TERM = "22"


def get_clients() -> tuple[Client, genai.Client]:
    if not all([ASSEMBLY_API_KEY, GEMINI_API_KEY, SUPABASE_URL, SUPABASE_SERVICE_KEY]):
        print("[오류] 필수 환경변수가 누락되었습니다. (.env 파일 또는 Secrets 확인)")
        sys.exit(1)
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY), genai.Client(api_key=GEMINI_API_KEY)


def get_sync_config(supabase: Client) -> Dict[str, bool]:
    try:
        res = supabase.table("sync_config").select("key, auto_update").execute()
        return {row["key"]: bool(row["auto_update"]) for row in (res.data or [])}
    except Exception as e:
        print(f"[경고] sync_config 조회 실패 (기본값 ON 적용): {e}")
        return {"bills": True, "committees": True, "member_pledges": True, "member_news_sns": True}


def update_last_synced(supabase: Client, key: str) -> None:
    try:
        supabase.table("sync_config").update({
            "last_synced_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
        }).eq("key", key).execute()
    except Exception as e:
        print(f"[경고] last_synced_at 갱신 실패 ({key}): {e}")


def map_bill_status(proc_result: Optional[str]) -> tuple[str, str]:
    text = (proc_result or "").strip()
    if not text or "계류" in text:
        return "pending", "위원회 계류"
    if "공포" in text or "시행" in text:
        return "active", "시행 중"
    if "원안가결" in text or "수정가결" in text or "가결" in text:
        return "passed", "본회의 통과"
    if "폐기" in text or "부결" in text or "철회" in text or "대안반영" in text:
        return "rejected", "폐기·대안반영"
    return "pending", "위원회 계류"


def fetch_assembly_members(limit: int = 300) -> List[Dict[str, Any]]:
    params = {"KEY": ASSEMBLY_API_KEY, "Type": "json", "pIndex": 1, "pSize": limit, "UNIT_CD": f"1000{TERM}"}
    resp = requests.get(ASSEMBLY_MEMBERS_URL, params=params, timeout=20)
    resp.raise_for_status()
    rows = resp.json().get("nwvrqwxyaytdsfvhu", [])
    return rows[1].get("row", []) if len(rows) >= 2 else []


def fetch_assembly_bills(page_size: int = 30) -> List[Dict[str, Any]]:
    params = {"KEY": ASSEMBLY_API_KEY, "Type": "json", "pIndex": 1, "pSize": page_size, "AGE": TERM}
    resp = requests.get(ASSEMBLY_BILLS_URL, params=params, timeout=20)
    resp.raise_for_status()
    rows = resp.json().get("nzmimeepazxkubdpn", [])
    return rows[1].get("row", []) if len(rows) >= 2 else []


def generate_ai_summary(gemini: genai.Client, bill_title: str, committee: str, status_label: str) -> Dict[str, Any]:
    prompt = f"""
다음 대한민국 국회 법안에 대해 시민이 1분 만에 이해할 수 있는 중립적인 요약을 작성해 주세요.
- 법안명: {bill_title}
- 소관위원회: {committee}
- 현재 상태: {status_label}

반드시 아래 JSON 스키마만 반환하세요:
{{
  "summary_points": ["핵심 요약 1문장", "핵심 요약 2문장", "핵심 요약 3문장"],
  "impact": "이 법안이 영향을 미치는 주요 대상",
  "pro_arg": "찬성 측 핵심 논리 (1~2문장)",
  "con_arg": "반대 측 핵심 논리 (1~2문장)",
  "full_summary": "법안 배경 및 상세 설명 (2~3문장)"
}}
"""
    try:
        response = gemini.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.3),
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"[경고] AI 요약 생성 실패 ({bill_title}): {e}")
        return {
            "summary_points": [f"{bill_title} 관련 내용을 담고 있습니다."],
            "impact": "관련 업계 및 일반 국민",
            "pro_arg": "제도 보완 및 공익 증진 효과가 기대됩니다.",
            "con_arg": "시행 과정의 부작용 및 형평성 검토가 필요합니다.",
            "full_summary": f"제22대 국회 {committee} 소관 법안으로 현재 '{status_label}' 상태입니다.",
        }


def sync_members(supabase: Client) -> None:
    print("[1/2] 제22대 국회의원 명단 수집 중...")
    members = fetch_assembly_members()
    upserted = 0
    for m in members:
        member_id = m.get("MONA_CD") or m.get("HG_NM")
        committee = (m.get("CMIT_NM") or "").split(",")[0].strip() or None
        if committee:
            supabase.table("committees").upsert({"name": committee, "type": "standing", "term": TERM}, on_conflict="name").execute()
        supabase.table("members").upsert({
            "id": member_id,
            "name": m.get("HG_NM", ""),
            "party": m.get("POLY_NM", "무소속"),
            "district": m.get("ORIG_NM", "비례대표"),
            "terms": m.get("REELE_GBN_NM", ""),
            "committee_name": committee,
            "birth": m.get("BTH_DATE", ""),
            "office_phone": m.get("TEL_NO", ""),
            "office_email": m.get("E_MAIL", ""),
            "photo_url": f"https://placehold.co/160x160/0f172a/ffffff?text={m.get('HG_NM', '')}",
            "updated_at": datetime.utcnow().isoformat(),
        }, on_conflict="id").execute()
        upserted += 1
    update_last_synced(supabase, "committees")
    print(f"  - 완료: 의원 {upserted}명 동기화")


def sync_bills(supabase: Client, gemini: genai.Client) -> None:
    print("[2/2] 제22대 국회 최근 법안 수집 및 AI 요약 생성 중...")
    bills = fetch_assembly_bills(page_size=20)
    processed = 0
    for b in bills:
        bill_no = str(b.get("BILL_NO", "")).strip()
        if not bill_no:
            continue
        existing = supabase.table("bills").select("id, manual_override, summary_points").eq("id", bill_no).execute()
        if existing.data:
            row = existing.data[0]
            if row.get("manual_override"):
                continue
            has_ai_summary = bool(row.get("summary_points"))
        else:
            has_ai_summary = False

        status, status_label = map_bill_status(b.get("PROC_RESULT"))
        committee = (b.get("COMMITTEE") or "").strip() or None
        title = b.get("BILL_NAME", "제목 없음")
        propose_dt = b.get("PROPOSE_DT", "")
        if committee:
            supabase.table("committees").upsert({"name": committee, "type": "standing", "term": TERM}, on_conflict="name").execute()

        payload: Dict[str, Any] = {
            "id": bill_no,
            "term": TERM,
            "number": bill_no,
            "title": title,
            "status": status,
            "status_label": status_label,
            "committee_name": committee,
            "date_label": f"{propose_dt} 발의" if propose_dt else status_label,
            "sort_date": propose_dt if propose_dt else None,
            "sponsor_name": b.get("RST_PROPOSER", ""),
            "updated_at": datetime.utcnow().isoformat(),
        }
        if not has_ai_summary:
            ai = generate_ai_summary(gemini, title, committee or "소관위원회", status_label)
            payload.update({
                "summary_points": ai.get("summary_points", []),
                "impact": ai.get("impact", ""),
                "pro_arg": ai.get("pro_arg", ""),
                "con_arg": ai.get("con_arg", ""),
                "full_summary": ai.get("full_summary", ""),
                "timeline": [{"step": "발의", "date": propose_dt or "확인 중", "done": True}],
            })
        supabase.table("bills").upsert(payload, on_conflict="id").execute()
        processed += 1
    update_last_synced(supabase, "bills")
    print(f"  - 완료: 법안 {processed}건 동기화")


def main() -> None:
    supabase, gemini = get_clients()
    config = get_sync_config(supabase)
    if config.get("committees", True):
        sync_members(supabase)
    if config.get("bills", True):
        sync_bills(supabase, gemini)


if __name__ == "__main__":
    main()
