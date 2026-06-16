# -*- coding: utf-8 -*-
"""
index_law.py — 법령 전처리 결과 ChromaDB law_col 인덱싱

사전 조건: python src/data/preprocess_law.py 실행 완료
입력 파일: data/processed/law_articles.json
출력:      ChromaDB law_col 컬렉션

실행 방법: python src/data/index_law.py
"""

import os
import sys
import json
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ─────────────────────────────────────────────
# 경로 설정
# ─────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "law_articles.json")
CHROMA_DIR = os.path.join(BASE_DIR, "data", "chroma")

# ─────────────────────────────────────────────
# ChromaDB 초기화
# ─────────────────────────────────────────────

_client = chromadb.PersistentClient(path=CHROMA_DIR)
_embedding_fn = SentenceTransformerEmbeddingFunction(
    model_name="jhgan/ko-sroberta-multitask"
)

BATCH = 500


# ─────────────────────────────────────────────
# 인덱싱
# ─────────────────────────────────────────────

def build_records(articles: list[dict]) -> list[dict]:
    """전처리된 조항 데이터를 ChromaDB 레코드 형식으로 변환."""
    records = []
    seen = set()

    for a in articles:
        doc_id = f"law_{a['source']}_{a['article_num']}"

        if doc_id in seen:
            continue
        seen.add(doc_id)

        # 인덱싱 대상 텍스트: 정규화된 원문 사용
        text = a.get("normalized_text") or a.get("raw_text", "")
        document = f"[{a['source']}] 제{a['article_num']}조({a['title']})\n{text}"

        records.append({
            "id": doc_id,
            "document": document,
            "metadata": {
                "source": a["source"],
                "article_num": a["article_num"],
                "title": a["title"],
                "type": "law",
            },
        })

    return records


def index_to_chroma(records: list[dict]) -> None:
    if not records:
        print("  인덱싱할 조항 없음")
        return

    col = _client.get_or_create_collection(
        name="law_col",
        embedding_function=_embedding_fn,
    )

    existing = set(col.get(ids=[r["id"] for r in records])["ids"])
    new_records = [r for r in records if r["id"] not in existing]

    if not new_records:
        print("  이미 모두 인덱싱됨, 스킵")
        return

    for i in range(0, len(new_records), BATCH):
        batch = new_records[i:i + BATCH]
        col.add(
            ids=[r["id"] for r in batch],
            documents=[r["document"] for r in batch],
            metadatas=[r["metadata"] for r in batch],
        )
        print(f"  {i + len(batch)}/{len(new_records)}건 삽입 완료")


# ─────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────

def main():
    if not os.path.exists(INPUT_PATH):
        print(f"[오류] {INPUT_PATH} 없음")
        print("먼저 실행하세요: python src/data/preprocess_law.py")
        return

    print(f"전처리 결과 로드: {INPUT_PATH}")
    with open(INPUT_PATH, encoding="utf-8") as f:
        articles = json.load(f)

    print(f"조항 수: {len(articles)}")

    records = build_records(articles)
    print(f"ChromaDB 레코드: {len(records)}개 → law_col 인덱싱 시작")

    index_to_chroma(records)
    print("\n완료")


if __name__ == "__main__":
    main()
