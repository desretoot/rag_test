"""
Подсчёт текстовых метрик качества по результатам eval-прогона.

Вход:
- results JSON (например, eval_results_curl.json)
- test-set JSON (например, tests/eval_cases.json)

Выход:
- JSON с per-case метриками и сводкой (по умолчанию eval_metrics.json)

Поддерживаемые метрики:
- ROUGE-L F1 (если установлен пакет rouge-score)
- BLEU (если установлен nltk)
- METEOR (если установлен nltk и ресурс wordnet)
- Опционально LLM-as-a-judge
  (relevance/faithfulness/citation_accuracy/refusal_correct/semantic_equivalence)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any

# Поддержка запуска как `python scripts/compute_metrics.py` из корня проекта.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import settings


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", (text or "").lower())


def _load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _build_case_map(test_cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(case.get("case_id", "")): case for case in test_cases}


def _safe_mean(values: list[float]) -> float | None:
    return float(mean(values)) if values else None


def _init_rouge():
    try:
        from rouge_score import rouge_scorer

        return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    except Exception:
        return None


def _init_bleu():
    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

        return sentence_bleu, SmoothingFunction().method1
    except Exception:
        return None, None


def _init_meteor():
    try:
        from nltk.translate.meteor_score import meteor_score

        return meteor_score
    except Exception:
        return None


def _init_llm_judge(model: str | None):
    try:
        from langchain_openai import ChatOpenAI
    except Exception:
        return None

    api_key = settings.openrouter_api_key
    if not api_key:
        return None

    return ChatOpenAI(
        model=model or settings.llm_model,
        api_key=api_key,
        base_url=settings.openrouter_url or None,
        temperature=0,
    )


def _score_with_llm_judge(
    llm: Any,
    *,
    query: str,
    answer: str,
    citations: list[dict[str, Any]],
    expected_answer_in_doc: bool,
    expected_answer: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    prompt = (
        "Ты оцениваешь качество RAG-ответа.\n"
        "Верни строго JSON-объект с ключами:\n"
        "relevance, faithfulness, citation_accuracy, refusal_correct, semantic_equivalence, rationale.\n"
        "Все оценки — числа от 0 до 1.\n\n"
        "semantic_equivalence: бинарная оценка, где 1 означает, что ожидаемый ответ и сгенерированный "
        "ответ эквивалентны по смыслу, и 0 означает, что нет.\n\n"
        f"query: {query}\n"
        f"answer: {answer}\n"
        f"citations: {json.dumps(citations, ensure_ascii=False)}\n"
        f"expected_answer_in_doc: {expected_answer_in_doc}\n"
        f"expected_answer_reference: {expected_answer}\n"
    )
    try:
        raw = llm.invoke(prompt).content
        parsed = json.loads(raw)
        return {
            "relevance": float(parsed.get("relevance", 0.0)),
            "faithfulness": float(parsed.get("faithfulness", 0.0)),
            "citation_accuracy": float(parsed.get("citation_accuracy", 0.0)),
            "refusal_correct": float(parsed.get("refusal_correct", 0.0)),
            "semantic_equivalence": int(1 if float(parsed.get("semantic_equivalence", 0.0)) >= 0.5 else 0),
            "rationale": str(parsed.get("rationale", "")),
        }, None
    except Exception as e:
        return None, str(e)


def compute_metrics(
    results: list[dict[str, Any]],
    test_cases: list[dict[str, Any]],
    *,
    llm_judge: bool = False,
    judge_model: str | None = None,
    max_judge_cases: int | None = None,
) -> dict[str, Any]:
    case_map = _build_case_map(test_cases)

    rouge = _init_rouge()
    sentence_bleu, bleu_smoothing = _init_bleu()
    meteor_score = _init_meteor()
    judge_llm = _init_llm_judge(judge_model) if llm_judge else None
    judged_count = 0

    per_case: list[dict[str, Any]] = []
    for row in results:
        case_id = str(row.get("case_id", ""))
        case = case_map.get(case_id, {})
        reference = case.get("expected_answer")
        hypothesis = str(row.get("answer", ""))
        success = bool(row.get("success", True))

        out: dict[str, Any] = {
            "case_id": case_id,
            "success": success,
            "error": row.get("error"),
            "has_reference": bool(reference),
            "rougeL_f1": None,
            "bleu": None,
            "meteor": None,
            "llm_judge": None,
            "llm_judge_error": None,
        }

        if not success or not reference:
            per_case.append(out)
            continue

        ref = str(reference)

        if rouge is not None:
            try:
                out["rougeL_f1"] = float(rouge.score(ref, hypothesis)["rougeL"].fmeasure)
            except Exception:
                out["rougeL_f1"] = None

        if sentence_bleu is not None:
            try:
                out["bleu"] = float(
                    sentence_bleu([_tokens(ref)], _tokens(hypothesis), smoothing_function=bleu_smoothing)
                )
            except Exception:
                out["bleu"] = None

        if meteor_score is not None:
            try:
                out["meteor"] = float(meteor_score([_tokens(ref)], _tokens(hypothesis)))
            except LookupError:
                # Обычно отсутствует NLTK corpus wordnet.
                out["meteor"] = None
            except Exception:
                out["meteor"] = None

        if judge_llm is not None:
            if max_judge_cases is None or judged_count < max_judge_cases:
                judge_result, judge_error = _score_with_llm_judge(
                    judge_llm,
                    query=str(row.get("query", "")),
                    answer=hypothesis,
                    citations=list(row.get("citations", [])),
                    expected_answer_in_doc=bool(case.get("answer_in_document", True)),
                    expected_answer=ref,
                )
                out["llm_judge"] = judge_result
                out["llm_judge_error"] = judge_error
                judged_count += 1

        per_case.append(out)

    scored = [x for x in per_case if x["success"] and x["has_reference"]]
    summary = {
        "total_cases": len(results),
        "successful_cases": sum(1 for x in per_case if x["success"]),
        "failed_cases": [x["case_id"] for x in per_case if not x["success"]],
        "scored_cases": len(scored),
        "avg_rougeL_f1": _safe_mean([x["rougeL_f1"] for x in scored if isinstance(x["rougeL_f1"], float)]),
        "avg_bleu": _safe_mean([x["bleu"] for x in scored if isinstance(x["bleu"], float)]),
        "avg_meteor": _safe_mean([x["meteor"] for x in scored if isinstance(x["meteor"], float)]),
        "llm_judged_cases": sum(1 for x in scored if isinstance(x.get("llm_judge"), dict)),
        "llm_judge_failed_cases": sum(
            1 for x in scored if x.get("llm_judge") is None and x.get("llm_judge_error")
        ),
        "llm_judge_failed_case_ids": [
            x["case_id"] for x in scored if x.get("llm_judge") is None and x.get("llm_judge_error")
        ],
        "avg_judge_relevance": _safe_mean(
            [x["llm_judge"]["relevance"] for x in scored if isinstance(x.get("llm_judge"), dict)]
        ),
        "avg_judge_faithfulness": _safe_mean(
            [x["llm_judge"]["faithfulness"] for x in scored if isinstance(x.get("llm_judge"), dict)]
        ),
        "avg_judge_citation_accuracy": _safe_mean(
            [x["llm_judge"]["citation_accuracy"] for x in scored if isinstance(x.get("llm_judge"), dict)]
        ),
        "avg_judge_refusal_correct": _safe_mean(
            [x["llm_judge"]["refusal_correct"] for x in scored if isinstance(x.get("llm_judge"), dict)]
        ),
        "semantic_equivalence_rate": _safe_mean(
            [float(x["llm_judge"]["semantic_equivalence"]) for x in scored if isinstance(x.get("llm_judge"), dict)]
        ),
    }

    return {"summary": summary, "per_case": per_case}


def main() -> None:
    parser = argparse.ArgumentParser(description="Подсчёт ROUGE/BLEU/METEOR по результатам eval-прогона")
    parser.add_argument("--results", default="eval_results_curl.json", help="Путь к файлу с результатами прогонов")
    parser.add_argument("--test-set", default="tests/eval_cases.json", help="Путь к набору тест-кейсов")
    parser.add_argument("--output", default="eval_metrics.json", help="Путь для сохранения метрик")
    parser.add_argument("--llm-judge", action="store_true", help="Включить LLM-as-a-judge")
    parser.add_argument("--judge-model", default=None, help="Модель для judge (по умолчанию LLM_MODEL)")
    parser.add_argument("--max-judge-cases", type=int, default=None, help="Ограничение числа кейсов для judge")
    args = parser.parse_args()

    results = _load_json(args.results)
    test_cases = _load_json(args.test_set)
    metrics = compute_metrics(
        results,
        test_cases,
        llm_judge=args.llm_judge,
        judge_model=args.judge_model,
        max_judge_cases=args.max_judge_cases,
    )

    Path(args.output).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено: {args.output}")
    print(json.dumps(metrics["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
