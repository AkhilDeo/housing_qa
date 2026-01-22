#!/usr/bin/env python3
"""
Create DPO (Direct Preference Optimization) training dataset from strong and weak model outputs
following the Delta Learning Hypothesis principles.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import Counter

# Import prompt templates from run_housingqa
from run_housingqa import (
    STANDALONE_PROMPT_PREAMBLE,
    STANDALONE_PROMPT_TEMPLATE,
)


def load_results(results_path: Path) -> Dict[int, Dict[str, Any]]:
    """Load results.jsonl and index by question_idx."""
    results = {}
    with open(results_path, 'r', encoding='utf-8') as f:
        for line in f:
            result = json.loads(line.strip())
            idx = result['question_idx']
            results[idx] = result
    return results


def load_metadata(metadata_path: Path) -> Dict[str, Any]:
    """Load metadata JSON file."""
    with open(metadata_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_statutes(statutes: List[Dict[str, str]]) -> str:
    """Format statutes exactly as done in run_housingqa.py format_statutes()."""
    blocks = []
    for i, statute in enumerate(statutes, start=1):
        citation = statute.get("citation", "Unknown citation")
        excerpt = (statute.get("text") or statute.get("excerpt") or "").strip()
        statute_idx = statute.get("statute_idx")
        header = f"[{i}] {citation}"
        if statute_idx is not None:
            header += f" (statute_idx={statute_idx})"
        blocks.append(f"{header}\n{excerpt}")
    return "\n\n".join(blocks)


def build_1shot_prompt(state: str, question: str, statutes_text: str, idx: int) -> str:
    """
    Build the exact 1-shot prompt used during generation.
    Replicates build_standalone_messages() with shots=1.
    Collapses system and user prompts into a single continuous prompt.
    """
    # Start with system preamble
    prompt_parts = [STANDALONE_PROMPT_PREAMBLE]

    # Add the main prompt template
    prompt_parts.append(
        STANDALONE_PROMPT_TEMPLATE.format(
            idx=idx,
            question_group=0,  # Not critical for prompt reconstruction
            state=state,
            question=question.strip(),
            statutes=statutes_text,
        )
    )

    # Add the 1-shot Alabama example (lines 539-686 from run_housingqa.py)
    example_1shot = """### HousingQA Sample 1
- state: Alabama
- focus_year: 2021

### Question
Is there a state/territory law regulating residential evictions?

### Natural Language Statutes
[1] ALA. CODE § 35-9A-141(11)
(11) "premises" means a dwelling unit and the structure of which it is a part and facilities and appurtenances therein and grounds, areas, and facilities held out for the use of tenants generally or whose use is promised by the rental agreement to the tenant;

Solution (Prolog):
```prolog
% =========================================
% HousingQA example: Alabama, idx = 0
% =========================================
%
% JSON (simplified):
%   state:    "Alabama"
%   question: "Is there a state/territory law regulating residential evictions?"
%   statute:  ALA. CODE § 35-9A-141(11)
%
% Goal: When compiled & run (e.g., with GNU Prolog gplc),
%       print "Yes" if the logical query implied by the
%       question is true, otherwise print "No".
%
% NOTE: This file already contains the translation of the
%       statute into logical predicates. Prolog just uses
%       those predicates to reason.

% -----------------------------------------
% Basic QA item facts (from the JSON)
% -----------------------------------------

state(alabama).

% qa_item(Index, State, QuestionText).
qa_item(
    0,
    alabama,
    "Is there a state/territory law regulating residential evictions?"
).

% -----------------------------------------
% Translation of ALA. CODE § 35-9A-141(11)
% into logical predicates
% -----------------------------------------
%
% Statute text (for human reference):
%   (11) "premises" means a dwelling unit and the structure of which it
%   is a part and facilities and appurtenances therein and grounds,
%   areas, and facilities held out for the use of tenants generally or
%   whose use is promised by the rental agreement to the tenant;

% Statute identifier and its state
statute(ala_code_35_9a_141_11).
statute_of_state(ala_code_35_9a_141_11, alabama).

% Key legal terms (conceptual translation)
legal_term(premises).
legal_term(dwelling_unit).
legal_term(tenant).
legal_term(rental_agreement).

% The statute defines the legal term "premises".
defines(ala_code_35_9a_141_11, premises).

% The definition of "premises" includes a dwelling unit and related parts.
includes_in_premises(ala_code_35_9a_141_11, dwelling_unit).
includes_in_premises(ala_code_35_9a_141_11, structure_part_of_dwelling_unit).
includes_in_premises(ala_code_35_9a_141_11, facilities_and_appurtenances_therein).
includes_in_premises(ala_code_35_9a_141_11, grounds_areas_facilities_for_tenants_use).
includes_in_premises(ala_code_35_9a_141_11, facilities_promised_by_rental_agreement_to_tenant).

% The statute explicitly refers to tenants and rental agreements.
refers_to(ala_code_35_9a_141_11, tenant).
refers_to(ala_code_35_9a_141_11, rental_agreement).

% -----------------------------------------
% Domain rules (pure logic; no text parsing)
% -----------------------------------------

% A statute is a residential landlord–tenant statute if:
%   - it defines "premises", AND
%   - the premises include a dwelling unit, AND
%   - it refers to tenants and rental agreements.
residential_landlord_tenant_statute(Law) :-
    defines(Law, premises),
    includes_in_premises(Law, dwelling_unit),
    refers_to(Law, tenant),
    refers_to(Law, rental_agreement).

% Any residential landlord–tenant statute is treated as regulating
% residential evictions (eviction procedures are part of that scheme).
regulates_residential_evictions(Law) :-
    residential_landlord_tenant_statute(Law).

% A state has a law regulating residential evictions if it has at least
% one statute that regulates residential evictions.
state_has_residential_eviction_law(State) :-
    statute_of_state(Law, State),
    regulates_residential_evictions(Law).

% -----------------------------------------
% Mapping question text to a logical query
% -----------------------------------------

% This question text corresponds to state_has_residential_eviction_law/1.
question_predicate(
    "Is there a state/territory law regulating residential evictions?",
    state_has_residential_eviction_law
).

% derived_answer(+Idx, -AnsYesNo).
% AnsYesNo is 'yes' if the logical predicate for the question holds,
% otherwise 'no'.
derived_answer(Idx, yes) :-
    qa_item(Idx, State, Question),
    question_predicate(Question, Pred),
    Goal =.. [Pred, State],
    call(Goal), !.
derived_answer(Idx, no) :-
    qa_item(Idx, State, Question),
    question_predicate(Question, Pred),
    Goal =.. [Pred, State],
    \\+ call(Goal).

% Map yes/no atoms to the exact output strings "Yes"/"No".
answer_string(yes, 'Yes').
answer_string(no,  'No').

% -----------------------------------------
% main/0: run logical query and print Yes/No
% -----------------------------------------

main :-
    Idx = 0,
    derived_answer(Idx, Ans),
    answer_string(Ans, Str),
    write(Str), nl.

% Tell GNU Prolog what to run when the program starts.
:- initialization(main).
```"""

    prompt_parts.append(example_1shot)

    # Return single collapsed prompt (system + user combined)
    return "\n\n".join(prompt_parts)


def determine_delta_type(strong_status: str, weak_status: str,
                         strong_answer: Optional[str], weak_answer: Optional[str],
                         gold_answer: str) -> str:
    """Determine the type of quality delta between strong and weak outputs."""
    strong_correct = (strong_status == "pass" and strong_answer == gold_answer)
    weak_correct = (weak_status == "pass" and weak_answer == gold_answer)
    strong_executes = (strong_status == "pass")
    weak_executes = (weak_status == "pass")

    if strong_executes and weak_executes:
        if strong_correct and weak_correct and strong_answer == weak_answer:
            return "both_pass_same_answer"
        elif strong_correct and not weak_correct:
            return "both_pass_different_answer"
        elif strong_correct and weak_correct:
            return "both_pass_same_answer"
        else:
            return "both_pass_same_answer"  # Default for both passing
    elif strong_executes and not weak_executes:
        if strong_correct:
            return "correctness_and_execution"
        else:
            return "execution_quality"
    else:
        return "unknown"


def create_dpo_pairs(strong_dir: Path, weak_dir: Path) -> List[Dict[str, Any]]:
    """Create DPO preference pairs from strong and weak model outputs."""
    print("Loading results from both models...")
    strong_results = load_results(strong_dir / "results.jsonl")
    weak_results = load_results(weak_dir / "results.jsonl")

    print(f"Loaded {len(strong_results)} strong results and {len(weak_results)} weak results")

    pairs = []
    skipped_no_match = 0
    skipped_strong_fail = 0
    skipped_weak_better = 0
    skipped_no_metadata = 0

    # Get common question indices
    common_indices = set(strong_results.keys()) & set(weak_results.keys())
    print(f"Found {len(common_indices)} common question indices")

    for idx in sorted(common_indices):
        strong = strong_results[idx]
        weak = weak_results[idx]

        # Filter: Only include pairs where strong model passes
        if strong['status'] != 'pass':
            skipped_strong_fail += 1
            continue

        # Skip if weak model somehow did better (shouldn't happen, but be safe)
        if weak['status'] == 'pass' and strong['status'] != 'pass':
            skipped_weak_better += 1
            continue

        # Load metadata to get statutes and reconstruct prompt
        strong_metadata_path = strong_dir / "metadata" / f"housingqa_{idx:05d}.json"
        if not strong_metadata_path.exists():
            skipped_no_metadata += 1
            continue

        strong_metadata = load_metadata(strong_metadata_path)

        # Extract statute information from metadata
        # The metadata contains statutes_prompt_text which is the formatted statutes
        statutes_text = strong_metadata.get('statutes_prompt_text', '')

        # Reconstruct the exact 1-shot prompt
        prompt = build_1shot_prompt(
            state=strong['state'],
            question=strong['question'],
            statutes_text=statutes_text,
            idx=idx
        )

        # Determine delta type
        delta_type = determine_delta_type(
            strong['status'], weak['status'],
            strong.get('prolog_answer'), weak.get('prolog_answer'),
            strong['gold_answer']
        )

        # Wrap prolog code in markdown code blocks
        chosen_prolog = f"```prolog\n{strong['generated_prolog']}\n```"
        rejected_prolog = f"```prolog\n{weak['generated_prolog']}\n```"

        # Create DPO pair
        pair = {
            "prompt": prompt,
            "chosen_prolog": chosen_prolog,
            "rejected_prolog": rejected_prolog,
            "delta_type": delta_type,
            "metadata": {
                "question_idx": idx,
                "state": strong['state'],
                "gold_answer": strong['gold_answer'],
                "chosen_answer": strong.get('prolog_answer'),
                "rejected_answer": weak.get('prolog_answer'),
                "chosen_status": strong['status'],
                "rejected_status": weak['status'],
            }
        }

        pairs.append(pair)

    print(f"\nPair creation statistics:")
    print(f"  Total pairs created: {len(pairs)}")
    print(f"  Skipped (strong model failed): {skipped_strong_fail}")
    print(f"  Skipped (weak better than strong): {skipped_weak_better}")
    print(f"  Skipped (no metadata): {skipped_no_metadata}")

    # Count delta types
    delta_counts = Counter(p['delta_type'] for p in pairs)
    print(f"\nDelta type distribution:")
    for delta_type, count in sorted(delta_counts.items()):
        print(f"  {delta_type}: {count} ({100*count/len(pairs):.1f}%)")

    return pairs


def split_train_test(pairs: List[Dict[str, Any]], test_ratio: float = 0.2,
                     seed: int = 42) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split pairs into train and test sets."""
    random.seed(seed)
    shuffled = pairs.copy()
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * (1 - test_ratio))
    train = shuffled[:split_idx]
    test = shuffled[split_idx:]

    return train, test


def save_jsonl(data: List[Dict[str, Any]], path: Path):
    """Save data to JSONL file."""
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    print(f"Saved {len(data)} items to {path}")


def save_summary(pairs: List[Dict[str, Any]], train: List[Dict[str, Any]],
                test: List[Dict[str, Any]], output_dir: Path):
    """Save summary statistics."""
    delta_counts = Counter(p['delta_type'] for p in pairs)
    train_delta_counts = Counter(p['delta_type'] for p in train)
    test_delta_counts = Counter(p['delta_type'] for p in test)

    summary = {
        "total_pairs": len(pairs),
        "train_pairs": len(train),
        "test_pairs": len(test),
        "test_ratio": len(test) / len(pairs) if pairs else 0,
        "delta_type_counts": dict(delta_counts),
        "train_delta_counts": dict(train_delta_counts),
        "test_delta_counts": dict(test_delta_counts),
        "random_seed": 42,
    }

    summary_path = output_dir / "dpo_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {summary_path}")


def main():
    # Paths
    strong_dir = Path("/home/adeo1/sara_parse/housing_qa/out/generated_prolog-gpt5nano_default_num_samplesall_self-correct-max3_resample-on")
    weak_dir = Path("/home/adeo1/sara_parse/housing_qa/out/generated_prolog-qwen2_5-32b-vllm")
    output_dir = Path("/home/adeo1/sara_parse/housing_qa/out/dpo_dataset")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Create DPO pairs
    print("\n" + "="*80)
    print("Creating DPO preference pairs...")
    print("="*80 + "\n")
    pairs = create_dpo_pairs(strong_dir, weak_dir)

    if not pairs:
        print("ERROR: No pairs created!")
        return

    # Split into train/test
    print("\n" + "="*80)
    print("Splitting into train/test sets...")
    print("="*80 + "\n")
    train, test = split_train_test(pairs, test_ratio=0.2, seed=42)
    print(f"Train: {len(train)} pairs ({100*len(train)/len(pairs):.1f}%)")
    print(f"Test: {len(test)} pairs ({100*len(test)/len(pairs):.1f}%)")

    # Save outputs
    print("\n" + "="*80)
    print("Saving outputs...")
    print("="*80 + "\n")
    save_jsonl(train, output_dir / "dpo_train.jsonl")
    save_jsonl(test, output_dir / "dpo_test.jsonl")
    save_summary(pairs, train, test, output_dir)

    print("\n" + "="*80)
    print("Done!")
    print("="*80)
    print(f"\nOutput files:")
    print(f"  - {output_dir / 'dpo_train.jsonl'}")
    print(f"  - {output_dir / 'dpo_test.jsonl'}")
    print(f"  - {output_dir / 'dpo_summary.json'}")


if __name__ == "__main__":
    main()
