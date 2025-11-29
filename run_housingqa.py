#!/usr/bin/env python3
"""
For each HousingQA question, writes the resulting Prolog program to disk, stages the referenced
statute module, and immediately compile/runs the program with SWI-Prolog to compare the predicted
answer against the gold label.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import logging
import shutil
import subprocess
import textwrap
import threading
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from openai import OpenAI

from common.api_client import (
    _response_to_jsonable,
    _responses_create_with_retries,
    collect_text,
    reasoning_kwargs,
    temperature_kwargs,
)
from common.config import (
    BATCH_REQUESTS_JSONL,
    CODE_DIRNAME,
    CODE_FILENAME,
    DEFAULT_DATASET,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_WORKERS,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_STATUTE_PROGRAM_DIR,
    DEFAULT_SWIPL_TIMEOUT,
    DEFAULT_TEMPERATURE,
    METADATA_DIRNAME,
    RESULTS_JSONL,
    STATUTE_BUNDLE_TEMPLATE,
    STATUTE_COPY_DIRNAME,
    STATUTE_FILENAME,
    SUMMARY_FILENAME,
)
from common.file_ops import (
    _coerce_path,
    collect_required_statute_ids,
    ensure_dirs,
    load_local_env,
    load_questions,
    load_statutes_map,
)
from common.prolog_utils import (
    extract_prolog_block,
    extract_predicate_signatures,
    has_swipl_error,
    parse_answer,
    run_swipl,
)

_result_lock = threading.Lock()


PROMPT_PREAMBLE = textwrap.dedent(
    """
    You are an expert US housing lawyer and senior SWI-Prolog engineer. Convert HousingQA
    questions into runnable Prolog programs that COMPUTE the statutory answer through logical
    reasoning using the provided statute predicates (2021 law).

    CRITICAL: The program must DERIVE the answer by calling statute predicates and applying
    logic. Never hardcode the answer. The program must work correctly even if you don't know
    what the answer should be.
    """
).strip()


FIX_PROMPT_PREAMBLE = textwrap.dedent(
    """
    You are a senior SWI-Prolog engineer. You are given a previous Prolog program that failed to
    compile or run in SWI-Prolog along with the error output. Fix the program to satisfy the same
    task and constraints. Output ONLY the corrected program in a single ```prolog code block.
    Preserve the required initialization block that prints housing_answer/2.
    """
).strip()


STANDALONE_FIX_TEMPLATE = textwrap.dedent(
    """
    ### Task Context (Standalone)
    The program must translate the natural language statutes and the question facts into a SINGLE
    runnable SWI-Prolog file that computes housing_answer(Result) where Result is yes or no.
    Do not introduce external modules. Ensure determinism and avoid hardcoding the answer.

    ### Question
    {question}

    ### Natural Language Statutes
    {statutes}

    ### Previously Generated Program (to fix)
    ```prolog
    {prev_code}
    ```

    ### SWI-Prolog Error Output
    {stderr}

    Please correct the program. Keep the same high-level approach but resolve syntax, predicate,
    or module issues so the file compiles and runs.
    """
).strip()


BUNDLE_FIX_TEMPLATE = textwrap.dedent(
    """
    ### Task Context (Statute Bundle)
    The program must compute housing_answer(Result) using pre-built statute predicates that will be
    loaded automatically via ensure_loaded/1. Do NOT add module declarations or ensure_loaded lines;
    the runtime will prepend them. The answer must be derived by calling statute predicates.

    ### Question
    {question}

    ### Statute Context + Available Predicates
    {statutes_with_signatures}

    ### Previously Generated Program (to fix)
    ```prolog
    {prev_code}
    ```

    ### SWI-Prolog Error Output
    {stderr}

    Correct the program so it compiles and runs under SWI-Prolog and prints housing_answer/2 as
    specified. Keep the logic approach; fix syntax and predicate usage as needed.
    """
).strip()

PROMPT_TEMPLATE = textwrap.dedent(
    """
    ### HousingQA Sample
    - state: {state}
    - focus_year: 2021

    ### Question
    {question}

    ### Relevant Statutes
    {statutes_with_signatures}

    ### Output Requirements

    Write a Prolog program (in a single ```prolog block) that COMPUTES the answer through reasoning:

    1. **Scenario facts**: Encode the question scenario as facts
       Example: state(alabama). rent_amount(500). days_late(10).

    2. **Helper predicates**: Write predicates that call statute predicates and apply logic
       Example:
       meets_notice_requirement :-
           minimum_notice_days(RequiredDays),
           actual_notice_days(ActualDays),
           ActualDays >= RequiredDays.

    3. **Main answer predicate**: housing_answer(Result)
       - Result must be 'yes' or 'no' (atoms, lowercase)
       - Must COMPUTE Result through logical reasoning
       - Call helpers and statute predicates
       - Apply conditions, comparisons, logical operators
       - NEVER hardcode like: housing_answer(yes).

       Good: housing_answer(yes) :- meets_notice_requirement, state(alabama).
       Bad:  housing_answer(yes).  % WRONG!

    4. **Initialization block** (exactly as shown):
       :- initialization(main).
       main :-
           housing_answer(Result),
           format('housing_answer({idx},~w).~n', [Result]),
           halt.

    **Important:**
    - Module declaration and imports are added automatically - do NOT include them
    - Make the program deterministic (use cuts if needed to prevent backtracking)
    - The program will be executed by SWI-Prolog to verify correctness
    - Think step-by-step about the legal reasoning required
    """
).strip()

STANDALONE_PROMPT_PREAMBLE = textwrap.dedent(
    """
    You are an expert US housing lawyer and senior SWI-Prolog engineer. Write self-contained
    SWI-Prolog programs that encode BOTH the relevant statutes and the question's factual statement.
    Never assume pre-existing modules; every rule needed to answer the question must appear in the
    code that you output.
    """
).strip()


STANDALONE_PROMPT_TEMPLATE = textwrap.dedent(
    """
    ### HousingQA Sample
    - state: {state}
    - focus_year: 2021

    ### Question
    {question}

    ### Natural Language Statutes
    {statutes}

    ### Output Requirements

    Produce a single ```prolog block containing a COMPLETE SWI-Prolog program that:

    1. **Translates the statutes**: Create deterministic predicates (for example `statute_*` or `legal_*`)
       that capture the duties, thresholds, and rights described in the statutes above. Include brief
       comments with the citation so it is clear which statute each predicate encodes.
    2. **Translates the statement**: Encode the entire question scenario as facts and add a helper
       predicate (e.g., `scenario_statement/0`) that succeeds when the factual statement you encoded
       is satisfied. This predicate should summarize the scenario in logic form so it can be reused.
    3. **Applies reasoning**: Use helper predicates to apply the statute rules to the scenario facts.
       DO NOT hardcode the final answer; derive it from the statute predicates.
    4. **Defines housing_answer(Result)**:
       - Result must be the atom `yes` or `no`.
       - Use the helper predicates plus the statute translations to compute Result.
       - Determinism matters; use cuts or mutually exclusive clauses if needed.
    5. **Initialization block** (exactly as shown):
       :- initialization(main).
       main :-
           housing_answer(Result),
           format('housing_answer({idx},~w).~n', [Result]),
           halt.

    Additional constraints:
    - No `ensure_loaded/1` or external modules; the file must run standalone.
    - Include comments to clarify the mapping between statutes and predicates when it improves clarity.
    - Think carefully about edge cases and numeric comparisons spelled out in the statutes.
    """
).strip()


@dataclass
class QuestionSample:
    idx: int
    state: str
    question: str
    answer: str
    question_group: int
    statutes: List[Dict[str, str]]

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "QuestionSample":
        return cls(
            idx=int(raw["idx"]),
            state=raw.get("state", ""),
            question=raw.get("question", ""),
            answer=(raw.get("answer", "").strip() or "").lower(),
            question_group=int(raw.get("question_group", 0)),
            statutes=raw.get("statutes", []),
        )


@dataclass
class StatuteModule:
    idx: int
    source_path: Path
    relative_path: str
    code: str


def _load_questions_as_samples(path: Path) -> List[QuestionSample]:
    data = load_questions(path)
    return [QuestionSample.from_dict(item) for item in data]




def extract_statute_ids(statutes: List[Dict[str, str]]) -> List[int]:
    ids: List[int] = []
    seen: Set[int] = set()
    for statute in statutes:
        statute_idx = statute.get("statute_idx")
        if statute_idx is None:
            continue
        try:
            idx = int(statute_idx)
        except (TypeError, ValueError):
            continue
        if idx in seen:
            continue
        seen.add(idx)
        ids.append(idx)
    return ids


def load_statute_modules(statute_dir: Path, statute_ids: List[int]) -> List[StatuteModule]:
    modules: List[StatuteModule] = []
    for statute_idx in sorted(statute_ids):
        filename = STATUTE_FILENAME.format(idx=statute_idx)
        source_path = statute_dir / filename
        if not source_path.exists():
            raise FileNotFoundError(f"Missing verified statute module: {source_path}")
        code = source_path.read_text(encoding="utf-8").strip()
        relative_path = (Path(STATUTE_COPY_DIRNAME) / filename).as_posix()
        modules.append(StatuteModule(idx=statute_idx, source_path=source_path, relative_path=relative_path, code=code))
    return modules


def format_statute_modules(modules: List[StatuteModule]) -> str:
    blocks: List[str] = []
    for module in modules:
        blocks.append(
            textwrap.dedent(
                f"""
                #### Statute module housingqa_statute_{module.idx:07d}
                ```prolog
                {module.code}
                ```
                """
            ).strip()
        )
    return "\n\n".join(blocks)


def stage_statute_modules(modules: List[StatuteModule], statute_dest_dir: Path) -> List[Path]:
    statute_dest_dir.mkdir(parents=True, exist_ok=True)
    staged_paths: List[Path] = []
    for module in modules:
        destination = statute_dest_dir / module.source_path.name
        source_text = module.source_path.read_text(encoding="utf-8")
        lines = source_text.splitlines()
        if lines and lines[0].strip().startswith(":- module("):
            lines = lines[1:]
        stripped_text = "\n".join(lines).rstrip() + "\n"
        destination.write_text(stripped_text, encoding="utf-8")
        staged_paths.append(destination)
    return staged_paths


def write_statute_bundle(bundle_path: Path, bundle_module_name: str, modules: List[StatuteModule]) -> None:
    """Write bundle file that ensures each statute module is loaded."""
    _ = bundle_module_name  # Legacy argument; bundle no longer declares a module.
    bundle_dir = bundle_path.parent
    lines = []
    for module in modules:
        # Load each staged statute file by its full path so SWI resolves it unambiguously.
        staged_path = (bundle_dir / module.source_path.name).resolve()
        lines.append(f":- ensure_loaded('{staged_path.as_posix()}').")
    lines.append("")
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    bundle_path.write_text("\n".join(lines), encoding="utf-8")




def format_statute_with_signatures(statutes: List[Dict[str, str]], modules: List[StatuteModule]) -> str:
    """Combine natural language statute text with predicate signatures from modules."""
    blocks = []
    module_map = {m.idx: m for m in modules}

    for i, statute in enumerate(statutes, start=1):
        statute_idx = statute.get('statute_idx')
        citation = statute.get('citation', 'Unknown')
        text = (statute.get('text') or statute.get('excerpt', '')).strip()

        # Get module and extract signatures
        module = module_map.get(int(statute_idx)) if statute_idx else None
        if module:
            signatures = extract_predicate_signatures(module.code)
            sig_text = '\n'.join(f"  - {sig}" for sig in signatures) if signatures else "  (no predicates)"
            module_name = f"housingqa_statute_{statute_idx:07d}"
        else:
            sig_text = "  (module not available)"
            module_name = f"housingqa_statute_{statute_idx:07d}" if statute_idx else "unknown"

        block = f"[{i}] {citation}"
        if statute_idx:
            block += f" (statute_idx={statute_idx})"
        block += f"\n\n{text}\n\nModule: {module_name}\nAvailable predicates:\n{sig_text}"
        blocks.append(block)

    return "\n\n".join(blocks)


def prepend_module_header(prolog_code: str, question_idx: int, bundle_relative_path: str) -> str:
    """Prepend module declaration and bundle import to generated code."""
    header = f":- module(housing_case_{question_idx}, []).\n"
    bundle_path = (Path("..") / bundle_relative_path).as_posix()
    header += f":- ensure_loaded('{bundle_path}').\n\n"
    return header + prolog_code


def write_result_line(output_dir: Path, result: Dict[str, Any]) -> None:
    """Thread-safe append to results.jsonl"""
    jsonl_path = output_dir / RESULTS_JSONL
    with _result_lock:
        with jsonl_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(result) + '\n')


def hydrate_statutes(samples: List[QuestionSample], statutes_map: Dict[int, Dict[str, str]]) -> None:
    for sample in samples:
        for statute in sample.statutes:
            statute_idx = statute.get("statute_idx")
            try:
                idx = int(statute_idx)
            except (TypeError, ValueError):
                idx = None
            if idx is None:
                continue
            full = statutes_map.get(idx)
            if not full:
                continue
            if full.get("citation"):
                statute["citation"] = full["citation"]
            if full.get("text"):
                statute["text"] = full["text"]


def select_samples(samples: List[QuestionSample], limit: int) -> List[QuestionSample]:
    if limit <= 0:
        return samples
    return samples[:limit]


def format_statutes(statutes: Iterable[Dict[str, str]]) -> str:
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


def metadata_indicates_pass(metadata_path: Path) -> bool:
    """Return True if metadata file exists and has status == 'pass'."""
    if not metadata_path.exists():
        return False
    try:
        with metadata_path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        return isinstance(data, dict) and data.get("status") == "pass"
    except Exception:
        return False



def build_messages(
    sample: QuestionSample,
    statutes_with_signatures: str,
) -> List[Dict[str, str]]:
    """Build messages for LLM with natural language statutes and predicate signatures."""
    return [
        {"role": "system", "content": PROMPT_PREAMBLE},
        {
            "role": "user",
            "content": PROMPT_TEMPLATE.format(
                idx=sample.idx,
                question_group=sample.question_group,
                state=sample.state,
                question=sample.question.strip(),
                statutes_with_signatures=statutes_with_signatures,
            ),
        },
    ]


def build_standalone_messages(sample: QuestionSample, statutes_text: str, shots: int = 0) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": STANDALONE_PROMPT_PREAMBLE}]
    parts: List[str] = []

    # Always put the instructions/output format first.
    parts.append(
        STANDALONE_PROMPT_TEMPLATE.format(
            idx=sample.idx,
            question_group=sample.question_group,
            state=sample.state,
            question=sample.question.strip(),
            statutes=statutes_text,
        )
    )

    # Optional few-shot exemplars.
    if shots and shots > 0:
        example_blocks: List[str] = []

        # Example 1 (Alabama)
        ex1 = textwrap.dedent(
            """
            ### HousingQA Sample 1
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
            ```
            """
        ).strip()
        example_blocks.append(ex1)

        if shots >= 2:
            # Separator between examples
            example_blocks.append("------")
            # Example 2 (Oregon)
            ex2 = textwrap.dedent(
                """
                ### HousingQA Sample 2
                - state: Oregon
                - focus_year: 2021

                ### Question
                In an eviction action, can a tenant rebut/raise the defense that the landlord accepted partial payment of rent?

                ### Natural Language Statutes
                [1] OR. REV. STAT. § 90.370
                (1)(a) In an action for possession based upon nonpayment of the rent or in an action for rent when the tenant is in possession, the tenant may counterclaim for any amount, not in excess of the jurisdictional limits of the court in which the action is brought, that the tenant may recover under the rental agreement or this chapter, provided that the tenant must prove that prior to the filing of the landlord’s action the landlord reasonably had or should have had knowledge or had received actual notice of the facts that constitute the tenant’s counterclaim.
                (b)In the event the tenant counterclaims, the court at the landlord’s or tenant’s request may order the tenant to pay into court all or part of the rent accrued and thereafter accruing, and shall determine the amount due to each party. The party to whom a net amount is owed shall be paid first from the money paid into court, and shall be paid the balance by the other party. The court may at any time release money paid into court to either party if the parties agree or if the court finds such party to be entitled to the sum so released. If no rent remains due after application of this section and unless otherwise agreed between the parties, a judgment shall be entered for the tenant in the action for possession.
                (2)In an action for rent when the tenant is not in possession, the tenant may counterclaim as provided in subsection (1) of this section but is not required to pay any rent into court.
                (3)If the tenant does not comply with an order to pay rent into the court as provided in subsection (1) of this section, the tenant shall not be permitted to assert a counterclaim in the action for possession.
                (4)If the total amount found due to the tenant on any counterclaims is less than any rent found due to the landlord, and the tenant retains possession solely because the tenant paid rent into court under subsection (1) of this section, no attorney fees shall be awarded to the tenant unless the tenant paid at least the balance found due to the landlord into court no later than the commencement of the trial.
                (5)When a tenant is granted a continuance for a longer period than two days, and has not been ordered to pay rent into court under subsection (1) of this section, the tenant shall be ordered to pay rent into court under ORS 105.140 (Continuance) (2).

                [2] OR. REV. STAT. § 90.385
                (1) Except as provided in this section, a landlord may not retaliate by increasing rent or decreasing services, by serving a notice to terminate the tenancy or by bringing or threatening to bring an action for possession after: ...

                [3] OR. REV. STAT. § 90.390
                (2)If the tenant can prove that the landlord violated subsection (1) of this section, the tenant has a defense in any discriminatory action brought by the landlord against the tenant for possession, unless the tenant is in default in rent.

                [4] OR. REV. STAT. § 90.449
                (1)A landlord may not terminate or fail to renew a tenancy, serve a notice to terminate a tenancy, bring or threaten to bring an action for possession, increase rent, decrease services or refuse to enter into a rental agreement: ...

                [5] OR. REV. STAT. § 90.368
                (2)If, contrary to ORS 90.320 (Landlord to maintain premises in habitable condition), the landlord fails to repair a minor habitability defect, the tenant may cause the repair of the defect and deduct from the tenant’s subsequent rent obligation the actual and reasonable cost of the repair work, not to exceed $300.

                Solution (Prolog):
                ```prolog
                % Oregon landlord-tenant statutes encoded in Prolog
                % These rules are a direct logical translation of the provided statutory excerpts.
                % The program answers:
                % "In an eviction action, can a tenant rebut/raise the defense that the landlord accepted partial payment of rent?"

                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                % OR. REV. STAT. § 90.370 - Tenant counterclaims and rent paid into court
                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

                statute(ors_90_370).

                tenant_counterclaim_right(
                    ors_90_370,
                    possession_based_on_nonpayment_of_rent,
                    amount_recoverable_under_rental_agreement_or_chapter_not_exceeding_jurisdictional_limit,
                    landlord_had_or_should_have_had_knowledge_or_received_notice_of_counterclaim_facts_before_filing
                ).

                tenant_counterclaim_right(
                    ors_90_370,
                    rent_action_when_tenant_in_possession,
                    amount_recoverable_under_rental_agreement_or_chapter_not_exceeding_jurisdictional_limit,
                    landlord_had_or_should_have_had_knowledge_or_received_notice_of_counterclaim_facts_before_filing
                ).

                tenant_counterclaim_right(
                    ors_90_370,
                    rent_action_when_tenant_not_in_possession,
                    amount_recoverable_under_rental_agreement_or_chapter_not_exceeding_jurisdictional_limit,
                    landlord_had_or_should_have_had_knowledge_or_received_notice_of_counterclaim_facts_before_filing
                ).

                rent_may_be_ordered_paid_into_court_under_ors_90_370.
                tenant_must_comply_with_rent_into_court_order_to_assert_counterclaim_in_possession_action.
                tenant_may_retain_possession_if_no_rent_remains_due_after_application_of_counterclaims_under_ors_90_370.
                tenant_attorney_fee_restrictions_when_counterclaim_amount_is_less_than_rent_owed_under_ors_90_370.

                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                % OR. REV. STAT. § 90.385 - Retaliation
                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

                statute(ors_90_385).

                tenant_protected_activity(complained_to_government_agency_about_building_health_or_housing_code_materially_affecting_health_or_safety).
                tenant_protected_activity(complained_to_government_agency_about_mail_delivery_laws).
                tenant_protected_activity(complained_to_government_agency_about_anti_discrimination_laws).
                tenant_protected_activity(made_good_faith_complaint_to_landlord_related_to_tenancy).
                tenant_protected_activity(organized_or_joined_tenants_union_or_similar_organization).
                tenant_protected_activity(testified_against_landlord_in_judicial_administrative_or_legislative_proceeding).
                tenant_protected_activity(successfully_defended_action_for_possession_within_previous_six_months_subject_to_notice_exceptions).
                tenant_protected_activity(performed_or_expressed_intent_to_perform_act_to_assert_or_protect_tenant_rights_under_law).

                retaliatory_conduct_type(increase_rent).
                retaliatory_conduct_type(decrease_services).
                retaliatory_conduct_type(serve_notice_to_terminate_tenancy).
                retaliatory_conduct_type(bring_or_threaten_action_for_possession).

                tenant_defense_in_eviction(retaliation, ors_90_385).
                retaliation_exception(complaint_made_in_unreasonable_manner_time_or_harassing_effect).
                retaliation_exception(violation_caused_primarily_by_tenant_or_household_or_guest).
                retaliation_exception(tenant_in_default_in_rent_at_time_of_notice).
                retaliation_exception(alteration_or_remodeling_or_demolition_required_by_code).
                tenant_not_in_default_for_retaliation_if_rent_paid_into_court_under_ors_90_370.

                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                % OR. REV. STAT. § 90.390 - Discrimination defense (excerpted subsection (2))
                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

                statute(ors_90_390).
                tenant_defense_in_eviction(discrimination, ors_90_390).
                discrimination_defense_condition(tenant_not_in_default_in_rent).

                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                % OR. REV. STAT. § 90.449 - Protections for victims of domestic violence, etc.
                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

                statute(ors_90_449).
                dv_protected_status(victim_of_domestic_violence).
                dv_protected_status(victim_of_sexual_assault).
                dv_protected_status(victim_of_stalking).
                landlord_prohibited_conduct_under_ors_90_449(terminate_or_fail_to_renew_tenancy).
                landlord_prohibited_conduct_under_ors_90_449(serve_notice_to_terminate_tenancy).
                landlord_prohibited_conduct_under_ors_90_449(bring_or_threaten_action_for_possession).
                landlord_prohibited_conduct_under_ors_90_449(increase_rent).
                landlord_prohibited_conduct_under_ors_90_449(decrease_services).
                landlord_prohibited_conduct_under_ors_90_449(refuse_to_enter_rental_agreement).

                tenant_defense_in_eviction(domestic_violence_status, ors_90_449).
                dv_termination_exception(tenant_permits_perpetrator_presence_and_perpetrator_is_actual_and_imminent_threat_to_others).
                dv_termination_exception(tenant_permits_unauthorized_perpetrator_to_live_in_dwelling_unit_without_landlord_permission).

                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                % OR. REV. STAT. § 90.368 - Tenant repair and deduct for minor habitability defects
                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

                statute(ors_90_368).
                tenant_may_repair_and_deduct(ors_90_368, minor_habitability_defect, landlord_failed_to_repair, maximum_deduction_dollars(300)).

                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
                % General derived predicates: defenses available in an eviction action
                %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

                defense_available_in_eviction(eviction_action, retaliation) :- tenant_defense_in_eviction(retaliation, ors_90_385).
                defense_available_in_eviction(eviction_action, discrimination) :- tenant_defense_in_eviction(discrimination, ors_90_390).
                defense_available_in_eviction(eviction_action, domestic_violence_status) :- tenant_defense_in_eviction(domestic_violence_status, ors_90_449).
                defense_available_in_eviction(eviction_action, minor_habitability_repair_and_deduct) :- tenant_may_repair_and_deduct(ors_90_368, minor_habitability_defect, landlord_failed_to_repair, maximum_deduction_dollars(300)).

                question_state(oregon).
                question_scenario(eviction_action).
                question_issue(landlord_accepted_partial_payment_of_rent).

                can_tenant_raise_defense_partial_payment_in_eviction :-
                    question_state(oregon),
                    question_scenario(eviction_action),
                    defense_available_in_eviction(eviction_action, partial_payment_accepted_by_landlord).

                answer('Yes') :- can_tenant_raise_defense_partial_payment_in_eviction.
                answer('No') :- \+ can_tenant_raise_defense_partial_payment_in_eviction.

                main :- answer(Answer), write(Answer), nl.
                :- initialization(main).
                ```
                """
            ).strip()
            example_blocks.append(ex2)
        parts.append("\n\n".join(example_blocks))

    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


def build_fix_messages_standalone(sample: QuestionSample, statutes_text: str, prev_code: str, stderr: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": FIX_PROMPT_PREAMBLE},
        {
            "role": "user",
            "content": STANDALONE_FIX_TEMPLATE.format(
                question=sample.question.strip(),
                statutes=statutes_text,
                prev_code=prev_code.strip(),
                stderr=stderr.strip() or "(no stderr captured)",
            ),
        },
    ]


def build_fix_messages_bundle(sample: QuestionSample, statutes_with_signatures: str, prev_code: str, stderr: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": FIX_PROMPT_PREAMBLE},
        {
            "role": "user",
            "content": BUNDLE_FIX_TEMPLATE.format(
                question=sample.question.strip(),
                statutes_with_signatures=statutes_with_signatures,
                prev_code=prev_code.strip(),
                stderr=stderr.strip() or "(no stderr captured)",
            ),
        },
    ]




def standalone_worker(
    sample: QuestionSample,
    code_path: Path,
    metadata_path: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    # Store program/metadata paths relative to the run output directory so
    # that results remain self-contained even if the directory is moved/renamed.
    program_relpath = (Path(CODE_DIRNAME) / code_path.name).as_posix()
    metadata_relpath = (Path(METADATA_DIRNAME) / metadata_path.name).as_posix()

    statute_ids = extract_statute_ids(sample.statutes)
    group_name = getattr(args, "eval_group_map", {}).get(sample.idx)
    metadata: Dict[str, Any] = {
        "question_idx": sample.idx,
        "state": sample.state,
        "question_group": sample.question_group,
        "expected_answer": sample.answer,
        "program_path": program_relpath,
        "metadata_path": metadata_relpath,
        "statute_ids": statute_ids,
        "eval_group": group_name,
        "generation": {
            "model": args.model,
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort,
            "max_output_tokens": args.max_output_tokens,
            "mode": "standalone",
            "few_shot": getattr(args, "few_shot_count", 0),
            "self_correct": getattr(args, "self_correct", False),
            "self_correct_max": getattr(args, "self_correct_max", 0),
            "self_correct_resample": getattr(args, "self_correct_resample", False),
        },
        "execution": {
            "swipl_path": args.swipl_path,
            "timeout": args.swipl_timeout,
            "return_code": None,
            "stdout": "",
            "stderr": "",
            "observed_answer": None,
            "status": "pending",
        },
        "status": "pending",
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    complete_program = ""
    return_code = None
    stdout = ""
    stderr = ""
    parsed: Optional[Tuple[int, str]] = None
    exec_status = "pending"

    try:
        client = OpenAI()
        statutes_text = format_statutes(sample.statutes)
        metadata["statutes_prompt_text"] = statutes_text

        messages = build_standalone_messages(sample, statutes_text, shots=getattr(args, "few_shot_count", 0))
        response = _responses_create_with_retries(
            client,
            model=args.model,
            input=messages,
            max_output_tokens=args.max_output_tokens,
            **temperature_kwargs(args.model, args.temperature),
            **reasoning_kwargs(args.reasoning_effort),
        )
        json_payload = _response_to_jsonable(response)
        metadata["generation"]["raw_response"] = json_payload
        metadata["generation"]["raw_text"] = collect_text(json_payload or response)
        module_text = extract_prolog_block(metadata["generation"].get("raw_text") or "")
        metadata["parsed_program_length"] = len(module_text)
        if not module_text.strip():
            metadata["status"] = "missing_code"
            metadata["execution"]["status"] = "missing_code"
            exec_status = "missing_code"
        else:
            complete_program = module_text
            initial_program = complete_program
            code_path.parent.mkdir(parents=True, exist_ok=True)
            code_path.write_text(complete_program + "\n", encoding="utf-8")

            try:
                return_code, stdout, stderr = run_swipl(args.swipl_path, code_path, args.swipl_timeout, code_path.parent)
            except subprocess.TimeoutExpired:
                # If no self-correction is enabled, treat as a hard timeout as before.
                if not (getattr(args, "self_correct", False) or getattr(args, "self_correct_resample", False)):
                    metadata["execution"].update({"status": "timeout", "stdout": "", "stderr": ""})
                    metadata["status"] = "timeout"
                    exec_status = "timeout"
                    return metadata
                # When self-correction is enabled, treat a timeout like a compile failure
                # so that self-correct / resample logic can regenerate a new program.
                return_code = -1
                stdout = ""
                stderr = f"ERROR: SWI-Prolog execution timed out after {args.swipl_timeout} seconds."
                logging.warning(
                    "[timeout][standalone] Question %s hit SWI-Prolog timeout (%ss); treating as compile failure for self-correction.",
                    sample.idx,
                    args.swipl_timeout,
                )

            # Self-correction / resampling on compilation failure
            if has_swipl_error(return_code, stderr) and getattr(args, "self_correct", False):
                # First, if enabled, try resampling from the original prompt.
                resamples: List[Dict[str, Any]] = []
                if getattr(args, "self_correct_resample", False):
                    resample_budget = max(0, int(getattr(args, "self_correct_max", 0)) * 2)
                    for attempt in range(1, resample_budget + 1):
                        logging.info(
                            "[self-correct-resample][standalone] Question %s resample %d/%d: generating new candidate after failure (return_code=%s).",
                            sample.idx,
                            attempt,
                            resample_budget,
                            return_code,
                        )
                        resample_messages = build_standalone_messages(
                            sample, statutes_text, shots=getattr(args, "few_shot_count", 0)
                        )
                        resample_resp = _responses_create_with_retries(
                            client,
                            model=args.model,
                            input=resample_messages,
                            max_output_tokens=args.max_output_tokens,
                            **temperature_kwargs(args.model, args.temperature),
                            **reasoning_kwargs(args.reasoning_effort),
                        )
                        resample_json = _response_to_jsonable(resample_resp)
                        resample_text = collect_text(resample_json or resample_resp)
                        candidate_program = extract_prolog_block(resample_text)
                        resample_record = {
                            "attempt": attempt,
                            "candidate_len": len(candidate_program or ""),
                        }
                        if candidate_program.strip():
                            complete_program = candidate_program
                            code_path.write_text(complete_program + "\n", encoding="utf-8")
                            try:
                                return_code, stdout, stderr = run_swipl(
                                    args.swipl_path, code_path, args.swipl_timeout, code_path.parent
                                )
                            except subprocess.TimeoutExpired:
                                logging.warning(
                                    "[self-correct-resample][standalone] Question %s resample %d timeout during SWI-Prolog run.",
                                    sample.idx,
                                    attempt,
                                )
                                resample_record.update({"status": "timeout"})
                                resamples.append(resample_record)
                                break
                            resample_record.update(
                                {
                                    "status": "compiled" if return_code == 0 else "compile_error",
                                    "return_code": return_code,
                                    "stderr": stderr,
                                }
                            )
                            logging.info(
                                "[self-correct-resample][standalone] Question %s resample %d finished with status=%s, return_code=%s.",
                                sample.idx,
                                attempt,
                                resample_record["status"],
                                return_code,
                            )
                            resamples.append(resample_record)
                            if return_code == 0:
                                break
                        else:
                            resample_record.update({"status": "no_code"})
                            resamples.append(resample_record)
                    if resamples:
                        metadata["resamples"] = resamples

                # If resampling did not yield a compiling program, fall back to
                # self-correcting the original generation.
                if has_swipl_error(return_code, stderr):
                    corrections: List[Dict[str, Any]] = []
                    complete_program = initial_program
                    for attempt in range(1, int(getattr(args, "self_correct_max", 0)) + 1):
                        logging.info(
                            "[self-correct][standalone] Question %s attempt %d/%d: recompiling after failure (return_code=%s).",
                            sample.idx,
                            attempt,
                            int(getattr(args, "self_correct_max", 0)),
                            return_code,
                        )
                        fix_messages = build_fix_messages_standalone(sample, statutes_text, complete_program, stderr)
                        fix_resp = _responses_create_with_retries(
                            client,
                            model=args.model,
                            input=fix_messages,
                            max_output_tokens=args.max_output_tokens,
                            **temperature_kwargs(args.model, args.temperature),
                            **reasoning_kwargs(args.reasoning_effort),
                        )
                        fix_json = _response_to_jsonable(fix_resp)
                        fix_text = collect_text(fix_json or fix_resp)
                        fixed_code = extract_prolog_block(fix_text)
                        attempt_record = {
                            "attempt": attempt,
                            "input_stderr": stderr,
                            "fixed_code_len": len(fixed_code or ""),
                        }
                        if fixed_code.strip():
                            complete_program = fixed_code
                            code_path.write_text(complete_program + "\n", encoding="utf-8")
                            try:
                                return_code, stdout, stderr = run_swipl(
                                    args.swipl_path, code_path, args.swipl_timeout, code_path.parent
                                )
                            except subprocess.TimeoutExpired:
                                logging.warning(
                                    "[self-correct][standalone] Question %s attempt %d timeout during SWI-Prolog run.",
                                    sample.idx,
                                    attempt,
                                )
                                attempt_record.update({"status": "timeout"})
                                corrections.append(attempt_record)
                                break
                            attempt_record.update(
                                {
                                    "status": "compiled" if return_code == 0 else "compile_error",
                                    "return_code": return_code,
                                    "stderr": stderr,
                                }
                            )
                            logging.info(
                                "[self-correct][standalone] Question %s attempt %d finished with status=%s, return_code=%s.",
                                sample.idx,
                                attempt,
                                attempt_record["status"],
                                return_code,
                            )
                            corrections.append(attempt_record)
                            if return_code == 0:
                                break
                        else:
                            attempt_record.update({"status": "no_code"})
                            corrections.append(attempt_record)
                    metadata["corrections"] = corrections

            metadata["execution"].update({
                "return_code": return_code,
                "stdout": stdout,
                "stderr": stderr,
            })
            parsed = parse_answer(stdout)
            expected = sample.answer
            if return_code != 0:
                exec_status = "runtime_error"
            elif not parsed:
                exec_status = "missing_stdout"
            elif expected:
                exec_status = "pass" if parsed[1] == expected else "answer_mismatch"
            else:
                exec_status = "unknown_expected"
            metadata["execution"].update({"status": exec_status, "observed_answer": parsed[1] if parsed else None})
            metadata["status"] = exec_status

        result_line = {
            "question_idx": sample.idx,
            "state": sample.state,
            "question_group": sample.question_group,
            "question": sample.question,
            "gold_answer": sample.answer,
            "prolog_answer": parsed[1] if parsed else None,
            "status": exec_status,
            "statute_ids": statute_ids,
            "generated_prolog": complete_program,
            "stdout": stdout,
            "stderr": stderr[:1000] if stderr else "",
            "return_code": return_code if return_code is not None else -1,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "mode": "standalone",
            "eval_group": group_name,
            "timestamp": datetime.now().isoformat(),
        }
        write_result_line(args.output_dir, result_line)
        return metadata
    except Exception as exc:  # pragma: no cover - defensive
        logging.exception("Question %s standalone worker failed", sample.idx)
        metadata["status"] = "error"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        metadata["execution"]["status"] = "error"
        try:
            result_line = {
                "question_idx": sample.idx,
                "state": sample.state,
                "question_group": sample.question_group,
                "question": sample.question,
                "gold_answer": sample.answer,
                "prolog_answer": None,
                "status": "error",
                "statute_ids": statute_ids,
                "generated_prolog": complete_program,
                "stdout": "",
                "stderr": f"{type(exc).__name__}: {exc}",
                "return_code": -1,
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "mode": "standalone",
                "timestamp": datetime.now().isoformat(),
            }
            write_result_line(args.output_dir, result_line)
        except Exception:  # pragma: no cover
            pass
        return metadata
    finally:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def bundle_worker(
    sample: QuestionSample,
    statute_modules: List[StatuteModule],
    statute_bundle_relative_path: str,
    statute_bundle_filename: str,
    code_path: Path,
    metadata_path: Path,
    statute_dest_dir: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    # Store program/metadata paths relative to the run output directory.
    program_relpath = (Path(CODE_DIRNAME) / code_path.name).as_posix()
    metadata_relpath = (Path(METADATA_DIRNAME) / metadata_path.name).as_posix()

    statute_ids = [module.idx for module in statute_modules]
    group_name = getattr(args, "eval_group_map", {}).get(sample.idx)
    metadata: Dict[str, Any] = {
        "question_idx": sample.idx,
        "state": sample.state,
        "question_group": sample.question_group,
        "expected_answer": sample.answer,
        "program_path": program_relpath,
        "metadata_path": metadata_relpath,
        "statute_ids": statute_ids,
        "statute_bundle_path": statute_bundle_relative_path,
        "eval_group": group_name,
        "generation": {
            "model": args.model,
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort,
            "max_output_tokens": args.max_output_tokens,
            "mode": "statute_bundle",
            "self_correct": getattr(args, "self_correct", False),
            "self_correct_max": getattr(args, "self_correct_max", 0),
            "self_correct_resample": getattr(args, "self_correct_resample", False),
        },
        "execution": {
            "swipl_path": args.swipl_path,
            "timeout": args.swipl_timeout,
            "return_code": None,
            "stdout": "",
            "stderr": "",
            "observed_answer": None,
            "status": "pending",
        },
        "status": "pending",
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    complete_program = ""
    return_code = None
    stdout = ""
    stderr = ""
    parsed = None
    exec_status = "pending"

    try:
        client = OpenAI()
        staged_paths = stage_statute_modules(statute_modules, statute_dest_dir)
        bundle_path = statute_dest_dir / statute_bundle_filename
        bundle_module_name = Path(statute_bundle_filename).stem
        write_statute_bundle(bundle_path, bundle_module_name, statute_modules)
        metadata["statute_copy_paths"] = [str(path) for path in staged_paths]
        metadata["statute_bundle_disk_path"] = str(bundle_path)

        # Format statutes with signatures
        statutes_with_sigs = format_statute_with_signatures(sample.statutes, statute_modules)

        messages = build_messages(sample, statutes_with_sigs)
        response = _responses_create_with_retries(
            client,
            model=args.model,
            input=messages,
            max_output_tokens=args.max_output_tokens,
            **temperature_kwargs(args.model, args.temperature),
            **reasoning_kwargs(args.reasoning_effort),
        )
        json_payload = _response_to_jsonable(response)
        metadata["generation"]["raw_response"] = json_payload
        metadata["generation"]["raw_text"] = collect_text(json_payload or response)
        module_text = extract_prolog_block(metadata["generation"].get("raw_text") or "")
        metadata["parsed_program_length"] = len(module_text)
        if not module_text.strip():
            metadata["status"] = "missing_code"
            metadata["execution"]["status"] = "missing_code"
            exec_status = "missing_code"
        else:
            # Auto-prepend module header
            complete_program = prepend_module_header(module_text, sample.idx, statute_bundle_relative_path)
            initial_body = module_text
            code_path.parent.mkdir(parents=True, exist_ok=True)
            code_path.write_text(complete_program + "\n", encoding="utf-8")

            try:
                return_code, stdout, stderr = run_swipl(args.swipl_path, code_path, args.swipl_timeout, code_path.parent)
            except subprocess.TimeoutExpired:
                # If no self-correction is enabled, keep the previous timeout behavior.
                if not (getattr(args, "self_correct", False) or getattr(args, "self_correct_resample", False)):
                    metadata["execution"].update({"status": "timeout", "stdout": "", "stderr": ""})
                    metadata["status"] = "timeout"
                    exec_status = "timeout"
                    return metadata
                # With self-correction enabled, treat timeout as a compile failure so the
                # self-correct / resample pipeline can regenerate a new candidate.
                return_code = -1
                stdout = ""
                stderr = f"ERROR: SWI-Prolog execution timed out after {args.swipl_timeout} seconds."
                logging.warning(
                    "[timeout][bundle] Question %s hit SWI-Prolog timeout (%ss); treating as compile failure for self-correction.",
                    sample.idx,
                    args.swipl_timeout,
                )

            # Self-correction / resampling on compilation failure
            if has_swipl_error(return_code, stderr) and getattr(args, "self_correct", False):
                current_body = module_text

                # First, if enabled, try resampling from the original prompt.
                resamples: List[Dict[str, Any]] = []
                if getattr(args, "self_correct_resample", False):
                    resample_budget = max(0, int(getattr(args, "self_correct_max", 0)) * 2)
                    for attempt in range(1, resample_budget + 1):
                        logging.info(
                            "[self-correct-resample][bundle] Question %s resample %d/%d: generating new candidate after failure (return_code=%s).",
                            sample.idx,
                            attempt,
                            resample_budget,
                            return_code,
                        )
                        resample_messages = build_messages(sample, statutes_with_sigs)
                        resample_resp = _responses_create_with_retries(
                            client,
                            model=args.model,
                            input=resample_messages,
                            max_output_tokens=args.max_output_tokens,
                            **temperature_kwargs(args.model, args.temperature),
                            **reasoning_kwargs(args.reasoning_effort),
                        )
                        resample_json = _response_to_jsonable(resample_resp)
                        resample_text = collect_text(resample_json or resample_resp)
                        candidate_body = extract_prolog_block(resample_text)
                        resample_record = {
                            "attempt": attempt,
                            "candidate_len": len(candidate_body or ""),
                        }
                        if candidate_body.strip():
                            current_body = candidate_body
                            complete_program = prepend_module_header(current_body, sample.idx, statute_bundle_relative_path)
                            code_path.write_text(complete_program + "\n", encoding="utf-8")
                            try:
                                return_code, stdout, stderr = run_swipl(
                                    args.swipl_path, code_path, args.swipl_timeout, code_path.parent
                                )
                            except subprocess.TimeoutExpired:
                                logging.warning(
                                    "[self-correct-resample][bundle] Question %s resample %d timeout during SWI-Prolog run.",
                                    sample.idx,
                                    attempt,
                                )
                                resample_record.update({"status": "timeout"})
                                resamples.append(resample_record)
                                break
                            resample_record.update(
                                {
                                    "status": "compiled" if return_code == 0 else "compile_error",
                                    "return_code": return_code,
                                    "stderr": stderr,
                                }
                            )
                            logging.info(
                                "[self-correct-resample][bundle] Question %s resample %d finished with status=%s, return_code=%s.",
                                sample.idx,
                                attempt,
                                resample_record["status"],
                                return_code,
                            )
                            resamples.append(resample_record)
                            if return_code == 0:
                                module_text = current_body
                                break
                        else:
                            resample_record.update({"status": "no_code"})
                            resamples.append(resample_record)
                    if resamples:
                        metadata["resamples"] = resamples

                # If resampling did not yield a compiling program, fall back to
                # self-correcting the original generated body.
                if has_swipl_error(return_code, stderr):
                    corrections: List[Dict[str, Any]] = []
                    current_body = initial_body
                    for attempt in range(1, int(getattr(args, "self_correct_max", 0)) + 1):
                        logging.info(
                            "[self-correct][bundle] Question %s attempt %d/%d: recompiling after failure (return_code=%s).",
                            sample.idx,
                            attempt,
                            int(getattr(args, "self_correct_max", 0)),
                            return_code,
                        )
                        fix_messages = build_fix_messages_bundle(sample, statutes_with_sigs, current_body, stderr)
                        fix_resp = _responses_create_with_retries(
                            client,
                            model=args.model,
                            input=fix_messages,
                            max_output_tokens=args.max_output_tokens,
                            **temperature_kwargs(args.model, args.temperature),
                            **reasoning_kwargs(args.reasoning_effort),
                        )
                        fix_json = _response_to_jsonable(fix_resp)
                        fix_text = collect_text(fix_json or fix_resp)
                        fixed_body = extract_prolog_block(fix_text)
                        attempt_record = {
                            "attempt": attempt,
                            "input_stderr": stderr,
                            "fixed_code_len": len(fixed_body or ""),
                        }
                        if fixed_body.strip():
                            current_body = fixed_body
                            complete_program = prepend_module_header(current_body, sample.idx, statute_bundle_relative_path)
                            code_path.write_text(complete_program + "\n", encoding="utf-8")
                            try:
                                return_code, stdout, stderr = run_swipl(
                                    args.swipl_path, code_path, args.swipl_timeout, code_path.parent
                                )
                            except subprocess.TimeoutExpired:
                                logging.warning(
                                    "[self-correct][bundle] Question %s attempt %d timeout during SWI-Prolog run.",
                                    sample.idx,
                                    attempt,
                                )
                                attempt_record.update({"status": "timeout"})
                                corrections.append(attempt_record)
                                break
                            attempt_record.update(
                                {
                                    "status": "compiled" if return_code == 0 else "compile_error",
                                    "return_code": return_code,
                                    "stderr": stderr,
                                }
                            )
                            logging.info(
                                "[self-correct][bundle] Question %s attempt %d finished with status=%s, return_code=%s.",
                                sample.idx,
                                attempt,
                                attempt_record["status"],
                                return_code,
                            )
                            corrections.append(attempt_record)
                            if return_code == 0:
                                module_text = current_body
                                break
                        else:
                            attempt_record.update({"status": "no_code"})
                            corrections.append(attempt_record)
                    metadata["corrections"] = corrections

            metadata["execution"].update({
                "return_code": return_code,
                "stdout": stdout,
                "stderr": stderr,
            })
            parsed = parse_answer(stdout)
            expected = sample.answer
            if return_code != 0:
                exec_status = "runtime_error"
            elif not parsed:
                exec_status = "missing_stdout"
            elif expected:
                exec_status = "pass" if parsed[1] == expected else "answer_mismatch"
            else:
                exec_status = "unknown_expected"
            metadata["execution"].update({"status": exec_status, "observed_answer": parsed[1] if parsed else None})
            metadata["status"] = exec_status

        # Write result to .jsonl
        result_line = {
            "question_idx": sample.idx,
            "state": sample.state,
            "question_group": sample.question_group,
            "question": sample.question,
            "gold_answer": sample.answer,
            "prolog_answer": parsed[1] if parsed else None,
            "status": exec_status,
            "statute_ids": statute_ids,
            "generated_prolog": complete_program,
            "stdout": stdout,
            "stderr": stderr[:1000] if stderr else "",
            "return_code": return_code if return_code is not None else -1,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "mode": "statute_bundle",
            "eval_group": group_name,
            "timestamp": datetime.now().isoformat()
        }
        write_result_line(args.output_dir, result_line)

        return metadata
    except Exception as exc:  # pragma: no cover - defensive
        logging.exception("Question %s worker failed", sample.idx)
        metadata["status"] = "error"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        metadata["execution"]["status"] = "error"

        # Try to write error to .jsonl
        try:
            result_line = {
                "question_idx": sample.idx,
                "state": sample.state,
                "question_group": sample.question_group,
                "question": sample.question,
                "gold_answer": sample.answer,
                "prolog_answer": None,
                "status": "error",
                "statute_ids": statute_ids,
                "generated_prolog": complete_program,
                "stdout": "",
                "stderr": f"{type(exc).__name__}: {exc}",
                "return_code": -1,
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "mode": "statute_bundle",
                "timestamp": datetime.now().isoformat()
            }
            write_result_line(args.output_dir, result_line)
        except:  # pragma: no cover
            pass

        return metadata
    finally:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def summarize(records: List[Dict[str, Any]], skipped: int, output_dir: Path) -> None:
    counts: Dict[str, int] = {}
    group_counts: Dict[str, Dict[str, int]] = {}
    group_totals: Dict[str, int] = {}
    for record in records:
        status = record.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
        group = record.get("eval_group") or "all"
        gmap = group_counts.setdefault(group, {})
        gmap[status] = gmap.get(status, 0) + 1
        group_totals[group] = group_totals.get(group, 0) + 1
    overall_correct = counts.get("pass", 0)
    overall_total = len(records)
    overall_accuracy = (overall_correct / overall_total) if overall_total else 0.0
    group_correct: Dict[str, int] = {g: m.get("pass", 0) for g, m in group_counts.items()}
    group_accuracy: Dict[str, float] = {g: (group_correct[g] / group_totals[g]) if group_totals.get(g) else 0.0 for g in group_totals}
    payload = {
        "output_dir": str(output_dir),
        "total_requested": len(records) + skipped,
        "processed": len(records),
        "skipped_existing": skipped,
        "status_counts": counts,
        "group_status_counts": group_counts,
        "group_totals": group_totals,
        "overall_correct": overall_correct,
        "overall_accuracy": overall_accuracy,
        "group_correct": group_correct,
        "group_accuracy": group_accuracy,
        # Store locations relative to output_dir so runs remain self-contained
        # even if the whole directory is moved or renamed.
        "results_jsonl": RESULTS_JSONL,
        "metadata_dir": METADATA_DIRNAME,
        "code_dir": CODE_DIRNAME,
        "statutes_dir": STATUTE_COPY_DIRNAME,
    }
    (output_dir / SUMMARY_FILENAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def generate_batch_requests(
    samples: List[QuestionSample],
    statute_modules_map: Dict[int, List[StatuteModule]],
    args: argparse.Namespace,
    output_dir: Path,
) -> int:
    """Generate OpenAI batch API requests file and return count of requests written."""
    batch_file = output_dir / BATCH_REQUESTS_JSONL
    count = 0

    with batch_file.open('w', encoding='utf-8') as f:
        for sample in samples:
            statute_ids_for_question = extract_statute_ids(sample.statutes)
            statute_modules = statute_modules_map.get(sample.idx)

            if not statute_modules:
                logging.warning("Skipping question %s: no statute modules found.", sample.idx)
                continue

            # Format statutes with signatures
            statutes_with_sigs = format_statute_with_signatures(sample.statutes, statute_modules)
            messages = build_messages(sample, statutes_with_sigs)

            # Build request body
            body = {
                "model": args.model,
                "input": messages,
                "max_output_tokens": args.max_output_tokens,
                **temperature_kwargs(args.model, args.temperature),
                **reasoning_kwargs(args.reasoning_effort),
            }

            # Create batch request in OpenAI format
            batch_request = {
                "custom_id": f"housingqa_{sample.idx:05d}",
                "method": "POST",
                "url": "/v1/responses",
                "body": body,
            }

            f.write(json.dumps(batch_request) + '\n')
            count += 1

    logging.info("Wrote %d batch requests to %s", count, batch_file)
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate HousingQA Prolog programs via OpenAI API (realtime or batch mode).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--questions-zip", type=_coerce_path, default=DEFAULT_DATASET, help="Path to HousingQA questions.json or .zip.")
    parser.add_argument("--statutes-tsv", type=_coerce_path, default=DEFAULT_STATUTES, help="Path to HousingQA statutes.tsv for hydration.")
    parser.add_argument("--statute-program-dir", type=_coerce_path, default=DEFAULT_STATUTE_PROGRAM_DIR, help="Directory containing verified statute modules.")
    parser.add_argument("--output-dir", type=lambda p: Path(p).expanduser(), default=DEFAULT_OUTPUT_DIR, help="Root directory for generated programs + metadata.")
    parser.add_argument("--limit", type=int, default=150, help="Default selects first 100 plus 50 random (if available). <=0 means all; other values select first N.")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS, help="Number of concurrent workers.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Responses API model to call.")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature for the model.")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS, help="Maximum output tokens per response.")
    parser.add_argument("--reasoning-effort", type=str, choices=("none", "low", "medium", "high"), default=DEFAULT_REASONING_EFFORT, help="Reasoning effort hint for the model.")
    parser.add_argument("--swipl-path", type=str, default="swipl", help="Path to SWI-Prolog executable.")
    parser.add_argument("--swipl-timeout", type=int, default=DEFAULT_SWIPL_TIMEOUT, help="Seconds to allow SWI-Prolog per program.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip questions whose program + metadata already exist.")
    parser.add_argument("--batch", action="store_true", help="Generate batch API requests file instead of running realtime.")
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Translate statutes + statements directly into Prolog with no pre-built modules.",
    )
    parser.add_argument("--one-shot", action="store_true")
    parser.add_argument("--two-shot", action="store_true")
    parser.add_argument("--self-correct", action="store_true")
    parser.add_argument("--self-correct-max", type=int, default=2)
    parser.add_argument(
        "--self-correct-resample",
        action="store_true",
        help="If self-correct attempts fail to compile, resample from the original prompt up to 2 * self-correct-max times.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args()
    if args.standalone and args.batch:
        parser.error("--standalone cannot be used with --batch mode.")

    # Validate and compute few-shot count
    shot_flags = [f for f, v in [("one", args.one_shot), ("two", args.two_shot)] if v]
    if len(shot_flags) > 1:
        parser.error("Use at most one of --one-shot, --two-shot.")
    if shot_flags and not args.standalone:
        parser.error("Few-shot flags require --standalone mode.")
    args.few_shot_count = {"one": 1, "two": 2}.get(shot_flags[0], 0) if shot_flags else 0

    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    load_local_env()

    code_dir = (args.output_dir / CODE_DIRNAME).resolve()
    metadata_dir = (args.output_dir / METADATA_DIRNAME).resolve()
    statute_dest_dir = (args.output_dir / STATUTE_COPY_DIRNAME).resolve()
    ensure_dirs(code_dir, metadata_dir, statute_dest_dir)

    samples = _load_questions_as_samples(args.questions_zip)

    eval_group_map: Dict[int, str] = {}
    if args.limit <= 0:
        selected = samples
        for s in selected:
            eval_group_map[s.idx] = "all"
    elif args.limit == 150 and len(samples) > 100:
        head = samples[:100]
        remaining = samples[100:]
        k = min(50, len(remaining))
        rnd = random.sample(remaining, k) if k > 0 else []
        selected = head + rnd
        for s in head:
            eval_group_map[s.idx] = "head_100"
        for s in rnd:
            eval_group_map[s.idx] = "random_50"
    else:
        n = min(args.limit, len(samples))
        selected = samples[:n]
        for s in selected:
            eval_group_map[s.idx] = "head_only"
    setattr(args, "eval_group_map", eval_group_map)
    if not selected:
        logging.warning("No samples selected; nothing to process.")
        summarize([], 0, args.output_dir)
        return

    statute_ids = collect_required_statute_ids(selected)
    statutes_map = load_statutes_map(args.statutes_tsv, statute_ids)
    hydrate_statutes(selected, statutes_map)

    skipped = 0
    records: List[Dict[str, Any]] = []

    if args.standalone:
        work_items: List[Tuple[QuestionSample, Path, Path]] = []
        for sample in selected:
            code_path = code_dir / CODE_FILENAME.format(idx=sample.idx)
            metadata_path = metadata_dir / f"housingqa_{sample.idx:05d}.json"
            if metadata_indicates_pass(metadata_path):
                skipped += 1
                logging.info("Skipping question %s (existing pass in metadata).", sample.idx)
                continue
            if args.skip_existing and code_path.exists() and metadata_path.exists():
                skipped += 1
                logging.info("Skipping question %s (existing program + metadata).", sample.idx)
                continue
            work_items.append((sample, code_path, metadata_path))

        if not work_items:
            logging.info("No standalone jobs to execute (skipped=%d).", skipped)
            summarize([], skipped, args.output_dir)
            return

        max_workers = max(1, args.max_workers)
        if max_workers > 1:
            logging.info("Generating standalone Prolog programs with %d workers.", max_workers)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    standalone_worker,
                    sample,
                    code_path,
                    metadata_path,
                    args,
                )
                for sample, code_path, metadata_path in work_items
            ]
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                records.append(record)
                logging.info("Question %s status: %s", record.get("question_idx"), record.get("status"))
    else:
        work_items_bundle: List[Tuple[QuestionSample, List[StatuteModule], str, str, Path, Path]] = []
        for sample in selected:
            code_path = code_dir / CODE_FILENAME.format(idx=sample.idx)
            metadata_path = metadata_dir / f"housingqa_{sample.idx:05d}.json"
            if metadata_indicates_pass(metadata_path):
                skipped += 1
                logging.info("Skipping question %s (existing pass in metadata).", sample.idx)
                continue
            if args.skip_existing and code_path.exists() and metadata_path.exists():
                skipped += 1
                logging.info("Skipping question %s (existing program + metadata).", sample.idx)
                continue

            statute_ids_for_question = extract_statute_ids(sample.statutes)
            try:
                statute_modules = load_statute_modules(args.statute_program_dir, statute_ids_for_question)
            except FileNotFoundError as exc:
                logging.warning("Skipping question %s: %s", sample.idx, exc)
                continue

            statute_bundle_filename = STATUTE_BUNDLE_TEMPLATE.format(idx=sample.idx)
            statute_bundle_relative_path = (Path(STATUTE_COPY_DIRNAME) / statute_bundle_filename).as_posix()
            work_items_bundle.append(
                (
                    sample,
                    statute_modules,
                    statute_bundle_relative_path,
                    statute_bundle_filename,
                    code_path,
                    metadata_path,
                )
            )

        if not work_items_bundle:
            logging.info("No jobs to execute (skipped=%d).", skipped)
            summarize([], skipped, args.output_dir)
            return

        if args.batch:
            statute_modules_map: Dict[int, List[StatuteModule]] = {}
            for sample, statute_modules, _, _, _, _ in work_items_bundle:
                statute_modules_map[sample.idx] = statute_modules

            samples_for_batch = [item[0] for item in work_items_bundle]
            count = generate_batch_requests(samples_for_batch, statute_modules_map, args, args.output_dir)
            logging.info(
                "Batch mode: generated %d requests. Upload %s to OpenAI batch API.",
                count,
                args.output_dir / BATCH_REQUESTS_JSONL,
            )
            return

        max_workers = max(1, args.max_workers)
        if max_workers > 1:
            logging.info("Generating Prolog programs with %d workers.", max_workers)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    bundle_worker,
                    sample,
                    statute_modules,
                    statute_bundle_relative_path,
                    statute_bundle_filename,
                    code_path,
                    metadata_path,
                    statute_dest_dir,
                    args,
                )
                for (
                    sample,
                    statute_modules,
                    statute_bundle_relative_path,
                    statute_bundle_filename,
                    code_path,
                    metadata_path,
                ) in work_items_bundle
            ]
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                records.append(record)
                logging.info(
                    "Question %s status: %s",
                    record.get("question_idx"),
                    record.get("status"),
                )

    summarize(records, skipped, args.output_dir)


if __name__ == "__main__":
    main()
