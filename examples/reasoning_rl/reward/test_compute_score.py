# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the reasoning_rl four-domain reward dispatcher.

Run from the repo root:  pytest examples/reasoning_rl/reward/test_compute_score.py -v
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compute_score import (
    _REP_MIN_COUNT,
    _align_callable_name,
    _code_score,
    _conditional_match,
    _dedupe_keep_order,
    _evaluated_gt_match,
    _extract_final_response,
    _gt_segment_match,
    _labeled_decimal_match,
    _math_last_resort,
    _math_pred_values,
    _normalized_text_match,
    _numeric_literal_match,
    _or_branch_match,
    _repetition_penalty,
    _safe_float_expr,
    _unverifiable_code_ground_truth,
    _yes_no_match,
    compute_score,
    extract_logic_answer,
    format_ok,
    logic_answer_match,
)


def think_wrap(response: str, think: str = "some reasoning") -> str:
    """A Qwen3-4B thinking-template-compliant response for gate-passing tests."""
    return f"<think>{think}</think>\n\n{response}"


# ---------------------------------------------------------------------------
# answer extraction
# ---------------------------------------------------------------------------


class TestExtractLogicAnswer:
    def test_answer_tag_last_occurrence(self):
        sol = "thinking <answer>wrong</answer> more <answer> 42 </answer>"
        assert extract_logic_answer(sol) == "42"

    def test_boxed_fallback(self):
        assert extract_logic_answer("reasoning ... $\\boxed{\\frac{1}{2}}$ done") == "\\frac{1}{2}"

    def test_boxed_balanced_braces(self):
        assert extract_logic_answer("so $\\boxed{{2, 3}}$") == "{2, 3}"

    def test_final_answer_line(self):
        assert extract_logic_answer("blah\nFinal Answer: B\n") == "B"

    def test_the_answer_is_line(self):
        # SynLogic web_of_lies / cryptarithm convention.
        assert extract_logic_answer("reasoning...\nThe answer is **no, no, yes**.\n") == "**no, no, yes**"

    def test_answer_tag_beats_boxed(self):
        sol = "$\\boxed{99}$ then <answer>42</answer>"
        assert extract_logic_answer(sol) == "42"

    def test_fenced_block_fallback(self):
        # SynLogic skyscraper_puzzle / zebra_puzzle require a fenced block.
        sol = "analysis...\n最终解答：\n```python\n[[3, 2], [1, 4]]\n```\n"
        assert extract_logic_answer(sol) == "[[3, 2], [1, 4]]"

    def test_fences_stripped_inside_answer_tag(self):
        sol = '<answer>```json\n{"a": 1}\n```</answer>'
        assert extract_logic_answer(sol) == '{"a": 1}'

    def test_no_answer(self):
        assert extract_logic_answer("no final answer here") is None

    def test_bare_final_response(self):
        # Reasoning Gym (and SynLogic tasks phrased "respond with only your
        # answer") ask for a bare answer, so a compliant generation may carry no
        # marker at all; the visible body is then the answer.
        assert extract_logic_answer("<think>six steps</think>\n\n6") == "6"
        assert extract_logic_answer("<think>x</think>\n\n8 6 2 1\n4 5 3 8") == "8 6 2 1\n4 5 3 8"

    def test_bare_body_prefers_markers_first(self):
        # The body fallback must not shadow the structured extractors.
        assert extract_logic_answer("<think>x</think>\n\n<answer>42</answer>") == "42"
        assert extract_logic_answer("<think>x</think>\n\nnothing useful") == "nothing useful"
        assert extract_logic_answer("<think>x</think>\n\n") is None


# ---------------------------------------------------------------------------
# normalised matching
# ---------------------------------------------------------------------------


class TestLogicAnswerMatch:
    def test_text_casefold_and_whitespace(self):
        assert logic_answer_match("  The   CAT ", "the cat")

    def test_numeric_equivalence(self):
        assert logic_answer_match("42.0", "42")
        assert logic_answer_match("0.5", "0.5")

    def test_numeric_mismatch(self):
        assert not logic_answer_match("41", "42")

    def test_numeric_mismatch_is_not_hidden_by_a_relative_tolerance(self):
        # Regression: rel_tol=1e-6 accepted 1000000.5 for a gold of 1000000.
        assert not logic_answer_match("1000000.5", "1000000")
        assert not logic_answer_match("0.0000005", "0")

    def test_grid_structural(self):
        # SynLogic arc_agi style: ground truth serialised via json.dumps.
        gt = json.dumps([[1, 9], [0, 1]])
        assert logic_answer_match("[[1, 9], [0, 1]]", gt)
        assert logic_answer_match("[[1,9],[0,1]]", gt)
        assert not logic_answer_match("[[1, 9], [0, 2]]", gt)

    def test_grid_numeric_tolerance(self):
        gt = json.dumps([[1.0, 2.0]])
        assert logic_answer_match("[[1, 2]]", gt)

    def test_non_integral_grid_cell_is_not_truncated(self):
        # Regression: int() turned [[1.7, 2]] into [[1, 2]] and matched; JSON
        # booleans were read as 1/0.  Neither shape is an integer grid.
        assert not logic_answer_match("[[1.7, 2]]", "[[1, 2]]")
        assert not logic_answer_match("[[-1.9, 2]]", "[[-1, 2]]")
        assert not logic_answer_match("[[true, false]]", "[[1, 0]]")

    def test_non_finite_grid_is_not_a_crash(self):
        # ``ast``/``json`` decode "1e999" and "Infinity" to inf; int(inf) used
        # to raise OverflowError inside _parse_grid_matrix and kill the reward
        # worker.  Such an answer is simply not an integer grid, so the grid
        # path must decline and the ordinary comparisons decide the score.
        for gt in ("[[1e999, 2]]", "[1e999, 2]", "[[Infinity]]"):
            assert logic_answer_match("[[1, 2]]", gt) is False
        # A matching non-finite answer is still credited by the structural path.
        assert logic_answer_match("[[1e999, 2]]", "[[1e999, 2]]")

    def test_none_prediction(self):
        assert not logic_answer_match(None, "42")

    def test_empty_ground_truth(self):
        assert not logic_answer_match("42", "")

    def test_enigmata_whitespace_grid(self):
        # Rows separated by double spaces / newlines collapse identically.
        gt = "7 0 7  0 7 0\n7 0 0"
        assert logic_answer_match("7 0 7 0 7 0 7 0 0", gt)

    def test_comma_spacing_invariant(self):
        # SynLogic boolean_expressions gt is "A,C,D,E"; models naturally
        # write "A, C, D, E".
        assert logic_answer_match("A, C, D, E", "A,C,D,E")
        assert not logic_answer_match("A, C, D, F", "A,C,D,E")

    def test_inner_quotes_invariant(self):
        # SynLogic cipher gt is "[[WORD]]" (unparseable); the prompt example
        # tells the model to output "[['WORD']]".
        assert logic_answer_match("[['HILDRQHZPQ']]", "[[HILDRQHZPQ]]")
        assert not logic_answer_match("[['HILDRQHZPX']]", "[[HILDRQHZPQ]]")

    def test_bold_emphasis_stripped(self):
        # SynLogic web_of_lies asks for 'The answer is **yes, no**'.
        assert logic_answer_match("**no, no, no, yes**", "no, no, no, yes")

    def test_latex_text_wrapper_stripped(self):
        # Regression (reward_bug2 idx 208, space_reasoning_tree): the model
        # boxed \text{cucumber, ...} and scored 0 against the bare ground
        # truth; wrappers are presentation in the logic domain too.
        gt = "cucumber, rope, science kit, whiteboard"
        assert logic_answer_match("\\text{cucumber, rope, science kit, whiteboard}", gt)
        assert logic_answer_match("\\mathrm{cucumber,\\ rope,\\ science\\ kit,\\ whiteboard}", gt)
        assert not logic_answer_match("\\text{cucumber}", gt)
        assert not logic_answer_match("\\text{cucumber, rope, science kit, whiteboard}", "cucumber")

    def test_token_spacing_still_significant(self):
        # Loose form must not collapse spaces between tokens.
        assert not logic_answer_match("123", "1 2 3")

    def test_unordered_coord_tasks_canonicalised(self):
        # norinori dominos: domino order and cell order within a domino are
        # both irrelevant; minesweeper/star_placement behave the same way.
        gt = json.dumps([[[3, 1], [3, 2]], [[5, 1], [5, 2]]])
        assert logic_answer_match("[[(5, 1), (5, 2)], [(3, 2), (3, 1)]]", gt, task="norinori")
        assert not logic_answer_match("[[(5, 1), (5, 2)], [(3, 2), (3, 3)]]", gt, task="norinori")
        gt_ms = json.dumps([[3, 7], [4, 6]])
        assert logic_answer_match("[(4, 6), (3, 7)]", gt_ms, task="minesweeper")

    def test_grid_order_still_significant_without_task(self):
        # The same shuffled-rows input must NOT match for grid tasks (campsite)
        # or when no task is supplied.
        gt = json.dumps([[3, 4], [1, 2]])
        assert not logic_answer_match("[[1, 2], [3, 4]]", gt, task="campsite")
        assert not logic_answer_match("[[1, 2], [3, 4]]", gt)

    def test_enigmata_coordinate_sets_canonicalised(self):
        # Enigmata hitori/kakurasu/light_up store the blacked-out / bulb cells in
        # generator order while the official verifiers compare them as Python
        # sets, so only the membership may decide the reward.
        gold = json.dumps([[2, 4], [3, 3], [4, 4]])
        for task in ("hitori", "kakurasu", "light_up", "minesweeper"):
            assert logic_answer_match("[(4, 4), (2, 4), (3, 3)]", gold, task=task)
            assert not logic_answer_match("[(4, 4), (2, 4)]", gold, task=task)
            assert not logic_answer_match("[(4, 4), (2, 4), (4, 3)]", gold, task=task)


class TestSynLogicPromptConventions:
    """The prompt-mandated answer shape must not decide the reward.

    Audited against every SynLogic task (48,677 rows / 35 tasks): the stored
    ``game_data_str.answer`` is not always written in the format the prompt
    demands, so both shapes have to score 1.0.
    """

    def test_wrapped_row_grid_vs_nested_ground_truth(self):
        # futoshiki asks for "[[A B C,D E F,G H I]]" but stores a nested list.
        nested = "[[2, 4, 3, 1], [1, 2, 4, 3], [3, 1, 2, 4], [4, 3, 1, 2]]"
        assert logic_answer_match("[[2 4 3 1,1 2 4 3,3 1 2 4,4 3 1 2]]", nested, task="futoshiki")
        assert not logic_answer_match("[[2 4 3 1,1 2 4 3,3 1 2 4,4 3 1 9]]", nested, task="futoshiki")
        # calcudoko stores the wrapped form, so the natural nested list must pass.
        wrapped = "[[4 2 1 3,1 3 2 4,2 4 3 1,3 1 4 2]]"
        assert logic_answer_match("[[4, 2, 1, 3], [1, 3, 2, 4], [2, 4, 3, 1], [3, 1, 4, 2]]", wrapped, task="calcudoko")
        assert not logic_answer_match(
            "[[4, 2, 1, 3], [1, 3, 2, 4], [2, 4, 3, 1], [3, 1, 4, 9]]", wrapped, task="calcudoko"
        )

    def test_double_bracket_wrapped_expression(self):
        # math_path: the answer is "[[expr]]" and the generator's operator
        # spacing ("9 +6 -7") differs from anything a model writes.
        gt = "9 +6 -7 +(6 %5) -7 *9 +3 *(0 *4) %8 = -54"
        assert logic_answer_match(f"[[{gt}]]", gt, task="math_path")
        assert logic_answer_match("[[9+6-7+(6%5)-7*9+3*(0*4)%8=-54]]", gt, task="math_path")
        assert not logic_answer_match("[[9+6-7+(6%5)-7*9+3*(0*4)%8=-53]]", gt, task="math_path")

    def test_answer_container_unwrapped(self):
        # buggy_tables requires {"result": [{"answer": X}]} in a JSON block.
        assert logic_answer_match('{"result": [{"answer": 8924.00}]}', "8924.00", task="buggy_tables")
        assert logic_answer_match('{"answer": "42"}', "42", task="buggy_tables")
        assert not logic_answer_match('{"result": [{"answer": 8924.00}]}', "8925.00", task="buggy_tables")

    def test_goods_exchange_is_order_insensitive(self):
        # The answer is a set of (person, item) pairs; only its members matter.
        gt = "(('Alice','x'),('Bob','y'))"
        assert logic_answer_match("(('Bob','y'),('Alice','x'))", gt, task="goods_exchange")
        assert not logic_answer_match("(('Bob','x'),('Alice','y'))", gt, task="goods_exchange")

    def test_wrapper_tolerance_never_removes_credit(self):
        # Unwrapping happens only after every plain comparison failed, so a
        # wrapped *wrong* answer and a plain right answer behave unchanged.
        gt = json.dumps([[1, 2], [3, 4]])
        assert logic_answer_match("[[1, 2], [3, 4]]", gt, task="arc_agi")
        assert not logic_answer_match('{"result": [{"answer": [[1, 2], [3, 5]]}]}', gt, task="arc_agi")


# ---------------------------------------------------------------------------
# dispatcher contract
# ---------------------------------------------------------------------------


class TestComputeScore:
    def test_logic_correct(self):
        gt = json.dumps({"answer": "42", "task": "sudoku"})
        res = compute_score("logic_synlogic", think_wrap("<answer>42</answer>"), gt)
        assert res == {"score": 1.0}

    def test_logic_wrong(self):
        gt = json.dumps({"answer": "42", "task": "sudoku"})
        res = compute_score("logic_enigmata", think_wrap("<answer>43</answer>"), gt)
        assert res == {"score": -0.02}  # flat wrong band

    def test_logic_missing_answer(self):
        gt = json.dumps({"answer": "42", "task": "sudoku"})
        res = compute_score("logic_reasoning_gym", think_wrap("i give up"), gt)
        assert res == {"score": 0.0}

    def test_logic_bare_ground_truth_tolerated(self):
        # Non-JSON ground truth (schema drift) falls back to raw string compare.
        res = compute_score("logic_arc", think_wrap("<answer>yes</answer>"), "yes")
        assert res == {"score": 1.0}

    def test_logic_bare_response_scored(self):
        # No <answer> tag: Reasoning Gym prompts ask for a bare answer.
        gt = json.dumps({"answer": "6", "task": "maze"})
        assert compute_score("logic_reasoning_gym", think_wrap("6"), gt) == {"score": 1.0}
        assert compute_score("logic_reasoning_gym", think_wrap("7"), gt) == {"score": -0.02}

    def test_non_finite_answer_scores_zero(self):
        # Regression for the reward-worker OverflowError ("cannot convert float
        # infinity to integer"): a stored answer that overflows a float
        # ("1e999") decodes to inf, which the grid parser must decline instead
        # of aborting the whole rollout.
        gt = json.dumps({"answer": "[[1e999, 2]]", "task": "arc_agi"})
        res = compute_score("logic_synlogic", think_wrap("<answer>[[1, 2]]</answer>"), gt)
        assert res == {"score": -0.02}  # flat wrong band

    def test_reasoning_gym_verifier_only_on_string_miss(self, monkeypatch):
        import compute_score as cs

        calls = []

        def _fake(prediction, answer, task, seed):
            calls.append((prediction, answer, task, seed))
            return True

        monkeypatch.setattr(cs, "verify_reasoning_gym", _fake)
        gt = json.dumps({"answer": "42", "task": "countdown"})
        extra_info = {"seed": 7, "task_id": "rgym-countdown-7"}

        # A string match is authoritative: the library verifier must not run.
        assert compute_score("logic_reasoning_gym", think_wrap("<answer>42</answer>"), gt)["score"] == 1.0
        assert calls == []

        # Only a string miss asks the library, and a True verdict lifts the score.
        got = compute_score("logic_reasoning_gym", think_wrap("<answer>6*7</answer>"), gt, extra_info=extra_info)
        assert got == {"score": 1.0}
        assert calls == [("6*7", "42", "countdown", 7)]

        # Other logic sources never consult it.
        got = compute_score("logic_synlogic", think_wrap("<answer>6*7</answer>"), gt, extra_info=extra_info)
        assert got == {"score": -0.02}
        assert len(calls) == 1

    def test_reasoning_gym_verifier_without_seed_is_noop(self):
        # Real bridge, no extra_info: no seed -> it declines and string compare stands.
        gt = json.dumps({"answer": "42", "task": "countdown"})
        response = think_wrap("<answer>6*7</answer>")
        assert compute_score("logic_reasoning_gym", response, gt)["score"] == -0.02
        assert compute_score("logic_reasoning_gym", response, gt, extra_info={})["score"] == -0.02

    def test_unknown_source_raises(self):
        with pytest.raises(NotImplementedError):
            compute_score("openai/gsm8k", think_wrap("x"), "y")

    def test_stem_routes_to_math(self):
        # Only runs when math-verify is installed; otherwise the fallback
        # math_dapo path is exercised — either way the contract must hold.
        res = compute_score("stem_drsci", think_wrap("The final answer is: $\\boxed{105}$"), "105")
        assert isinstance(res, dict) and set(res) == {"score"}
        assert res["score"] in (-0.02, 0.0, 1.0)  # -0.02 when the verifier backend is unavailable

    def test_math_route(self):
        res = compute_score("math_bigmath", think_wrap("The answer is $\\boxed{7}$."), "7")
        assert isinstance(res["score"], float)

    def test_math_verify_failure_falls_back_to_math_dapo(self, monkeypatch):
        # math_verify shares one process pool; a wedged or broken pool used to
        # zero every later math/stem sample. The rule matcher must take over.
        from verl.utils.reward_score import math_verify

        def boom(*args, **kwargs):
            raise RuntimeError("process pool is not usable anymore")

        monkeypatch.setattr(math_verify, "compute_score", boom)
        res = compute_score("stem_drsci", think_wrap("The final answer is: $\\boxed{105}$"), "105")
        assert res["score"] == 1.0

    def test_math_rounded_decimal_ground_truth(self):
        # DAPO-Math-17k stores some answers as k-digit rounded decimals ("0.333"
        # for 1/3); the exact answer must not be scored 0.
        pytest.importorskip("verl.utils.reward_score.math_verify")
        res = compute_score(
            "math_dapo",
            think_wrap("The final answer is: $\\boxed{\\dfrac{1}{3}}$"),
            "Therefore, the final answer is: $\\boxed{0.333}$.",
        )
        assert res["score"] == 1.0

    def test_math_rounded_decimal_gt_rejects_out_of_bucket(self):
        # The rounding bucket is half a unit of the gt's last digit: 0.334 is
        # not "0.333 rounded to 3 places".
        pytest.importorskip("verl.utils.reward_score.math_verify")
        res = compute_score("math_dapo", think_wrap("The answer is $\\boxed{0.334}$"), "0.333")
        assert res["score"] == -0.02  # flat wrong band

    def test_math_integer_ground_truth_not_loosened(self):
        # An integer gt is exact, not "rounded to units": 3.4 must not match 3.
        pytest.importorskip("verl.utils.reward_score.math_verify")
        res = compute_score("math_bigmath", think_wrap("The answer is $\\boxed{3.4}$"), "3")
        assert res["score"] == -0.02  # flat wrong band

    def test_math_inequality_chain_plain_text_gt(self):
        # Big-Math stores plain-text names ("y2 < y1 < y3"); math_verify parses
        # "y2" as y*2, so the subscripted correct answer could never match.
        pytest.importorskip("verl.utils.reward_score.math_verify")
        res = compute_score(
            "math_bigmath", think_wrap("The answer is $\\boxed{y_2 < y_1 < y_3}$."), "y2 < y1 < y3"
        )
        assert res["score"] == 1.0

    def test_math_general_formula_gt_with_substituted_condition(self):
        # Prompt said C equals T; the gt keeps the general formulas.
        pytest.importorskip("verl.utils.reward_score.math_verify")
        res = compute_score(
            "math_dapo",
            think_wrap("With buffering $\\boxed{T}$, without $\\boxed{2T}$. The final answer is: $\\boxed{T}$ and $\\boxed{2T}$."),
            "With buffering: $\\max(C, T)$ Without buffering: $C + T$",
        )
        assert res["score"] == pytest.approx(0.7)  # 4 response boxes -> 3 extra x 0.1 multi-box charge

    def test_math_unevaluated_percent_gt(self):
        # The gt keeps the unevaluated formula; the model evaluated it.
        pytest.importorskip("verl.utils.reward_score.math_verify")
        res = compute_score(
            "math_bigmath", think_wrap("The final price is $\\boxed{0.81a}$ yuan."), "a(1 - 10\\%)^2"
        )
        assert res["score"] == 1.0

    def test_math_percent_gt_coarser_prediction(self):
        # The true rate is 6.5353%; the gt keeps 3 places, the model wrote the
        # same value correctly rounded to 2 places (and restated the box).
        pytest.importorskip("verl.utils.reward_score.math_verify")
        res = compute_score(
            "math_bigmath",
            think_wrap(
                "Thus $r \\approx 6.5368\\%$. Rounded: $\\boxed{6.54\\%}$\n"
                "**Final Answer:** $$\\boxed{6.54\\%}$$"
            ),
            "6.535%",
        )
        assert res["score"] == pytest.approx(0.9)  # 2 response boxes -> 1 extra x 0.1 multi-box charge

    def test_math_percent_gt_rejects_outside_bucket(self):
        # 6.52% is not 6.535% at any common precision.
        pytest.importorskip("verl.utils.reward_score.math_verify")
        res = compute_score("math_bigmath", think_wrap("The answer is $\\boxed{6.52\\%}$"), "6.535%")
        assert res["score"] == -0.02  # flat wrong band

    def test_math_labeled_list_truncated_gt(self):
        # Textbook gt stores TRUNCATED decimals (9500/30500 = 0.311475... is
        # stored as 0.3114); the model's values are the correct roundings.
        pytest.importorskip("verl.utils.reward_score.math_verify")
        gt = "Adobe Systems Stock: 0.3114, Dow Chemical Stock: 0.3442, Office Depot Stock: 0.3442"
        res = compute_score(
            "math_bigmath",
            think_wrap(
                "Adobe: $\\boxed{0.3115}$, Dow: $\\boxed{0.3443}$, Office Depot: $\\boxed{0.3443}$"
            ),
            gt,
        )
        assert res["score"] == -0.02  # last-response-box contract keeps one box for a multi-value gt

    def test_math_labeled_list_rejects_wrong_value(self):
        # 0.3440 differs from the gt's 0.3442 by more than rounding/truncation.
        pytest.importorskip("verl.utils.reward_score.math_verify")
        gt = "Adobe Systems Stock: 0.3114, Dow Chemical Stock: 0.3442, Office Depot Stock: 0.3442"
        res = compute_score(
            "math_bigmath",
            think_wrap("$\\boxed{0.3115}$, $\\boxed{0.3443}$, $\\boxed{0.3440}$"),
            gt,
        )
        assert res["score"] == -0.02  # flat wrong band

    def test_math_labeled_list_rejects_count_mismatch(self):
        # A multi-value gt needs every value, in order.
        pytest.importorskip("verl.utils.reward_score.math_verify")
        gt = "Adobe Systems Stock: 0.3114, Dow Chemical Stock: 0.3442, Office Depot Stock: 0.3442"
        res = compute_score("math_bigmath", think_wrap("$\\boxed{0.3115}$"), gt)
        assert res["score"] == -0.02  # flat wrong band

    def test_missing_math_verify_package_falls_back_to_math_dapo(self, monkeypatch):
        # verl's math_verify wrapper catches the package ImportError internally
        # and returns 0.0, so a plain import probe is the only way to reach the
        # fallback.  requirements-npu.txt omits math_verify, which made every
        # math/stem row (and all of stage-4 hard math) a silent zero.
        import sys
        import types

        import compute_score as reward

        calls = []

        def fake_compute_score(solution_str, ground_truth, strict_box_verify=False):
            calls.append(strict_box_verify)
            return {"acc": True}

        package = types.ModuleType("verl")
        package.__path__ = []
        utils = types.ModuleType("verl.utils")
        utils.__path__ = []
        scores = types.ModuleType("verl.utils.reward_score")
        scores.__path__ = []
        scores.math_dapo = types.SimpleNamespace(compute_score=fake_compute_score)
        monkeypatch.setitem(sys.modules, "verl", package)
        monkeypatch.setitem(sys.modules, "verl.utils", utils)
        monkeypatch.setitem(sys.modules, "verl.utils.reward_score", scores)
        monkeypatch.setattr(reward, "_MATH_VERIFY_AVAILABLE", False)
        monkeypatch.setattr(reward, "_MATH_VERIFY_WARNED", True)

        res = compute_score("math_bigmath", think_wrap("The answer is $\\boxed{7}$."), "7")
        assert res["score"] == 1.0
        assert calls and calls[0] is True

    def test_missing_math_verify_warns_only_once(self, monkeypatch):
        import logging

        import compute_score as reward

        records = []
        handler = logging.Handler()
        handler.emit = lambda record: records.append(record.getMessage())
        monkeypatch.setattr(reward, "_MATH_VERIFY_WARNED", False)
        monkeypatch.setattr(reward.logger, "handlers", [handler])
        monkeypatch.setattr(reward.logger, "propagate", False)
        for _ in range(3):
            reward._warn_math_verify_missing()
        assert len([m for m in records if "math_verify package is not installed" in m]) == 1


class TestNormalizedTextMatch:
    """Helper-level checks for the literal last resort (no math_verify needed)."""

    def test_inequality_chain_subscript_vs_plain(self):
        assert _normalized_text_match(think_wrap("\\boxed{y_2 < y_1 < y_3}"), "y2 < y1 < y3")
        assert _normalized_text_match(think_wrap("\\boxed{y_{2} < y_{1} < y_{3}}"), "y2 < y1 < y3")

    def test_wrong_order_still_rejected(self):
        assert not _normalized_text_match(think_wrap("\\boxed{y_1 < y_2 < y_3}"), "y2 < y1 < y3")

    def test_powers_not_collapsed_into_names(self):
        # "^" survives normalisation: x^2 must not collapse into the name x2.
        assert not _normalized_text_match(think_wrap("\\boxed{x^2}"), "x2")

    def test_le_not_mangled_by_left(self):
        assert _normalized_text_match(think_wrap("\\boxed{x \\le 3}"), "x <= 3")
        assert _normalized_text_match(think_wrap("\\boxed{\\left(x + 1\\right)}"), "(x+1)")

    def test_no_boxed_no_match(self):
        assert not _normalized_text_match(think_wrap("the answer is y2 < y1 < y3"), "y2 < y1 < y3")

    def test_text_wrapper_unwrapped(self):
        # stem rows answer fill-in-the-blank prompts with \text{...}; the
        # command name must not become part of the compared text.
        assert _normalized_text_match(think_wrap("\\boxed{\\text{negative number}}"), "negative number")
        assert _normalized_text_match(think_wrap("\\boxed{\\mathrm{negative\\ number}}"), "negative number")

    def test_text_wrapper_wrong_content_rejected(self):
        assert not _normalized_text_match(think_wrap("\\boxed{\\text{positive number}}"), "negative number")


class TestNumericLiteralMatch:
    """Stage-4 hard-math (D34): exact rational comparison of AIME-style answers.

    These run without math_verify on purpose: the whole point of the matcher is
    that a plain integer/fraction ground truth should not depend on the symbolic
    parser at all.
    """

    def test_aime_leading_zeros(self):
        # AIME answers are three-digit; the model often boxes 042 for 42.
        assert _numeric_literal_match(think_wrap("\\boxed{042}"), "42")
        assert _numeric_literal_match(think_wrap("\\boxed{007}"), "7")

    def test_thousands_separators(self):
        assert _numeric_literal_match(think_wrap("\\boxed{1,234}"), "1234")
        assert _numeric_literal_match(think_wrap("\\boxed{1234}"), "1,234")

    def test_fraction_spellings(self):
        assert _numeric_literal_match(think_wrap("\\boxed{\\dfrac{1}{2}}"), "1/2")
        assert _numeric_literal_match(think_wrap("\\boxed{\\frac{1}{2}}"), "0.5")
        assert _numeric_literal_match(think_wrap("\\boxed{0.5}"), "1/2")
        assert _numeric_literal_match(think_wrap("\\boxed{-\\frac{3}{4}}"), "-3/4")
        assert _numeric_literal_match(think_wrap("\\boxed{\\frac{-3}{4}}"), "-0.75")

    def test_decimal_trailing_zero(self):
        assert _numeric_literal_match(think_wrap("\\boxed{0042.0}"), "42")

    def test_wrong_value_rejected(self):
        assert not _numeric_literal_match(think_wrap("\\boxed{28}"), "29")
        assert not _numeric_literal_match(think_wrap("\\boxed{1234}"), "1,235")

    def test_rounded_decimal_is_not_exact(self):
        # 0.333 is a rounded 1/3, not an exact rational match; that class is
        # _rounded_decimal_match's job and must stay separate.
        assert not _numeric_literal_match(think_wrap("\\boxed{0.333}"), "1/3")

    def test_percent_unit_is_not_dropped(self):
        assert _numeric_literal_match(think_wrap("\\boxed{42\\%}"), "42\\%")
        assert not _numeric_literal_match(think_wrap("\\boxed{42\\%}"), "42")

    def test_symbolic_answer_falls_through(self):
        # Not a "simple" answer: the helper must decline, not crash, so the
        # symbolic last resorts keep their say.
        assert not _numeric_literal_match(think_wrap("\\boxed{\\frac{\\sqrt{2}}{2}}"), "\\frac{\\sqrt{2}}{2}")
        assert not _numeric_literal_match(think_wrap("\\boxed{2\\pi}"), "2\\pi")

    def test_no_boxed_no_match(self):
        assert not _numeric_literal_match(think_wrap("the answer is 42"), "42")

    def test_last_resort_uses_it_first(self):
        assert _math_last_resort(think_wrap("\\boxed{042}"), "42")


class TestConditionalMatch:
    """Helper-level checks for the symbol-identification last resort."""

    GT = "With buffering: $\\max(C, T)$ Without buffering: $C + T$"

    def test_substituted_condition_matches_general_formula(self):
        pytest.importorskip("math_verify")
        resp = think_wrap(
            "With buffering $\\boxed{T}$, without $\\boxed{2T}$. "
            "The final answer is: $\\boxed{T}$ and $\\boxed{2T}$."
        )
        assert _conditional_match(resp, self.GT)

    def test_wrong_substituted_values_rejected(self):
        pytest.importorskip("math_verify")
        resp = think_wrap("The final answer is: $\\boxed{T}$ and $\\boxed{3T}$.")
        assert not _conditional_match(resp, self.GT)

    def test_identity_map_not_used(self):
        # Identical formulas are the strict verifiers' territory, not ours.
        pytest.importorskip("math_verify")
        assert not _conditional_match(think_wrap("The final answer is: $\\boxed{C + T}$."), "$C + T$")

    def test_no_free_symbols_no_match(self):
        pytest.importorskip("math_verify")
        assert not _conditional_match(think_wrap("The final answer is: $\\boxed{42}$."), "42")

    def test_prose_ground_truth_no_match(self):
        pytest.importorskip("math_verify")
        resp = think_wrap("The final answer is: $\\boxed{T}$ and $\\boxed{2T}$.")
        assert not _conditional_match(resp, "yes, it is possible")

    def test_non_real_relational_subs_no_crash(self):
        # Regression (production TypeError): math_verify holds ``m < I*I*I``
        # unevaluated; rebuilding the relational under a symbol mapping makes
        # it non-real and raises -- that mapping must count as no match.
        pytest.importorskip("math_verify")
        resp = think_wrap("The answer is $\\boxed{n}$.")
        assert not _conditional_match(resp, "$m < I \\cdot I \\cdot I$")
        assert not _conditional_match(resp, "$m < 2I$")
        assert not _math_last_resort(resp, "$m < I \\cdot I \\cdot I$")

    def test_collapsed_and_subs_no_crash(self):
        # Regression (production AttributeError): under ``m->n`` the chained
        # equality Eq(m,n)&Eq(n,1) collapses to a bare Equality, and
        # latex2sympy2_extended's And.__new__ fails on it -- no match then.
        pytest.importorskip("math_verify")
        resp = think_wrap("The answer is $\\boxed{k}$.")
        assert not _conditional_match(resp, "$m = n = 1$")
        assert not _math_last_resort(resp, "$m = n = 1$")

    def test_single_letter_mcq_gt_not_relabelled(self):
        # Regression: a bare-symbol ground truth made every A-E MCQ row a free
        # 1.0 -- sigma={A: C} "matched" a wrong C against an A gold.  (Correct
        # letters are the strict verifiers' territory, not this fallback's.)
        pytest.importorskip("math_verify")
        assert not _conditional_match(think_wrap("The answer is $\\boxed{C}$."), "A")
        assert not _conditional_match(think_wrap("The answer is $\\boxed{d}$."), "C")
        assert not _conditional_match(think_wrap("The answer is $\\boxed{\\text{A}}$."), "B")
        assert not _math_last_resort(think_wrap("The answer is $\\boxed{C}$."), "A")

    def test_long_text_token_mcq_gt_not_relabelled(self):
        # A lone \text{...} token parses as one symbol; it must not be
        # identified with a single-letter gold either.
        pytest.importorskip("math_verify")
        resp = think_wrap("The answer is $\\boxed{\\text{Recommend statin therapy}}$.")
        assert not _conditional_match(resp, "D")
        assert not _math_last_resort(resp, "D")


class TestEvaluatedGtMatch:
    """Helper-level checks for the sample-point numeric equivalence last resort."""

    GT = "a(1 - 10\\%)^2"

    def test_evaluated_form_matches_unevaluated_gt(self):
        pytest.importorskip("math_verify")
        resp = think_wrap("The final price is $\\boxed{0.81a}$.")
        assert _evaluated_gt_match(resp, self.GT)

    def test_wrong_value_rejected(self):
        pytest.importorskip("math_verify")
        assert not _evaluated_gt_match(think_wrap("The answer is $\\boxed{0.82a}$."), self.GT)

    def test_wrong_structure_rejected(self):
        pytest.importorskip("math_verify")
        # One discount instead of two: 0.9a differs from 0.81a at every point.
        assert not _evaluated_gt_match(think_wrap("The answer is $\\boxed{0.9a}$."), self.GT)

    def test_symbol_free_numeric_pair(self):
        pytest.importorskip("math_verify")
        assert _evaluated_gt_match(think_wrap("The answer is $\\boxed{0.75}$."), "\\frac{3}{4}")

    def test_inequality_chain_not_in_scope(self):
        pytest.importorskip("math_verify")
        # Relations are excluded here; they belong to _normalized_text_match.
        assert not _evaluated_gt_match(think_wrap("\\boxed{y_2 < y_1 < y_3}"), "y2 < y1 < y3")

    def test_chained_relation_pred_not_crashing_relabel(self):
        pytest.importorskip("math_verify")
        # Production crash (reward worker died, not a mismatch): a chained
        # equality parses as a patched latex2sympy2_extended ``And``; the
        # position-aligned relabel ``x -> y`` turned ``Eq(x, y)`` into the
        # trivially-true ``Eq(y, y)``, sympy collapsed the ``And`` to the bare
        # ``Eq(y, 1)``, and the patch's ``_unsorted_args`` assignment blew up
        # on the relation's ``__slots__``.  _numerisable must drop
        # Boolean-valued expressions before _equiv's subs ever runs.
        assert not _evaluated_gt_match(
            think_wrap("The answer is $\\boxed{x = y = 1}$."), "y + z"
        )
        assert not _evaluated_gt_match(
            think_wrap("The answer is $\\boxed{0 < x < 1}$."), "x + y"
        )
        # Same crash class via a chained inequality over two variables.
        assert not _evaluated_gt_match(
            think_wrap("The answer is $\\boxed{0 < x < y}$."), "y + z"
        )

    def test_unevaluated_sum_excluded_before_evalf(self):
        pytest.importorskip("math_verify")
        # Production SIGSEGV: the Big-Math mixture log-likelihood ground truth
        # carries an unevaluated nested Sum; sympy's evalf on it recurses via
        # euler_maclaurin until the reward worker thread's C stack overflows.
        # _numerisable must drop Sum/Product/Integral expressions so this
        # returns False instead of crashing the worker (accepted false
        # negative, per the out-of-scope nested-index-sum decision).
        gt = "\\sum_{i=1}^{n} \\log\\left(\\sum_{k=1}^{2} w_k p(x_i)\\right)"
        assert not _evaluated_gt_match(think_wrap("\\boxed{\\sum_{k=1}^{2} w_k p(x_1)}"), gt)
        # The closed form of a sum must NOT match the unevaluated-sum gt here.
        assert not _evaluated_gt_match(
            think_wrap("\\boxed{\\frac{n(n+1)(2n+1)}{6}}"), "\\sum_{k=1}^{n} k^2"
        )


class TestSafeFloatExpr:
    """Guard against unbounded sympy evalf in the reward worker threads.

    Production regression: ``\\boxed{\\left(10^{10^{10}}\\right)^{10^{10^{10}}}}``
    parses to a Pow tower whose exponents are themselves unevaluated ``Pow``
    nodes, and ``float()`` on it never returns -- the stage-4 difficulty gate
    stalled for 14.5 h on one such completion.  Rewards run in a worker-thread
    pool where math_verify's signal-based parse timeout cannot fire, so the
    conversion itself has to refuse the expression.
    """

    def test_unevaluated_pow_exponent_refused(self):
        import sympy

        tower = sympy.Pow(
            sympy.Pow(10, 10**10, evaluate=False),
            sympy.Pow(10, 10, evaluate=False),
            evaluate=False,
        )
        assert _safe_float_expr(tower) is None
        assert _safe_float_expr(sympy.Pow(10, 10**10, evaluate=False)) is None

    def test_boxed_pow_tower_refused_without_hanging(self):
        pytest.importorskip("math_verify")
        resp = think_wrap("The answer is $\\boxed{\\left(10^{10^{10}}\\right)^{10^{10^{10}}}}$.")
        assert _math_pred_values(resp) == []

    def test_plain_numbers_still_convert(self):
        import sympy

        assert _safe_float_expr("0.25") == 0.25
        assert _safe_float_expr(sympy.Rational(1, 3)) == pytest.approx(1 / 3)
        assert _safe_float_expr(sympy.sqrt(2)) == pytest.approx(2**0.5)
        assert _safe_float_expr(sympy.Pow(2, 10)) == 1024.0


class TestGtSegmentMatch:
    """Helper-level checks for the prose-ground-truth segment retry.

    Production regression: the Big-Math ground truth stores a full prose
    sentence whose LAST ``$...$`` segment is decoration (``where $W$ is the
    Lambert W-function``).  verl's wrapper wraps the whole sentence in
    ``\boxed{...}`` and math_verify extracts rightmost-first, so the gold
    parsed as the bare symbol ``W`` and the correct ``W(bc/a)/b`` scored 0.
    """

    GT = (
        "The solution to the equation $ax \\exp(bx)=c$ is given by "
        "$x = \\frac{1}{b}W\\left(\\frac{bc}{a}\\right)$, where $W$ is the Lambert W-function."
    )

    def test_answer_segment_recovered(self):
        pytest.importorskip("math_verify")
        resp = think_wrap("The final answer is: $\\boxed{\\dfrac{W\\left( \\dfrac{bc}{a} \\right)}{b}}$.")
        assert _gt_segment_match(resp, self.GT)
        assert _math_last_resort(resp, self.GT)

    def test_equation_form_answer_recovered(self):
        pytest.importorskip("math_verify")
        resp = think_wrap("The final answer is: $\\boxed{x = \\frac{1}{b}W\\left(\\frac{bc}{a}\\right)}$.")
        assert _gt_segment_match(resp, self.GT)

    def test_wrong_answer_rejected(self):
        pytest.importorskip("math_verify")
        # Swapped arguments: W(ac/b)/b is NOT equivalent to W(bc/a)/b.
        resp = think_wrap("The final answer is: $\\boxed{\\dfrac{W\\left( \\dfrac{ac}{b} \\right)}{b}}$.")
        assert not _gt_segment_match(resp, self.GT)
        assert not _math_last_resort(resp, self.GT)

    def test_given_quantity_segment_not_credited(self):
        """Regression: every segment used to be creditable, so boxing a given
        quantity from the problem prose (``$5$ apples``) scored 1.0."""
        pytest.importorskip("math_verify")
        gt = "There are $5$ apples and $3$ pears, so the answer is $8$."
        assert not _gt_segment_match(think_wrap("The answer is $\\boxed{5}$."), gt)
        assert not _gt_segment_match(think_wrap("The answer is $\\boxed{3}$."), gt)
        assert _gt_segment_match(think_wrap("The answer is $\\boxed{8}$."), gt)

    def test_decoration_symbol_segment_not_credited(self):
        pytest.importorskip("math_verify")
        # The trailing ``$W$`` is decoration, not an answer candidate.
        assert not _gt_segment_match(think_wrap("The answer is $\\boxed{W}$."), self.GT)

    def test_single_segment_gt_out_of_scope(self):
        pytest.importorskip("math_verify")
        # One-segment prose gts are the strict verifier's territory.
        assert not _gt_segment_match(think_wrap("The answer is $\\boxed{5}$."), "The answer is $5$.")
        assert not _gt_segment_match(think_wrap("The answer is $\\boxed{5}$."), "5")

    def test_no_response_no_match(self):
        pytest.importorskip("math_verify")
        assert not _gt_segment_match("", self.GT)


class TestOrBranchMatch:
    """Helper-level checks for the "X or Y" multi-solution last resort.

    Production regression: a multi-solution ground truth parses into a
    ``FiniteSet`` and the strict verifier demands the WHOLE set, so a response
    boxing one correct branch (``4`` for ``-12 \text{ or } 4``) scored 0.
    """

    def test_single_numeric_branch_credited(self):
        pytest.importorskip("math_verify")
        resp = think_wrap("The answer is $\\boxed{4}$.")
        assert _or_branch_match(resp, r"-12 \text{ or } 4")
        assert _math_last_resort(resp, r"-12 \text{ or } 4")

    def test_single_coordinate_branch_credited(self):
        pytest.importorskip("math_verify")
        resp = think_wrap("The answer is $\\boxed{(-5, 2)}$.")
        assert _or_branch_match(resp, r"(3,2) \text{ or } (-5,2)")

    def test_wrong_branch_rejected(self):
        pytest.importorskip("math_verify")
        resp = think_wrap("The answer is $\\boxed{5}$.")
        assert not _or_branch_match(resp, r"-12 \text{ or } 4")
        assert not _math_last_resort(resp, r"-12 \text{ or } 4")

    def test_comma_list_not_treated_as_or(self):
        # A comma ground truth usually requires BOTH values; without an
        # explicit "or" marker one member must not be credited.
        pytest.importorskip("math_verify")
        assert not _or_branch_match(think_wrap("The answer is $\\boxed{1}$."), "1, 2")

    def test_prose_or_without_branch_set_rejected(self):
        pytest.importorskip("math_verify")
        assert not _or_branch_match(think_wrap("The answer is $\\boxed{4}$."), "4 or more")


class TestLabeledDecimalMatch:
    """Helper-level checks for the labelled/percent decimal last resort."""

    GT_LIST = "Adobe Systems Stock: 0.3114, Dow Chemical Stock: 0.3442, Office Depot Stock: 0.3442"

    def test_coarser_prediction_consistent_with_gt(self):
        # 6.535% correctly rounds to 6.54% at the prediction's precision.
        assert _labeled_decimal_match(think_wrap("The answer is $\\boxed{6.54\\%}$."), "6.535%")

    def test_coarser_prediction_boundary_artifact_rejected(self):
        # Regression: 6.53%'s wide bucket clipped the gt interval's edge and
        # scored 1.0, but every value writable as 6.535% rounds to 6.54%,
        # never to 6.53% -- the overlap was a boundary artifact.
        assert not _labeled_decimal_match(think_wrap("The answer is $\\boxed{6.53\\%}$."), "6.535%")

    def test_truncated_labelled_list_still_credited(self):
        # Same-precision predictions: the trunc-aware interval alone decides.
        resp = think_wrap("$\\boxed{0.3115}$, $\\boxed{0.3443}$, $\\boxed{0.3443}$")
        assert _labeled_decimal_match(resp, self.GT_LIST)

    def test_coarser_list_predictions_consistent(self):
        resp = think_wrap("$\\boxed{0.31}$, $\\boxed{0.34}$, $\\boxed{0.34}$")
        assert _labeled_decimal_match(resp, self.GT_LIST)

    def test_coarser_list_prediction_inconsistent_rejected(self):
        # 0.3442 rounds to 0.34, not 0.35, at the prediction's precision.
        resp = think_wrap("$\\boxed{0.31}$, $\\boxed{0.34}$, $\\boxed{0.35}$")
        assert not _labeled_decimal_match(resp, self.GT_LIST)

    def test_trailing_comma_integer_gt(self):
        assert _labeled_decimal_match(think_wrap("The answer is $\\boxed{54}$."), "54,")


class TestMatrixAnswerNoCrash:
    """Regression: a parsed matrix answer is an unhashable MutableDenseMatrix
    and crashed the last-resort dedup (``dict.fromkeys``) in production."""

    RESP = "The answer is $\\boxed{\\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}}$."

    def test_dedupe_keep_order_unhashable(self):
        sp = pytest.importorskip("sympy")
        m = sp.Matrix([[1, 2], [3, 4]])
        assert _dedupe_keep_order([m, m, sp.Integer(5), sp.Integer(5)]) == [m, sp.Integer(5)]

    def test_conditional_match_matrix_no_crash(self):
        pytest.importorskip("math_verify")
        assert not _conditional_match(think_wrap(self.RESP), "$C + T$")

    def test_evaluated_gt_match_matrix_no_crash(self):
        pytest.importorskip("math_verify")
        assert not _evaluated_gt_match(think_wrap(self.RESP), "\\frac{3}{4}")

    def test_math_last_resort_matrix_no_crash(self):
        pytest.importorskip("math_verify")
        assert not _math_last_resort(think_wrap(self.RESP), "2.5")


class TestExtractFinalResponse:
    """The response-body extractor must also serve think-block-free input.

    The hallucination dispatcher's ``math_match`` synthesizes a bare
    ``\\boxed{...}`` string (no think tags) and hands it to ``_math_score``;
    returning "" for that shape silently disabled every response-parsing last
    resort (``_gt_segment_match`` / ``_or_branch_match`` /
    ``_conditional_match`` / ``_evaluated_gt_match``) on that path.
    """

    def test_think_block_returns_body(self):
        assert _extract_final_response(think_wrap("The answer is $\\boxed{4}$.")) == "The answer is $\\boxed{4}$."

    def test_no_think_block_returns_whole_string(self):
        assert _extract_final_response("\\boxed{4}") == "\\boxed{4}"
        assert _extract_final_response("  \\boxed{4}  ") == "\\boxed{4}"

    def test_bare_boxed_reaches_response_parsing_last_resorts(self):
        # End-to-end on the hallucination input shape: the "X or Y" branch
        # matcher must see the boxed answer, not an empty response.
        pytest.importorskip("math_verify")
        assert _math_last_resort("\\boxed{4}", r"-12 \text{ or } 4")


def _loop(k: int) -> str:
    # k copies of an 8-word block separated by a unique token, so exactly the
    # block's 4 internal word 5-grams repeat (each k times); k > 15 is a death
    # loop with 4 * (k - 15) excess occurrences in total.
    return " ".join(f"a b c d e f g h s{i}" for i in range(k))


class TestRepetitionPenalty:
    def test_threshold_is_free(self):
        # 15 occurrences of one n-gram is NOT over the threshold (short text,
        # so the length-scaled term is inactive and the floor of 15 applies).
        assert _repetition_penalty(_loop(15)) == 0.0

    def test_step_per_ten_excess_occurrences(self):
        # A single looped n-gram: n words of "x" give one 5-gram seen n-4
        # times, so the excess over 15 is n-19.  All below the ratio term
        # kicks in (total ngrams < 750), so the floor of 15 governs, and every
        # full 10 excess occurrences cost 0.1.
        assert _repetition_penalty(" ".join(["x"] * 28)) == 0.0  # 9 excess: no full step yet
        assert _repetition_penalty(" ".join(["x"] * 29)) == pytest.approx(0.1)
        assert _repetition_penalty(" ".join(["x"] * 39)) == pytest.approx(0.2)
        assert _repetition_penalty(" ".join(["x"] * 169)) == pytest.approx(1.5)

    def test_multiple_looped_ngrams_stack(self):
        # _loop(18) loops 4 distinct 5-grams 3 times each past the threshold
        # (12 excess -> 0.1); _loop(28) gives 4 * 13 = 52 excess -> 0.5.
        assert _repetition_penalty(_loop(18)) == pytest.approx(0.1)
        assert _repetition_penalty(_loop(28)) == pytest.approx(0.5)

    def test_short_or_clean_text_free(self):
        assert _repetition_penalty("too short") == 0.0
        assert _repetition_penalty(" ".join(f"tok{i}" for i in range(500))) == 0.0

    def test_long_legitimate_discourse_free(self):
        # The mis-scored class this penalty used to produce: a 16k-token CoT
        # (~11k words) where connective reasoning phrases recur 20-40 times.
        # The flat threshold of 15 charged every occurrence past 15; the
        # length-scaled threshold (11000ish // 50 = 220ish) must not.
        filler = " ".join(f"w{i}" for i in range(11_000))
        for phrase in ("if the first person is telling the truth then", "let me check what the next step should be"):
            words = filler.split()
            for pos in range(0, len(words) - 8, 275):  # ~40 non-overlapping insertions
                words[pos : pos + 8] = phrase.split()
            assert _repetition_penalty(" ".join(words)) == 0.0

    def test_long_death_loop_still_penalised(self):
        # A real death loop dominates the text -- exactly what the ratio term
        # encodes.  300 copies of an 8-word block appended to 10k filler words
        # (12,700 words total -> 12,696 ngrams -> threshold 253): each of the
        # block's 4 internal 5-grams is seen 300 times, 47 past the threshold,
        # so the penalty fires at a length where the old flat threshold of 15
        # would have charged 285 phantom excesses per gram.
        filler = " ".join(f"f{i}" for i in range(10_000))
        loop = " ".join(f"a b c d e f g h s{i}" for i in range(300))
        text = filler + " " + loop
        total = len(text.split()) - 4
        threshold = max(_REP_MIN_COUNT, total // 50)
        assert threshold == 253
        assert _repetition_penalty(text) == pytest.approx(0.1 * (4 * (300 - threshold) // 10))

    def test_correct_but_degenerate_scores_below_one(self):
        # Space-padded so the think tags don't merge into the edge grams.
        gt = json.dumps({"answer": "6", "task": "maze"})
        res = compute_score("logic_reasoning_gym", think_wrap("6", think=f" {_loop(28)} "), gt)
        assert res["score"] == pytest.approx(0.5)

    def test_heavy_repetition_hits_floor(self):
        # A positive score can no longer be pushed below the correct-band floor (_CORRECT_FLOOR),
        # so a correct answer buried in a death loop still outranks any non-correct row.
        gt = json.dumps({"answer": "6", "task": "maze"})
        res = compute_score("logic_reasoning_gym", think_wrap("6", think=f" {_loop(65)} "), gt)
        assert res["score"] == pytest.approx(0.5)

    def test_wrong_and_degenerate_also_floored(self):
        # Non-correct rows live on the flat wrong band (-0.02), regardless of loop shape.
        gt = json.dumps({"answer": "6", "task": "maze"})
        res = compute_score("logic_reasoning_gym", think_wrap("7", think=f" {_loop(40)} "), gt)
        assert res["score"] == pytest.approx(-0.02)

    def test_repeated_answer_block_like_reported_case(self):
        # The reported dump: a correct <answer> fence pasted over and over.
        # D34 keeps it above a clean wrong answer via _LOOP_POS_FLOOR.
        seq = "7 2 2 6 7 4 4 3 7 5 5 8 9 2 6 0 0 2 6 6 7 4 4 9 7 5 7 3 0 4"
        gt = json.dumps({"answer": seq, "task": "maze"})
        response = "\n".join(["```", f"<answer>{seq}</answer>", "```"] * 30)
        res = compute_score("logic_reasoning_gym", think_wrap(response), gt)
        assert res["score"] == pytest.approx(0.5)

    def test_fifteen_copies_still_free(self):
        # 15 copies loop every block-internal 5-gram exactly 15 times: the
        # threshold is only crossed by the 16th occurrence.  (The seq uses
        # distinct tokens so no 5-gram already repeats inside one copy.)
        seq = " ".join(str(i) for i in range(30))
        gt = json.dumps({"answer": seq, "task": "maze"})
        response = "\n".join(["```", f"<answer>{seq}</answer>", "```"] * 15)
        res = compute_score("logic_reasoning_gym", think_wrap(response), gt)
        assert res["score"] == 1.0

    def test_gram_repeating_inside_each_copy_counts_too(self):
        # The seq repeats "1 2 3 4 5" twice per copy, so already at 15 copies
        # that 5-gram is seen 30 times -> 15 excess -> -0.1.
        seq = "6 7 8 9 10 1 2 3 4 5 11 12 13 14 15 1 2 3 4 5 16 17 18 19 20"
        gt = json.dumps({"answer": seq, "task": "maze"})
        response = "\n".join(["```", f"<answer>{seq}</answer>", "```"] * 15)
        res = compute_score("logic_reasoning_gym", think_wrap(response), gt)
        assert res["score"] == pytest.approx(0.9)

    def test_clean_correct_answer_unaffected(self):
        gt = json.dumps({"answer": "6", "task": "maze"})
        assert compute_score("logic_reasoning_gym", think_wrap("6"), gt)["score"] == 1.0


class TestYesNoMatch:
    """Helper-level checks for the cross-language yes/no last resort."""

    def test_russian_feasible_vs_english_yes(self):
        assert _yes_no_match(think_wrap("\\boxed{Yes}"), "Выполнимо.")
        assert _yes_no_match(think_wrap("\\boxed{\\text{Yes}}"), "Выполнимо.")

    def test_opposite_polarity_still_rejected(self):
        # The reported sample: the model said No while the gt says "feasible".
        assert not _yes_no_match(think_wrap("\\boxed{No}"), "Выполнимо.")

    def test_russian_yes_no(self):
        assert _yes_no_match(think_wrap("\\boxed{\\text{Да}}"), "да")
        assert not _yes_no_match(think_wrap("\\boxed{\\text{Нет}}"), "да")

    def test_chinese_polarity(self):
        assert _yes_no_match(think_wrap("\\boxed{能}"), "可以")
        assert not _yes_no_match(think_wrap("\\boxed{不能}"), "可以")

    def test_non_polarity_strings_never_match(self):
        assert not _yes_no_match(think_wrap("\\boxed{42}"), "42")
        assert not _yes_no_match(think_wrap("\\boxed{yes}"), "4")
        assert not _yes_no_match(think_wrap("\\boxed{y_2 < y_1}"), "y2 < y1")


# ---------------------------------------------------------------------------
# format gate (Qwen3-4B thinking template)
# ---------------------------------------------------------------------------


class TestFormatOk:
    def test_compliant_passes(self):
        assert format_ok(think_wrap("the final answer"))

    def test_missing_think_block(self):
        assert not format_ok("the final answer is 42")

    def test_leading_whitespace_before_think(self):
        # The template starts assistant content immediately with <think>.
        assert not format_ok("\n<think>reasoning</think>\n\nanswer")

    def test_unterminated_think(self):
        assert not format_ok("<think>reasoning forever, truncated")

    def test_empty_think_is_no_thinking_shortcut(self):
        # "<think>\n\n</think>" is what the template inserts when
        # enable_thinking=False — not a thinking response.
        assert not format_ok("<think>\n\n</think>\n\nanswer")
        assert not format_ok("<think>  </think>\n\nanswer")

    def test_empty_response(self):
        assert not format_ok("<think>reasoning</think>")
        assert not format_ok("<think>reasoning</think>\n\n  ")

    def test_stray_think_tags_in_response(self):
        assert not format_ok("<think>reasoning</think>\n\nanswer </think> extra")
        assert not format_ok("<think>reasoning</think>\n\n<think>again</think> answer")

    def test_think_body_may_contain_anything_but_close_tag(self):
        assert format_ok("<think>2+2... wait, let me re-check.\nStill 4.</think>\n\n\\boxed{4}")


class TestFormatGate:
    def test_gate_zeroes_correct_answer_with_bad_format(self):
        # A correct boxed answer still lands on the flat wrong band when the think block is missing.
        res = compute_score("math_bigmath", "The answer is $\\boxed{7}$.", "7")
        assert res == {"score": -0.02}  # no think block at all -> wrong band

    def test_gate_zeroes_all_domains(self):
        for data_source, gt in (
            ("math_bigmath", "42"),
            ("stem_drsci", "42"),
            ("logic_synlogic", json.dumps({"answer": "42"})),
            ("code_deepcoder", json.dumps({"inputs": ["1\n"], "outputs": ["1\n"]})),
        ):
            res = compute_score(data_source, "no think block at all", gt)
            assert res == {"score": -0.02}, data_source

    def test_gate_passes_compliant_response_to_verifier(self):
        gt = json.dumps({"answer": "42", "task": "sudoku"})
        res = compute_score("logic_synlogic", think_wrap("<answer>42</answer>"), gt)
        assert res == {"score": 1.0}


class TestResponseThinkPenalty:
    """Response-segment thinking-leak penalty (2026-12-20)."""

    def test_clean_response_keeps_full_credit(self):
        pytest.importorskip("verl.utils.reward_score.math_verify")
        sol = think_wrap("```\n\\boxed{4}\n```", think="2+2=4.")
        assert compute_score("math_bigmath", sol, "4") == {"score": 1.0}

    def test_wait_in_response_is_penalised(self):
        pytest.importorskip("verl.utils.reward_score.math_verify")
        sol = think_wrap("```\n\\boxed{4}\n```\n\nWait No. \\boxed{4}", think="2+2=4.")
        assert compute_score("math_bigmath", sol, "4")["score"] == pytest.approx(0.7)

    def test_hmm_or_letme_in_response_is_penalised(self):
        pytest.importorskip("verl.utils.reward_score.math_verify")
        for resp in ("\\boxed{4}\n\nHmm, let me double-check. \\boxed{4}",
                     "\\boxed{4}\n\nLet me verify. \\boxed{4}"):
            sol = think_wrap(resp, think="2+2=4.")
            assert compute_score("math_bigmath", sol, "4")["score"] == pytest.approx(0.7)

    def test_benign_prose_not_penalised(self):
        pytest.importorskip("verl.utils.reward_score.math_verify")
        sol = think_wrap("\\boxed{4}\n\nSorry for the long solution.", think="2+2=4.")
        assert compute_score("math_bigmath", sol, "4")["score"] == pytest.approx(1.0)

    def test_code_fence_and_box_content_do_not_trigger(self):
        from compute_score import _response_has_thinking
        sol = think_wrap("```python\n# wait bar\nprint(1)\n```")
        assert _response_has_thinking(sol) is False
        assert _response_has_thinking(think_wrap("\\boxed{wait}")) is False

    def test_wrong_plus_leak_stays_zero(self):
        sol = think_wrap("\\boxed{5}\n\nWait No. \\boxed{5}")
        assert compute_score("math_bigmath", sol, "4")["score"] == -0.02  # flat wrong band


# ---------------------------------------------------------------------------
# Enigmata task-aware verification (audit regressions)
# ---------------------------------------------------------------------------


class TestEnigmataTaskAware:
    def test_game24_expression_with_meta(self):
        # Raw gt is a prose-wrapped, non-unique expression; the model's different
        # but mathematically valid expression must score 1.
        gt = json.dumps(
            {"answer": "The answer is: (12-10)*(12*1) = 24", "task": "game24", "meta": {"question": [10, 12, 12, 1]}}
        )
        assert compute_score("logic_enigmata", think_wrap("<answer>(12-10)*(12*1)</answer>"), gt) == {"score": 1.0}
        assert compute_score("logic_enigmata", think_wrap("<answer>(12-10)*(12+1)</answer>"), gt) == {"score": -0.02}

    def test_game24_bare_target_is_not_rewarded(self):
        gt = json.dumps(
            {"answer": "The answer is: (12-10)*(12*1) = 24", "task": "game24", "meta": {"question": [10, 12, 12, 1]}}
        )
        assert compute_score("logic_enigmata", think_wrap("<answer>24</answer>"), gt) == {"score": -0.02}

    def test_countdown_legacy_row_without_meta(self):
        # Rows built before the meta change still get expression checking (target
        # is recoverable from the "= 59" suffix).
        gt = json.dumps({"answer": "The answer is: 6*11-(15+13)/4 = 59", "task": "countdown"})
        assert compute_score("logic_enigmata", think_wrap("<answer>6*11-(15+13)/4</answer>"), gt) == {"score": 1.0}
        assert compute_score("logic_enigmata", think_wrap("<answer>59</answer>"), gt) == {"score": -0.02}

    def test_maze_prose_prefixed_ground_truth(self):
        gt = json.dumps({"answer": "The answer is: (1,1)->(1,2)->(2,2)", "task": "maze"})
        assert compute_score("logic_enigmata", think_wrap("<answer>(1,1)->(1,2)->(2,2)</answer>"), gt) == {"score": 1.0}
        assert compute_score("logic_enigmata", think_wrap("<answer>(9,9)->(9,8)</answer>"), gt) == {"score": -0.02}

    def test_stack_permutation_with_meta(self):
        meta = {"input_sequence": [1, 2, 4, 3], "output_sequence": [1, 4, 3, 2]}
        gt = json.dumps(
            {"answer": "The output sequence is a valid stack permutation.", "task": "stack_permutation", "meta": meta}
        )
        ops = '["Push(1)", "Pop()", "Push(2)", "Push(4)", "Pop()", "Push(3)", "Pop()", "Pop()"]'
        assert compute_score("logic_enigmata", think_wrap(f"<answer>{ops}</answer>"), gt) == {"score": 1.0}
        bad = '["Push(1)", "Push(2)", "Push(4)", "Push(3)", "Pop()", "Pop()", "Pop()", "Pop()"]'
        assert compute_score("logic_enigmata", think_wrap(f"<answer>{bad}</answer>"), gt) == {"score": -0.02}

    def test_grid_answer_is_format_agnostic(self):
        # Enigmata stores the grid as space separated text; models emit nested lists.
        gt = json.dumps({"answer": "7 0\n7 0", "task": "arc_agi"})
        assert compute_score("logic_enigmata", think_wrap("<answer>[[7, 0], [7, 0]]</answer>"), gt) == {"score": 1.0}
        assert compute_score("logic_enigmata", think_wrap("<answer>[[7, 1], [7, 0]]</answer>"), gt) == {"score": -0.02}

    def test_generic_enigmata_prose_prefix_stripped(self):
        gt = json.dumps({"answer": "The answer is: yes", "task": "not_a_special_task"})
        assert compute_score("logic_enigmata", think_wrap("<answer>yes</answer>"), gt) == {"score": 1.0}

    def test_other_logic_sources_unaffected(self):
        gt = json.dumps({"answer": "42", "task": "sudoku"})
        assert compute_score("logic_synlogic", think_wrap("<answer>42</answer>"), gt) == {"score": 1.0}
        assert compute_score("logic_reasoning_gym", think_wrap("<answer>42</answer>"), gt) == {"score": 1.0}


# ---------------------------------------------------------------------------
# code callable-name alignment (fn_name contract gap)
# ---------------------------------------------------------------------------


class TestCodeCallableNameAlignment:
    GT = json.dumps({"inputs": ['"ab"'], "outputs": ["AB"], "fn_name": "make_acronym"})

    def test_exact_name_left_alone(self):
        sol = think_wrap("```python\ndef make_acronym(s):\n    return s.upper()\n```")
        assert _align_callable_name(sol, self.GT) == self.GT

    def test_camel_case_variant_rewritten(self):
        sol = think_wrap("```python\ndef makeAcronym(s):\n    return s.upper()\n```")
        aligned = json.loads(_align_callable_name(sol, self.GT))
        assert aligned["fn_name"] == "makeAcronym"
        assert aligned["inputs"] == ['"ab"']

    def test_single_unrelated_top_level_function_rewritten(self):
        sol = think_wrap("```python\ndef solution(s):\n    return s.upper()\n```")
        assert json.loads(_align_callable_name(sol, self.GT))["fn_name"] == "solution"

    def test_ambiguous_multiple_functions_left_alone(self):
        sol = think_wrap("```python\ndef helper(s):\n    return s\ndef other(s):\n    return s\n```")
        assert _align_callable_name(sol, self.GT) == self.GT

    def test_solution_class_layout_left_alone(self):
        sol = think_wrap("```python\nclass Solution:\n    def make_acronym(self, s):\n        return s\n```")
        assert _align_callable_name(sol, self.GT) == self.GT

    def test_stdio_payload_without_fn_name_untouched(self):
        gt = json.dumps({"inputs": ["1\n"], "outputs": ["1\n"]})
        sol = think_wrap("```python\ndef anything():\n    pass\n```")
        assert _align_callable_name(sol, gt) == gt


# ---------------------------------------------------------------------------
# code strictness: a payload with no expected output must never pass
# ---------------------------------------------------------------------------


class TestCodeStrictScoring:
    """``sandbox_fusion`` auto-passes a case whose expected output is ``None``.

    That branch exists for the ``assert_case`` protocol; on a plain
    ``inputs``/``outputs`` payload it lets any cleanly-exiting solution score
    1.0, so the dispatcher has to fail closed before reaching the sandbox.
    """

    def test_null_expected_output_is_unverifiable(self):
        gt = json.dumps({"inputs": ["1\n"], "outputs": [None]})
        assert _unverifiable_code_ground_truth(gt) is True

    def test_missing_outputs_is_unverifiable(self):
        assert _unverifiable_code_ground_truth(json.dumps({"inputs": ["1\n"]})) is True

    def test_regular_outputs_are_verifiable(self):
        gt = json.dumps({"inputs": ["1\n"], "outputs": ["1\n"]})
        assert _unverifiable_code_ground_truth(gt) is False

    def test_assert_case_payload_is_left_to_the_assertion(self):
        gt = json.dumps({"assert_case": ["assert solve(1) == 2"]})
        assert _unverifiable_code_ground_truth(gt) is False

    def test_non_json_payload_is_not_rejected_here(self):
        assert _unverifiable_code_ground_truth("not json") is False

    def test_code_score_fails_closed_without_expected_output(self):
        sol = think_wrap("```python\nprint(1)\n```")
        gt = json.dumps({"inputs": ["1\n"], "outputs": [None]})
        # No sandbox is contacted: the guard returns before the verifier import.
        assert _code_score(sol, gt, None, None, None) == 0.0


# ---------------------------------------------------------------------------
# prime_code (local verifier) non-continuous verdict
# ---------------------------------------------------------------------------


def _load_prime_code(monkeypatch, res, metadata):
    """Load the vendored prime_code wrapper with a stubbed executor.

    ``verl/__init__.py`` imports ray, so the module is loaded straight from its
    file and its ``.utils`` dependency is replaced by a stub returning ``res``.
    """
    import importlib.util
    import types

    pkg_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "verl",
        "utils",
        "reward_score",
        "prime_code",
    )
    fake_utils = types.ModuleType("prime_code_under_test.utils")
    fake_utils.check_correctness = lambda in_outs, generation, timeout=5, debug=False: (res, metadata)
    monkeypatch.setitem(sys.modules, "prime_code_under_test.utils", fake_utils)
    spec = importlib.util.spec_from_file_location("prime_code_under_test", os.path.join(pkg_dir, "__init__.py"))
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "prime_code_under_test"
    module.__path__ = [pkg_dir]
    monkeypatch.setitem(sys.modules, "prime_code_under_test", module)
    spec.loader.exec_module(module)
    return module


class TestPrimeCodeNonContinuous:
    """``continuous=False`` must return an all-or-nothing verdict.

    The per-sample loop that binds ``metadata_list`` only runs in continuous
    mode, so a failing solution used to fall through to the final return with
    the name unbound (``UnboundLocalError``), which ``_code_score`` then
    swallowed as a "code verify error" warning on every wrong rollout.
    """

    GT = json.dumps({"inputs": ['"ab"'], "outputs": ["AB"], "fn_name": "make_acronym"})
    SOL = "```python\ndef make_acronym(s):\n    return s.upper()\n```"

    def test_failing_case_returns_zero_without_crashing(self, monkeypatch):
        mod = _load_prime_code(monkeypatch, [True, False], [{"error_message": "Wrong Answer"}])
        success, metadata = mod.compute_score(self.SOL, self.GT, continuous=False)
        assert success is False
        assert metadata == [{"error_message": "Wrong Answer"}]

    def test_all_cases_passing_scores_one(self, monkeypatch):
        mod = _load_prime_code(monkeypatch, [True, True], [{}])
        success, _ = mod.compute_score(self.SOL, self.GT, continuous=False)
        assert success is True

    def test_no_case_executed_is_not_a_pass(self, monkeypatch):
        mod = _load_prime_code(monkeypatch, [], [{}])
        success, _ = mod.compute_score(self.SOL, self.GT, continuous=False)
        assert success is False

    def test_verifier_crash_fails_closed(self, monkeypatch):
        # The old fall-through reported this as ``UnboundLocalError: success``
        # because the batch check raised before the name was ever assigned.
        mod = _load_prime_code(monkeypatch, [True], [{}])

        def boom(*args, **kwargs):
            raise RuntimeError("verifier crashed")

        monkeypatch.setattr(mod, "apps_check_correctness", boom)
        success, metadata = mod.compute_score(self.SOL, self.GT, continuous=False)
        assert success is False
        assert metadata == [{}]


# ---------------------------------------------------------------------------
# instruction-following grading modes (stage 4, D31)
# ---------------------------------------------------------------------------


class TestIfScoreGradingModes:
    """``_if_score`` is binary by default and ``fraction`` when asked.

    The stage-4 builder writes ``grading_mode`` into the ground truth; a legacy
    payload without the key must keep the NeMo-Gym all-or-nothing behaviour.
    """

    CONSTRAINTS = [
        {"id": "keywords:existence", "kwargs": {"keywords": ["Paris"]}},
        {"id": "punctuation:no_comma", "kwargs": {}},
    ]

    @staticmethod
    def gt(grading_mode=None):
        payload = {"constraints": TestIfScoreGradingModes.CONSTRAINTS}
        if grading_mode is not None:
            payload["grading_mode"] = grading_mode
        return json.dumps(payload)

    def test_binary_requires_every_constraint(self):
        assert compute_score("if_nemotron", think_wrap("Paris is lovely."), self.gt()) == {"score": 1.0}
        assert compute_score("if_nemotron", think_wrap("Paris, France."), self.gt()) == {"score": -0.02}

    def test_binary_is_the_default_for_legacy_payloads(self):
        assert compute_score("if_nemotron", think_wrap("Paris, France."), self.gt("binary")) == {"score": -0.02}
        # No ``grading_mode`` key: still binary.
        assert compute_score("if_nemotron", think_wrap("Paris, France."), self.gt()) == {"score": -0.02}

    def test_fraction_credits_passed_constraints(self):
        assert compute_score("if_nemotron", think_wrap("Paris, France."), self.gt("fraction")) == {"score": 0.5}
        assert compute_score("if_nemotron", think_wrap("Paris is lovely."), self.gt("fraction")) == {"score": 1.0}

    def test_unknown_grading_mode_falls_back_to_binary(self):
        assert compute_score("if_nemotron", think_wrap("Paris, France."), self.gt("nonsense")) == {"score": -0.02}

    def test_constraints_apply_to_the_visible_response_only(self):
        # The think block mentions a comma; the final answer has none.
        sol = think_wrap("Paris is lovely.", think="Paris, France is nice")
        assert compute_score("if_nemotron", sol, self.gt()) == {"score": 1.0}

    def test_empty_constraint_list_scores_zero(self):
        assert compute_score("if_nemotron", think_wrap("anything"), json.dumps({"constraints": []})) == {"score": -0.02}
