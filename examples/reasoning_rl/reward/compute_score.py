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
"""Four-domain reward dispatcher for reasoning RL (DESIGN.md section 6).

Mounted without touching verl source::

    reward.custom_reward_function.path=examples/reasoning_rl/reward/compute_score.py
    reward.custom_reward_function.name=compute_score
    # sandbox URL rides through reward_kwargs (merged into every call):
    +reward.custom_reward_function.reward_kwargs.sandbox_fusion_url=http://<host>/run_code

Routing (data_source prefix -> verifier):

===================  =====================================================
``math_*``           math_verify (``pip install math-verify``); falls back
                     to verl's math_dapo when the package is missing; last
                     resorts for ground-truth format noise: a k-digit rounded
                     decimal gt (DAPO keeps e.g. 0.333 for 1/3) accepts any
                     prediction inside its rounding bucket; a percent or
                     labelled-list decimal gt (``6.535%``; ``...Stock:
                     0.3114, ...``) accepts any boxed value inside its
                     round-or-truncate interval, recovering truncated
                     textbook decimals and coarser-precision predictions
                     (``6.54%``); a normalised
                     literal comparison recovers plain-text variable names
                     (Big-Math keeps e.g. ``y2 < y1 < y3``) that the symbolic
                     parser mangles; a canonical-polarity comparison recovers
                     yes/no ground truths stored in the problem's original
                     language (``Выполнимо`` vs ``Yes``); each math segment of
                     a prose gt is retried as the gold (``... is given by
                     $x = ...$, where $W$ is ...`` -- the whole-sentence
                     \boxed{} parse otherwise locks onto the trailing ``$W$``;
                     only the rightmost substantive segment is credited, so a
                     given quantity from an earlier segment cannot score);
                     a single branch of an
                     explicit ``X or Y`` multi-solution gt is credited
                     (``-12 \text{ or } 4`` vs ``4`` -- the strict verifier
                     demands the whole ``FiniteSet``); a bounded symbol-
                     identification search
                     recovers predictions that substitute a prompt condition
                     the gt left general (``max(C,T)``/``C+T`` vs ``T``/``2T``
                     when the prompt said C equals T; bare-symbol ground truths
                     are skipped -- a single-letter MCQ gold would be renamed
                     into ANY single-letter prediction); and fixed-point numeric
                     equivalence recovers predictions that evaluate a formula
                     the gt left unevaluated (``a(1 - 10\%)^2`` vs ``0.81a``).
                     Stage-4 hard-math rows (``math_hard_*``, D34) use this
                     same path; their builder keeps only integer /
                     simple-fraction answers, and the last-resort list starts
                     with an exact-rational comparison of those literals
                     (``042`` == ``42``, ``\\dfrac{1}{2}`` == ``0.5``, while
                     ``0.333`` still != ``1/3``)
``code_*``           sandbox_fusion when ``sandbox_fusion_url`` is set,
                     else prime_code local execution (smoke runs only)
``logic_*``          rule verifier: extract the final answer
                     (<answer> tags -> \\boxed{} -> "Final Answer:" /
                     "The answer is ..." line -> last fenced code block /
                     <begin_board> block -> the bare post-</think> response) and
                     compare with the ground truth after normalisation
                     (whitespace/case folding, markdown-emphasis stripping,
                     separator-spacing/quote-insensitive text compare,
                     literal/JSON structural compare, numeric tolerance,
                     integer-grid normalisation). Enigmata arithmetic
                     (game24/countdown), maze, stack_permutation, the four
                     sliding/shift puzzles, twiddle, hamiltonian path/cycle,
                     car_painting, campsite/star_battle boards, full_crosswords,
                     zebra_logic and tic_tac_toe answers are verified by
                     ``enigmata_verifier`` instead of string match — their stored
                     answers are prose, one of many valid solutions, or the
                     puzzle's *initial* state, so text comparison scored correct
                     responses 0;
                     Reasoning Gym answers that string comparison rejects are
                     re-checked with the library's own task verifier
                     (``reasoning_gym_verifier``), which accepts the many
                     equivalent-but-different countdown / word_ladder /
                     shortest_path answers.
``stem_*``           math_verify on the \\boxed{} answer; Dr.SCI prompts
                     already request the boxed format
``if_*``             instruction-following (Nemotron-RL-instruction_following):
                     re-check every constraint in ground_truth against the
                     model response; reward 1.0 iff ALL pass (NeMo-Gym
                     ``grading_mode="binary"``).  The stage-4 builder may opt
                     into ``grading_mode="fraction"`` (passed / total) instead;
                     absent means binary.  Only the final (post-</think>)
                     response is verified — the think block is internal
                     reasoning.  ``if_verifier`` implements the full
                     ``verifiable_instructions`` checker registry (54 ids,
                     including the ``paragraphs:*``/``first_word:*``/
                     ``last_word:*``/``count:*`` families the dataset uses);
                     an id it cannot evaluate is graded as failed, so
                     ``check_reward.py`` reports per-row coverage instead of
                     echoing.  Install ``langdetect`` for the reference
                     language checks (otherwise a Latin-script target language
                     such as Spanish cannot be recognised).
``bbh_*``            stage-4 BBH-gap domain (D32): benchmark-native answers
                     instead of the boxed abstention contract.  ``bbh_dyck``
                     compares the closing-bracket token sequence;
                     ``bbh_geometric_shapes`` / ``bbh_disambiguation_qa`` /
                     ``bbh_movie_recommendation`` compare the option letter;
                     ``bbh_causal_judgement`` compares yes/no.  Both
                     ``\\boxed{...}`` and a bare final-line answer are accepted
                     (``bbh_verifier``), and only the post-``</think>`` response
                     is read.
===================  =====================================================

Every branch returns ``{"score": float}`` so the naive reward manager lifts
``score`` into ``reward_extra_info`` and DAPO ``filter_groups.metric=score``
(plus the hard-replay pass-rate computation) works unchanged.

Format gate
-----------

Before routing, every response must follow the Qwen3-4B thinking-template
shape — one non-empty ``<think>...</think>`` block followed by a non-empty
final response (``format_ok``). Non-compliant generations never reach the
domain verifier; they are charged as unfinished trajectories on the flat
wrong band of ``_repetition_adjusted`` (-0.02), which keeps them strictly
below an honest abstention (0.00).

Repetition penalty
------------------

After routing, every score is repetition-adjusted (``_repetition_adjusted``):
a single word 4-gram occurring more than the length-scaled threshold
``max(15, total_ngrams // 50)`` marks a degenerate repetition loop; each
occurrence past the threshold costs 0.1, penalties from several looped
n-grams add up, and the total is floored at -1, so degenerate repetition
loops cannot collect full credit when their last copy happens to be right.
The absolute floor of 15 keeps short texts calibrated (15 occurrences there
is a death loop); the ratio term scales the threshold with response length
so connective reasoning phrases that legitimately recur across a 16k-24k
token CoT are not charged as loops.
"""

from __future__ import annotations

import ast
import importlib.util
import itertools
import json
import logging
import math
import os
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

logger = logging.getLogger(__name__)

#: ``math_verify`` is an optional install: requirements.txt lists it, but
#: requirements-npu.txt does not.  ``verl.utils.reward_score.math_verify`` wraps
#: the package import in a try/except that only *prints*, so with the package
#: missing its ``compute_score`` returns a plain ``0.0`` instead of raising --
#: the ``except ImportError`` fallback below could never fire, and every
#: ``math_*`` / ``stem_*`` row (plus the whole stage-4 hard-math domain) silently
#: scored 0.  Probe the package once instead of trusting the wrapper's import.
def _math_verify_available() -> bool:
    """True when the optional ``math_verify`` package can actually be imported.

    A lookup failure means "unavailable" on purpose: ``find_spec`` propagates
    ``ImportError`` from a broken parent namespace and raises ``ValueError`` for a
    partially imported module, and a reward worker that died at import time would
    take the whole rollout with it.  Treating those as absent keeps the
    math_dapo fallback in charge, which is what a missing package needs.
    """
    try:
        return importlib.util.find_spec("math_verify") is not None
    except (ImportError, ValueError):
        return False


_MATH_VERIFY_AVAILABLE = _math_verify_available()
_MATH_VERIFY_WARNED = False


def _warn_math_verify_missing() -> None:
    """Log once that the math verifier is absent and math_dapo is in charge."""
    global _MATH_VERIFY_WARNED
    if not _MATH_VERIFY_WARNED:
        _MATH_VERIFY_WARNED = True
        logger.warning(
            "[reasoning_rl] the math_verify package is not installed; math/stem rows fall back to "
            "math_dapo and the last-resort matchers only. Install math-verify for the full chain."
        )

try:
    from examples.reasoning_rl.reward.bbh_verifier import verify_bbh
    from examples.reasoning_rl.reward.enigmata_verifier import strip_prose_prefix, verify_enigmata
    from examples.reasoning_rl.reward.reasoning_gym_verifier import seed_from_extra_info, verify_reasoning_gym
except ImportError:
    # Fallback when run as a plain module without the repo on sys.path.
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bbh_verifier import verify_bbh
    from enigmata_verifier import strip_prose_prefix, verify_enigmata
    from reasoning_gym_verifier import seed_from_extra_info, verify_reasoning_gym

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\s*\{")
# SynLogic task prompts use heterogeneous final-answer conventions: besides
# "Final Answer: ...", many tasks (web_of_lies, cryptarithm, word_sorting_mistake)
# instruct 'The answer is $YOUR_ANSWER' — often wrapped in markdown bold.
_FINAL_ANSWER_RE = re.compile(r"(?:final answer\s*[::]|the answer is)\s*[::]?\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_FENCED_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", re.DOTALL)
# Enigmata string/grid tasks (campsite, star_battle, ...) ask for the board
# wrapped in <begin_board>...</begin_board> inside the final answer.
_BOARD_RE = re.compile(r"<begin_board>(.*?)<end_board>", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------------------
# format gate (Qwen3-4B chat template, thinking enabled)
# ---------------------------------------------------------------------------


def format_ok(solution_str: str) -> bool:
    """Structural gate enforcing the Qwen3-4B thinking-template response shape.

    With the default Qwen3 chat template (thinking on), the rollout prompt ends
    with ``<|im_start|>assistant\\n`` and a compliant generation is exactly one
    think block followed by the final response::

        <think>
        {reasoning}
        </think>

        {final response}

    The naive reward manager decodes with ``skip_special_tokens=True``, so
    ``<|im_start|>``/``<|im_end|>`` never reach this function — the template
    contract enforceable on ``solution_str`` is the think-block shape: starts
    with ``<think>``, exactly one closing ``</think>``, non-empty reasoning
    (an empty block is the ``enable_thinking=False`` shortcut), a non-empty
    final response, and no stray think tags afterwards.
    """
    if not solution_str.startswith("<think>"):
        return False
    think_body, sep, response_body = solution_str[len("<think>") :].partition("</think>")
    if not sep:  # unterminated think block (e.g. truncated rollout)
        return False
    if not think_body.strip():  # "<think>\n\n</think>" == thinking disabled
        return False
    if not response_body.strip():
        return False
    return "<think>" not in response_body and "</think>" not in response_body


# ---------------------------------------------------------------------------
# math / stem
# ---------------------------------------------------------------------------


def _math_score(solution_str: str, ground_truth: str) -> float:
    """math_verify when available, else/also-on-failure verl's rule matcher.

    math_verify runs each comparison in a *shared* process pool
    (``verl.utils.reward_score.math_verify``).  A single sample that crashes or
    wedges one of its workers permanently breaks that pool for the rest of the
    run, and the upstream helper swallows the resulting ``BrokenProcessPool``
    into a plain ``0.0`` -- one pathological response would then zero the
    ``math_*`` **and** ``stem_*`` reward of every later sample.  Falling back to
    math_dapo (in-process, no shared state) keeps those samples scoreable
    instead of silently rewarding nothing.

    Last resort: when every strict verifier scores 0, six credit-adding
    checks for known ground-truth format noise get their say
    (``_math_last_resort``): a ground truth stored as a k-digit rounded
    decimal is matched within its rounding bucket, and percent/labelled-list
    decimal ground truths against their round-or-truncate uncertainty
    interval (``_rounded_decimal_match``/``_labeled_decimal_match`` -- a DAPO
    ground truth of 0.333 no longer zeroes the exact answer 1/3, ``6.535%``
    no longer zeroes the coarser-rounded ``6.54%``, and a truncated textbook
    value like ``...Stock: 0.3114`` no longer zeroes the correctly rounded
    0.3115); a whitespace/subscript/brace-normalised literal comparison
    recovers plain-text variable names the symbolic parser mangles
    (``_normalized_text_match`` -- a Big-Math ground truth of ``y2 < y1 <
    y3`` no longer zeroes ``y_2 < y_1 < y_3``); a canonical-polarity
    comparison recovers yes/no ground truths stored in the problem's original
    language (``_yes_no_match`` -- a Russian ``Выполнимо`` no longer zeroes
    an English ``Yes``, while a genuinely wrong ``No`` still scores 0); each
    math segment of a prose ground truth is retried as the gold with
    math_verify's own ``verify`` (``_gt_segment_match`` -- a Big-Math ground
    truth of ``... is given by $x = \frac{1}{b}W(\frac{bc}{a})$, where $W$ is
    the Lambert W-function.`` no longer zeroes ``W(bc/a)/b`` just because the
    whole-sentence ``\boxed{}`` parse locks onto the trailing ``$W$``); a
    bounded symbol-
    identification search recovers answers that substitute a prompt condition
    the ground truth left general (``_conditional_match`` -- a ground truth of
    ``max(C,T)``/``C+T`` no longer zeroes ``T``/``2T`` when the prompt said
    C equals T); and numeric equivalence at fixed sample points recovers
    answers that correctly evaluate a formula the ground truth left
    unevaluated (``_evaluated_gt_match`` -- ``a(1 - 10\%)^2`` no longer
    zeroes ``0.81a``).
    """
    ground_truth = str(ground_truth)
    # Strict verification only looks at the LAST \boxed{} of the visible response.
    # math_verify / math_dapo pick the rightmost box; collapsing the response to its
    # final commitment makes the verifier agree with the answer contract and drops
    # any think-block scratchpad boxes.  The last-resort matchers keep the full string.
    # The math contract ALWAYS requires a \boxed{} in the visible response: without
    # one, the last-resort matchers would parse the prose body and credit any number
    # list ("12, 19, 24, 204" -> "-logp" any-match / FiniteSet any-overlap hedge).
    head, sep, body = solution_str.partition("</think>")
    if not _extract_all_boxed(body if sep else solution_str):
        return 0.0
    strict_input = _collapse_to_last_response_boxed(solution_str)
    if _MATH_VERIFY_AVAILABLE:
        try:
            from verl.utils.reward_score import math_verify

            score = float(math_verify.compute_score(strict_input, ground_truth))
            if score:
                return score
            # Strict verifier said no -- the ground-truth-noise last resorts get
            # their say before the miss is final.  They see the SAME collapsed
            # single-answer string: otherwise a response that boxes a list of
            # candidate values would let the fallback matchers scan every box
            # (the multi-box hedge exploit).
            return 1.0 if _math_last_resort(strict_input, ground_truth) else 0.0
        except ImportError:
            pass
        except Exception as e:  # never let one bad sample kill the reward pass
            logger.warning("[reasoning_rl] math_verify failed (%s); falling back to math_dapo", e)
    else:
        # The package itself is absent: the wrapper returns 0.0 for every sample
        # rather than raising, so skip it and go straight to the fallback chain.
        _warn_math_verify_missing()
    from verl.utils.reward_score import math_dapo

    # math_dapo returns {"score": ±1.0, "acc": bool, ...}; normalise to 0/1 so
    # all four domains share the same pass-rate semantics.  Try the boxed-answer
    # rule first -- every prompt in this mix asks for ``\boxed{}`` -- then the
    # Minerva "Answer: X" rule, so the fallback stays useful for either shape.
    for strict_box in (True, False):
        res = math_dapo.compute_score(strict_input, ground_truth, strict_box_verify=strict_box)
        acc = float(res["acc"]) if isinstance(res, dict) else float(res)
        if acc:
            return acc
    return 1.0 if _math_last_resort(strict_input, ground_truth) else 0.0


# A ground truth stored as a plain decimal with a fraction part, e.g. "0.333";
# the capture group is the fraction digits (the gt's written precision).
_DECIMAL_GT_RE = re.compile(r"^[+-]?\d+\.(\d+)$")


# evalf of a huge integer power (``10**(10**10)``) runs for hours inside
# mpmath, and the reward runs in a worker-thread pool where the signal-based
# parse timeout cannot fire -- one such completion stalls the whole batch.
# Refuse the expression before ``float()`` can start evaluating it.
_MAX_POW_EXPONENT = 1000
_MAX_INT_LITERAL_BITS = 4096


def _safe_float_expr(expr) -> float | None:
    """``float(expr)`` that returns None instead of an unbounded sympy evalf.

    Rejects powers whose exponent is a large literal or an unevaluated
    integer-valued expression (``10**(10**10)``, whose exponent is itself a
    ``Pow`` rather than an ``Integer``), and integer literals beyond
    ``_MAX_INT_LITERAL_BITS`` bits; every other input (strings from
    ``fallback_mode="first_match"`` included) is handed to ``float()``
    unchanged.
    """
    try:
        import sympy
        from sympy import Integer, Pow

        for node in sympy.preorder_traversal(expr):
            if isinstance(node, Pow):
                exp = node.exp
                if isinstance(exp, Integer):
                    try:
                        if abs(int(exp)) > _MAX_POW_EXPONENT:
                            return None
                    except (TypeError, ValueError, OverflowError):
                        return None
                elif isinstance(exp, (sympy.Float, sympy.Rational)):
                    try:
                        if abs(float(exp)) > _MAX_POW_EXPONENT:
                            return None
                    except (TypeError, ValueError, OverflowError):
                        return None
                elif getattr(exp, "is_integer", False):
                    # sympy leaves a tower like ``10**(10**10)`` unevaluated, so
                    # the exponent is a Pow, not an Integer (its ``is_Integer``
                    # is None).  int()/evalf on that exponent would itself
                    # evaluate the tower -- refuse the node outright.
                    return None
            elif isinstance(node, Integer):
                try:
                    if abs(int(node)) >> _MAX_INT_LITERAL_BITS:
                        return None
                except (TypeError, ValueError, OverflowError):
                    return None
    except Exception:  # non-sympy input; float() is cheap for those
        pass
    try:
        value = float(expr)
    except Exception:  # noqa: BLE001
        # sympy's evalf can raise KeyError (seen: ""KeyError: 'cot'"") on exotic nodes; a bad
        # answer must score 0, not abort the whole verifier (which zeroes a possibly-correct
        # trajectory, e.g. math_geometry).
        return None
    return value if math.isfinite(value) else None


def _math_pred_values(solution_str: str) -> list[float]:
    """Numeric values math_verify's parser extracts from the solution's boxed answer.

    Best-effort: returns [] when math-verify is not installed (math_dapo-only
    smoke environments), when the solution carries no boxed answer, or when
    nothing parses to a finite real number.
    """
    boxed = _extract_boxed(solution_str)
    if boxed is None or len(boxed) > 500:  # bound the parse on crafted input
        return []
    try:
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    except ImportError:
        return []
    try:
        # parsing_timeout=None: the default signal-based timeout only works in
        # the main thread, but rewards run in a worker-thread pool; the boxed
        # input is length-bounded above, so no timeout is needed here.
        try:
            extracted = parse(
                f"${boxed}$", (ExprExtractionConfig(), LatexExtractionConfig()), parsing_timeout=None
            )
        except TypeError:  # older math_verify without parsing_timeout
            extracted = parse(f"${boxed}$", (ExprExtractionConfig(), LatexExtractionConfig()))
    except Exception:
        return []
    values = []
    for expr in extracted:
        if isinstance(expr, tuple):  # some math_verify versions return (expr, str)
            expr = expr[0]
        value = _safe_float_expr(expr)
        if value is not None:
            values.append(value)
    return values


def _rounded_decimal_match(solution_str: str, ground_truth: str) -> bool:
    """Last-resort match for ground truths stored as a k-digit rounded decimal.

    DAPO-Math-17k stores some answers rounded to a few decimal places ("0.333"
    for 1/3); math_verify's ~1e-6 numeric tolerance then rejects the exact
    answer -- a false negative no strict verifier can bridge.  When the gt
    literal is a plain decimal with k>=1 fraction digits, accept any extracted
    prediction within half a unit of the gt's last digit (the rounding bucket
    the gt author themselves specified).  An integer ground truth is treated as
    exact and never enters this path.  Additive-only: it runs after the strict
    verifiers failed, so it can turn a 0 into a 1 but never a 1 into a 0.

    Ground truths that are NOT one bare decimal -- a percent figure
    (``6.535%``) or a labelled list (``Adobe Systems Stock: 0.3114, ...``) --
    fall through to ``_labeled_decimal_match``.
    """
    candidate = _extract_boxed(ground_truth) or ground_truth.strip()
    candidate = candidate.strip().strip("$").strip()
    m = _DECIMAL_GT_RE.match(candidate)
    if m:  # bare single decimal: strict rounding-bucket semantics
        gt_value = float(candidate)  # the regex guarantees a plain decimal
        tol = 0.5 * 10 ** -len(m.group(1))
        return any(abs(pred - gt_value) <= tol for pred in _math_pred_values(solution_str))
    return _labeled_decimal_match(solution_str, candidate)


# Numeral with an optional (LaTeX-escaped) percent sign; group 1 is the number,
# group 2 the percent marker ("6.54", "6.54%", "6.54\%").
_NUMERAL_RE = re.compile(r"([+-]?(?:\d+\.\d+|\.\d+|\d+))\s*(\\?%)?")
# "30,500" is one number, but "0.3115, 0.3443" (and "0.3115,0.3443") are two:
# only a comma followed by exactly three digits is a thousands separator.
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
# Characters allowed around the numerals: prose labels in the ground truth,
# only punctuation/LaTeX escapes in a boxed prediction.  Any maths operator
# (``= < > ( ) [ ] { } ^ * / _ | ~`` or a stray ``+``/``-``) means the string
# is not decimal-answer-shaped and stays with the symbolic verifiers.
_GT_FILLER_RE = re.compile(r"^[A-Za-z\s.,:;%$]*$")
_PRED_FILLER_RE = re.compile(r"^[\s.,:;%$\\]*$")
_DEC_MAX_VALUES = 8


def _numeral_value(token: str, pct: str | None) -> tuple[Decimal, int]:
    """Exact value and written precision (fraction digits) of a numeral token."""
    v = Decimal(token)
    k = len(token.partition(".")[2])
    if pct:  # "6.535%" == 0.06535 written at 5 fraction digits
        v /= 100
        k += 2
    return v, k


def _gt_decimal_bucket(token: str, pct: str | None) -> tuple:
    """Uncertainty interval ``(lo, hi, is_point, v, k)`` of a ground-truth numeral.

    Textbook ground truths are frequently *truncated* rather than rounded
    (Big-Math stores ``0.3114`` for 9500/30500 = 0.311475..., while the model's
    correctly rounded 0.3115 then scores 0), so the bucket extends a full unit
    of the last written digit upwards but only half a unit downwards:
    ``[v - 0.5*10^-k, v + 10^-k)``.  An integer numeral is an exact point.
    ``v``/``k`` (scaled value and precision) ride along for the coarser-
    prediction plausibility check in ``_labeled_decimal_match``.
    """
    v, k = _numeral_value(token, pct)
    if k == 0:
        return (v, v, True, v, 0)
    return (v - Decimal(5).scaleb(-(k + 1)), v + Decimal(1).scaleb(-k), False, v, k)


def _pred_decimal_bucket(token: str, pct: str | None) -> tuple:
    """Rounding bucket ``(lo, hi, False, v, k)`` of a predicted numeral: the
    values whose correct rounding at the written precision is the numeral,
    ``[v - 0.5*10^-k, v + 0.5*10^-k)`` (an integer prediction uses k = 0)."""
    v, k = _numeral_value(token, pct)
    half = Decimal(5).scaleb(-(k + 1))
    return (v - half, v + half, False, v, k)


def _decimal_overlap(gt, pred) -> bool:
    """Non-empty intersection of two ``(lo, hi, is_point, ...)`` buckets: some
    true value could be written as the gt numeral AND as the predicted numeral."""
    g_lo, g_hi, g_pt = gt[:3]
    p_lo, p_hi, p_pt = pred[:3]
    if g_pt and p_pt:
        return g_lo == p_lo
    if g_pt:
        return p_lo <= g_lo < p_hi
    if p_pt:
        return g_lo <= p_lo < g_hi
    return g_lo < p_hi and p_lo < g_hi


def _coarser_pred_plausible(gt, pred) -> bool:
    """Sanity check for predictions written at a COARSER precision than the gt.

    Pure bucket overlap is possibilistic: a wide coarse prediction bucket can
    clip the edge of the gt interval even when no true value underlying the
    gt numeral could produce the prediction (``6.53%`` vs gt ``6.535%``: the
    overlap ``[6.5345, 6.535)`` is non-empty, yet every value writable as the
    gt rounds to ``6.54%``, not ``6.53%`` -- the hit was a boundary artifact).
    When the prediction numeral carries fewer fraction digits than the gt
    numeral, additionally require the gt's own written value, rounded half-up
    to the prediction's precision, to BE the prediction numeral.  Same-or-
    finer predictions and exact point values (``\\dfrac{19}{61}``) are
    unaffected.
    """
    _, _, g_pt, g_v, g_k = gt
    _, _, p_pt, p_v, p_k = pred
    if g_pt or p_pt or p_k >= g_k:
        return True
    return g_v.quantize(Decimal(1).scaleb(-p_k), rounding=ROUND_HALF_UP) == p_v


def _gt_decimal_buckets(candidate: str) -> list | None:
    """Decimal buckets for a (possibly labelled) decimal-list ground truth.

    Returns None when the candidate is not decimal-answer-shaped: numerals
    embedded in prose labels are fine, but any mathematical operator sends the
    ground truth back to the symbolic last resorts.
    """
    if len(candidate) > 500:
        return None
    cleaned = _THOUSANDS_RE.sub("", candidate)
    matches = list(_NUMERAL_RE.finditer(cleaned))
    if not matches or len(matches) > _DEC_MAX_VALUES:
        return None
    if not _GT_FILLER_RE.match(_NUMERAL_RE.sub("", cleaned)):
        return None
    return [_gt_decimal_bucket(m.group(1), m.group(2)) for m in matches]


def _point_decimal_buckets(boxed: str) -> list:
    """Exact point values math_verify extracts from a non-plain boxed answer."""
    try:
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    except ImportError:
        return []
    try:
        # parsing_timeout=None: rewards run in a worker-thread pool where the
        # default signal-based timeout does not work; input is length-bounded.
        try:
            extracted = parse(f"${boxed}$", (ExprExtractionConfig(), LatexExtractionConfig()), parsing_timeout=None)
        except TypeError:  # older math_verify without parsing_timeout
            extracted = parse(f"${boxed}$", (ExprExtractionConfig(), LatexExtractionConfig()))
    except Exception:
        return []
    points = []
    for expr in extracted:
        if isinstance(expr, tuple):  # some math_verify versions return (expr, str)
            expr = expr[0]
        value = _safe_float_expr(expr)
        if value is None:
            continue
        # k = -1: an exact point value, not a written-precision numeral;
        # _coarser_pred_plausible skips point buckets via is_point anyway.
        points.append((Decimal(str(value)),) * 2 + (True, Decimal(str(value)), -1))
    return points


def _pred_decimal_buckets(solution_str: str) -> list:
    """Decimal/point buckets for every \\boxed{...} in the final response.

    A boxed answer containing only numerals contributes its written values
    with their precision; anything else (``\\dfrac{1}{3}``) goes through
    math_verify as exact point values.  Capped at ``_DEC_MAX_VALUES``.
    """
    response = _extract_final_response(solution_str)
    buckets = []
    for content in _extract_all_boxed(response):
        if len(buckets) >= _DEC_MAX_VALUES:
            break
        content = content.strip()
        if not content or len(content) > 500:
            continue
        cleaned = _THOUSANDS_RE.sub("", content)
        matches = list(_NUMERAL_RE.finditer(cleaned))
        if matches and _PRED_FILLER_RE.match(_NUMERAL_RE.sub("", cleaned)):
            buckets.extend(_pred_decimal_bucket(m.group(1), m.group(2)) for m in matches)
        else:
            buckets.extend(_point_decimal_buckets(content))
    return buckets[: _DEC_MAX_VALUES]


def _labeled_decimal_match(solution_str: str, gt_candidate: str) -> bool:
    """Last-resort match for decimal ground truths that are not a bare decimal.

    Big-Math keeps textbook-style answers the bare-decimal regex cannot hold:
    percent figures (``6.535%``) and labelled value lists (``Adobe Systems
    Stock: 0.3114, Dow Chemical Stock: 0.3442, ...``).  On top of rounding,
    those strings show two extra noise classes: the written value may be
    *truncated* instead of rounded (9500/30500 = 0.311475... stored as 0.3114,
    so the correctly rounded 0.3115 scores 0), and the model may write the same
    value at a coarser precision (``6.54%`` for ``6.535%``).  Every gt numeral
    therefore gets its round-or-truncate uncertainty interval and every boxed
    prediction numeral its correct-rounding bucket; a single-value ground truth
    matches when ANY boxed value overlaps (the bare-decimal path's ``any``
    semantics, so a restated final answer cannot fail a count check), a
    multi-value ground truth requires an equal count and an in-order pairwise
    overlap.  Predictions written at a coarser precision than the gt numeral
    must additionally pass ``_coarser_pred_plausible``, so a wide bucket cannot
    score off a boundary artifact.  The bare-decimal path above deliberately
    keeps its strict half-unit bucket, so this trunc-aware interval only ever
    applies to ground truths that previously scored 0 unconditionally.
    Additive-only: it runs after the strict verifiers failed, so it can turn a
    0 into a 1 but never a 1 into a 0.
    """
    gt_buckets = _gt_decimal_buckets(gt_candidate)
    if not gt_buckets:
        return False
    pred_buckets = _pred_decimal_buckets(solution_str)
    if not pred_buckets:
        return False
    # single-answer ground truth: a prediction that lists several candidate
    # values ("\boxed{3, 7}") must not be credited by any-overlap -- that is the
    # multi-box hedge inside a single box.
    if len(gt_buckets) == 1 and len(pred_buckets) != 1:
        return False
    if len(gt_buckets) == 1:
        return any(
            _decimal_overlap(gt_buckets[0], p) and _coarser_pred_plausible(gt_buckets[0], p) for p in pred_buckets
        )
    if len(gt_buckets) != len(pred_buckets):
        return False
    return all(
        _decimal_overlap(g, p) and _coarser_pred_plausible(g, p) for g, p in zip(gt_buckets, pred_buckets)
    )


# Relation commands -> ASCII, longest first; short ones use a letter lookahead
# so ``\le`` never mangles ``\left``.
_REL_SUBS = [
    (re.compile(r"\\leqslant|\\leq|\\le(?![a-zA-Z])"), "<="),
    (re.compile(r"\\geqslant|\\geq|\\ge(?![a-zA-Z])"), ">="),
    (re.compile(r"\\neq|\\ne(?![a-zA-Z])"), "!="),
    (re.compile(r"\\lt(?![a-zA-Z])"), "<"),
    (re.compile(r"\\gt(?![a-zA-Z])"), ">"),
]
# Non-semantic LaTeX decoration dropped entirely: subscript braces/marker
# (``y_{2}``/``y_2`` -> ``y2``), grouping braces, inline spacing, dollars.
# ``^`` is KEPT: ``x^2`` (x squared) must not collapse into ``x2``.
_TEXT_STRIP_RE = re.compile(r"\\left|\\right|\\!|\\,|\\;|\\:|\\ |[{}_$~]")
# Font/text wrappers carry no math content; the command name must go BEFORE
# braces are stripped, otherwise ``\text{negative number}`` normalises to
# ``\textnegativenumber`` and never matches a plain-text ground truth.
_TEXT_WRAP_RE = re.compile(
    r"\\(?:text|textbf|textit|textsf|texttt|mathbf|mathrm|mathit|mathsf|mathtt|operatorname)\s*\{([^{}]*)\}"
)
_WS_RE = re.compile(r"\s+")


def _normalize_math_text(s: str) -> str:
    for _ in range(4):  # unwrap a few nesting levels, innermost first
        unwrapped = _TEXT_WRAP_RE.sub(r"\1", s)
        if unwrapped == s:
            break
        s = unwrapped
    for pattern, repl in _REL_SUBS:
        s = pattern.sub(repl, s)
    s = _TEXT_STRIP_RE.sub("", s)
    return _WS_RE.sub("", s)


def _normalized_text_match(solution_str: str, ground_truth: str) -> bool:
    """Last-resort literal comparison after normalising LaTeX surface syntax.

    Big-Math ground truths store variable names in plain text (``y2 < y1 <
    y3``); math_verify parses ``y2`` as ``y*2`` while the model's natural
    ``y_2`` parses as a subscripted symbol, so a correct answer can never
    match symbolically.  Comparing whitespace/subscript/brace-normalised text
    recovers exactly this formatting-variance class.  ``^`` is preserved so
    powers cannot collapse into variable names.  Additive-only: it runs after
    the strict verifiers failed, so it can turn a 0 into a 1 but never a 1
    into a 0.
    """
    pred = _extract_boxed(solution_str)
    if pred is None:
        return False
    gt = _extract_boxed(ground_truth) or ground_truth
    pred_norm, gt_norm = _normalize_math_text(pred), _normalize_math_text(gt)
    return bool(pred_norm) and pred_norm == gt_norm


# Yes/no answers across the languages Big-Math mixes in.  The ground truth is
# stored in the problem's original language (Russian olympiad answers like
# ``Выполнимо.``), while the model answers in the prompt's language (English),
# so a correct ``Yes`` can never literally match.  Both sides are reduced to a
# canonical polarity and compared; the tables are deliberately small and
# unambiguous so nothing else can enter this path.
_YES_TOKENS = {
    "yes", "yeah", "true", "possible", "feasible", "doable",
    "да", "верно", "выполнимо", "возможно",
    "是", "对", "正确", "能", "可以",
}
_NO_TOKENS = {
    "no", "false", "impossible", "infeasible", "not possible",
    "нет", "неверно", "невыполнимо", "невозможно",
    "否", "错", "错误", "不能", "不可以", "不可能",
}
# LaTeX commands/decoration stripped before the polarity lookup.
_YESNO_STRIP_RE = re.compile(r"\\[a-zA-Z]+|[{}$*_~]|[.,!;:`'\"()<>]")


def _canon_yes_no(text: str):
    """Canonical ``True``/``False`` polarity of a short yes/no-style answer,
    or None when the text is not an unambiguous polarity token."""
    cleaned = _YESNO_STRIP_RE.sub(" ", text.lower())
    cleaned = " ".join(cleaned.split())
    if cleaned in _YES_TOKENS:
        return True
    if cleaned in _NO_TOKENS:
        return False
    return None


def _yes_no_match(solution_str: str, ground_truth: str) -> bool:
    """Last-resort match for yes/no ground truths stored in another language.

    Only fires when BOTH sides normalise to a polarity token, so a wrong
    answer (``No`` vs ``Выполнимо``) still scores 0 and non-yes/no strings
    never enter this path.  Additive-only: it runs after the strict verifiers
    failed, so it can turn a 0 into a 1 but never a 1 into a 0.
    """
    pred = _extract_boxed(solution_str)
    if pred is None:
        return False
    gt = _extract_boxed(ground_truth) or ground_truth
    pred_pol, gt_pol = _canon_yes_no(pred), _canon_yes_no(gt)
    return pred_pol is not None and pred_pol == gt_pol


# Bounds for _conditional_match: it runs only on the already-failed path, and
# bails (no credit) whenever the problem is bigger than these caps.
_COND_MAX_GT_EXPRS = 4
_COND_MAX_PRED_EXPRS = 8
_COND_MAX_GT_SYMBOLS = 3
_COND_MAX_SYMBOLS = 4


def _sympy_exprs(parsed) -> list:
    exprs = []
    for e in parsed:
        if isinstance(e, tuple):  # some math_verify versions return (expr, str)
            e = e[0]
        if hasattr(e, "free_symbols"):
            exprs.append(e)
    return exprs


def _strip_unevaluated(exprs) -> list:
    """Unwrap UnevaluatedExpr literals (math_verify wraps e.g. the 1/100 from
    ``10\%`` in one); they defeat subs/evalf and structural equality.  Once
    unwrapped, held arithmetic such as ``a*(1 - 10\%)^2`` auto-evaluates."""

    import sympy as sp  # lazy; callers already guard the ImportError

    def _strip(e):
        try:
            return e.replace(lambda x: isinstance(x, sp.UnevaluatedExpr), lambda x: x.args[0])
        except Exception:
            return e

    return [_strip(e) for e in exprs]


def _dedupe_keep_order(exprs) -> list:
    """Dedupe keeping first-occurrence order.  ``dict.fromkeys`` needs hashable
    items, but a parsed matrix answer yields sympy's unhashable
    ``MutableDenseMatrix`` -- probe those with equality instead of hashing."""
    seen, unhashable, out = set(), [], []
    for e in exprs:
        try:
            if e in seen:
                continue
            seen.add(e)
        except TypeError:
            if any(e == u for u in unhashable):
                continue
            unhashable.append(e)
        out.append(e)
    return out


# math_verify's LatexExtractionConfig fails on two ground-truth shapes common
# in Big-Math prose answers, leaving the symbolic fallbacks below with a bare
# ``1`` / raw string instead of a real expression:
#   1. explicit-size delimiters (``\Big(`` / ``\bigg[`` ...), which it does not
#      recognise -- ``\left(``/``\right)`` are supported and mean the same;
#   2. a conditional bar inside a function's argument list (``l(\theta|x_{1:n})``
#      -- probability-style ``given`` notation), which it cannot tokenise.
# Rewrite both before parsing.  A no-op on strings that carry neither.
_BIG_DELIM_RE = re.compile(r"\\(?:[Bb]ig{1,2})([lr])?(?=[\(\[\{\\\|\)\]\}])")
# ``f(\theta|x_{1:n})`` -> ``f(\theta)``: drop ``|...`` up to the closing paren.
_COND_BAR_RE = re.compile(r"\|[^()]*(?=\))")


def _normalise_gt_latex(text: str) -> str:
    """Rewrite ground-truth LaTeX into a shape math_verify can parse."""

    def _delim(m: re.Match) -> str:
        side = m.group(1)
        if side is None:
            # Decide by the delimiter that follows: ( [ { open, ) ] } close, and
            # for the escaped \{ \} \| forms the char after the backslash does.
            nxt = text[m.end() : m.end() + 1]
            if nxt == "\\":
                nxt = text[m.end() + 1 : m.end() + 2]
            side = "l" if nxt in "([{" else "r"
        return "\\left" if side == "l" else "\\right"

    text = _BIG_DELIM_RE.sub(_delim, text)
    return _COND_BAR_RE.sub("", text)


def _conditional_match(solution_str: str, ground_truth: str) -> bool:
    """Last resort for ground truths left as unevaluated general formulas.

    Some prompts attach a condition ("if C exactly equals T ..."); the model
    then answers with the condition substituted (``T``, ``2T``) while the
    dataset keeps the general formula (``max(C,T)``, ``C+T``), and a strict
    comparison can never equate the two.  Credit the response when EVERY
    ground-truth expression equals some predicted expression under one
    consistent symbol identification (e.g. ``C->T``).  The reward never sees
    the prompt, so only identifications the prediction itself exhibits are
    considered, the identity map is excluded (that is the strict verifiers'
    territory), and all sizes are bounded by the ``_COND_MAX_*`` caps -- a
    narrow, cheap, additive-only fallback on the failed path.
    """
    try:
        import sympy as sp
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    except ImportError:
        return False
    response = _extract_final_response(solution_str)
    if not response:
        return False
    try:
        # parsing_timeout=None: signal-based timeouts only work in the main
        # thread, but rewards run in a worker-thread pool.  The ground truth is
        # normalised first: math_verify cannot tokenise ``\Big(`` delimiters or
        # a conditional bar in a function's arguments (``l(\theta|x_{1:n})``),
        # and would otherwise hand back a bare ``1`` for the gold.
        gt_text = _normalise_gt_latex(ground_truth)
        gt_exprs = _sympy_exprs(parse(gt_text, (LatexExtractionConfig(),), parsing_timeout=None))
        if not gt_exprs:  # datasets often keep bare LaTeX without $...$
            gt_exprs = _sympy_exprs(parse(f"${gt_text}$", (LatexExtractionConfig(),), parsing_timeout=None))
        pred_exprs = _sympy_exprs(
            parse(response, (ExprExtractionConfig(), LatexExtractionConfig()), parsing_timeout=None)
        )
    except Exception:
        return False

    def _flatten(exprs):
        # A parsed answer set {a, b} offers each element as a candidate.
        out = []
        for e in exprs:
            out.extend(e.args if isinstance(e, sp.FiniteSet) else (e,))
        return out

    gt_exprs = _strip_unevaluated(_flatten(gt_exprs))
    pred_exprs = _dedupe_keep_order(_strip_unevaluated(_flatten(pred_exprs)))
    if not (0 < len(gt_exprs) <= _COND_MAX_GT_EXPRS) or not (0 < len(pred_exprs) <= _COND_MAX_PRED_EXPRS):
        return False
    if all(isinstance(g, sp.Symbol) for g in gt_exprs):
        # A ground truth of bare symbols (a single-letter MCQ answer like "C",
        # or a lone \text{...} token parsed as one symbol) is renamed into ANY
        # single-symbol prediction by the identification search below -- pure
        # relabeling, not a prompt-condition substitution.  That turned every
        # A-E multiple-choice row into a free 1.0 (sigma={A: C} "matched" a
        # wrong C against an A gold).  Only compound expressions can exhibit a
        # substituted condition (max(C,T) -> T), so they keep this path.
        return False
    gt_symbols = sorted(set().union(*(e.free_symbols for e in gt_exprs)), key=str)
    universe = sorted(set(gt_symbols) | set().union(*(e.free_symbols for e in pred_exprs)), key=str)
    if not (0 < len(gt_symbols) <= _COND_MAX_GT_SYMBOLS) or len(universe) > _COND_MAX_SYMBOLS:
        return False
    # An expression whose gold symbols are *only renamed* between gold and
    # prediction (``w_k p(x_i|...)`` vs ``\alpha f_1(x_i) + (1-\alpha) f_2(x_i)``
    # -- the mixture log-likelihood keeps the same unknowns under different
    # names) cannot be matched by a one-symbol-at-a-time substitution: the
    # prediction's ``1-\alpha`` needs the gold's ``w_2`` to map to a *term*, not
    # a symbol.  That class is numeric-identity, not a prompt-condition
    # substitution, so it is left to ``_evaluated_gt_match``.
    for mapping in itertools.product(universe, repeat=len(gt_symbols)):
        sigma = dict(zip(gt_symbols, mapping))
        if all(sigma[s] == s for s in gt_symbols):
            continue  # identity: the strict verifiers already had their say
        try:
            matched = all(any(g.subs(sigma) == p for p in pred_exprs) for g in gt_exprs)
        except Exception:
            # subs may rebuild held expressions, e.g. an inequality chain
            # parsed with evaluate=False goes non-real (``m < 2*I``) and
            # raises TypeError -- that mapping is simply not a witness.
            continue
        if matched:
            return True
    return False


# Fixed non-integer sample points for _evaluated_gt_match: deterministic
# (rewards must be reproducible), off integers/zeros to dodge trivial roots,
# and each round assigns distinct values to the sorted free symbols.
_EVAL_ROUNDS = ((1.7, 2.9, 3.3), (4.1, 5.7, 6.3), (7.9, 8.3, 9.1))
_EVAL_RTOL = 1e-6
_EVAL_ATOL = 1e-9


def _evaluated_gt_match(solution_str: str, ground_truth: str) -> bool:
    """Last resort for ground truths stored as unevaluated formulas.

    Big-Math keeps answers like ``a(1 - 10\\%)^2``: parsing preserves the
    unevaluated tree, the rational/Float epsilon (81/100 vs 0.81) defeats
    symbolic equality, and the free symbol ``a`` defeats math_verify's
    numeric comparison -- so the correctly evaluated answer ``0.81a`` scores
    0.  Numeric equivalence at fixed sample points (Schwartz-Zippel style)
    recovers exactly this class: every ground-truth expression must equal
    some predicted expression at >=2 of 3 deterministic non-integer points.
    Bounded by the ``_COND_MAX_*`` caps, additive-only on the failed path.
    """
    try:
        import sympy as sp
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    except ImportError:
        return False
    response = _extract_final_response(solution_str)
    if not response:
        return False
    try:
        # parsing_timeout=None: signal-based timeouts only work in the main
        # thread, but rewards run in a worker-thread pool.  The ground truth is
        # normalised first: math_verify cannot tokenise ``\Big(`` delimiters or
        # a conditional bar in a function's arguments (``l(\theta|x_{1:n})``),
        # and would otherwise hand back a bare ``1`` for the gold.
        gt_text = _normalise_gt_latex(ground_truth)
        gt_exprs = _sympy_exprs(parse(gt_text, (LatexExtractionConfig(),), parsing_timeout=None))
        if not gt_exprs:  # datasets often keep bare LaTeX without $...$
            gt_exprs = _sympy_exprs(parse(f"${gt_text}$", (LatexExtractionConfig(),), parsing_timeout=None))
        pred_exprs = _sympy_exprs(
            parse(response, (ExprExtractionConfig(), LatexExtractionConfig()), parsing_timeout=None)
        )
    except Exception:
        return False
    # No Boolean filtering: relations fail float()/evalf below and self-exclude.
    gt_exprs = _strip_unevaluated(x for e in gt_exprs for x in (e.args if isinstance(e, sp.FiniteSet) else (e,)))
    pred_exprs = _dedupe_keep_order(
        _strip_unevaluated(x for e in pred_exprs for x in (e.args if isinstance(e, sp.FiniteSet) else (e,)))
    )
    if not (0 < len(gt_exprs) <= _COND_MAX_GT_EXPRS) or not (0 < len(pred_exprs) <= _COND_MAX_PRED_EXPRS):
        return False

    def _numerisable(e):
        """Reduce an expression to one whose numeric value identifies it.

        Two gold shapes defeat a plain ``evalf``:
          * an ``Equality`` (``l(\\theta) = ...``) -- numeric comparison belongs
            to the right-hand side, and the left-hand side is just the answer's
            own label, so keep the rhs;
          * an undefined-function call (``p(x_i)``, ``f_1(x_i)``) -- ``evalf``
            cannot evaluate it, so replace every call with a fresh symbol that
            encodes the function name AND its arguments (``p(x_i)`` and
            ``p(x_j)`` must stay distinct).
        The mapping from call to symbol is rebuilt per expression; the caller
        then aligns the two sides' symbols by position before comparing.
        """
        import sympy as sp  # lazy; callers already guard the ImportError

        if isinstance(e, sp.Equality):
            e = e.rhs
        # Boolean-valued leftovers (a chained relation parses as a patched
        # latex2sympy2_extended ``And``, e.g. ``x = y = 1`` or ``0 < x < 1``;
        # bare strict inequalities; ``Ne``) carry no numeric value and can
        # never match here.  They must be dropped NOW rather than left to
        # fail ``float()`` in the sampling loop: the position-aligned relabel
        # in ``_equiv`` rebuilds that patched ``And`` via ``subs``, and when
        # the relabel makes an argument trivially true (``Eq(x, y)`` with
        # ``x -> y``) sympy collapses the ``And`` to a bare relation, whose
        # unsorted-args patch-up then dies on the ``__slots__``
        # AttributeError -- killing the whole reward worker (observed in
        # production on a ``\boxed{x = y = 1}`` prediction).
        if isinstance(e, (sp.core.relational.Relational, sp.logic.boolalg.Boolean)):
            return None
        # Unevaluated Sum/Product/Integral: sympy's evalf descends into
        # euler_maclaurin for a symbolic-bounds or nested Sum and can recurse
        # until the worker THREAD's C stack overflows -- a SIGSEGV that kills
        # the whole reward worker, which try/except cannot catch (observed in
        # production on the Big-Math mixture log-likelihood ground truth
        # ``Σ_i log Σ_k w_k p(x_i|μ_k,σ²_k)``).  Exclude them here; they stay
        # the accepted out-of-scope false-negative class instead of crashing.
        if e.has(sp.Sum, sp.Product, sp.Integral):
            return None
        mapping = {}

        def _repl(node):
            if isinstance(node, sp.core.function.AppliedUndef):
                key = (str(node.func), tuple(str(a) for a in node.args))
                if key not in mapping:
                    mapping[key] = sp.Symbol(f"__f{len(mapping)}")
                return mapping[key]
            return node

        try:
            e = e.replace(lambda n: isinstance(n, sp.core.function.AppliedUndef), _repl)
        except Exception:
            return None
        return e

    gt_num = [e for e in (_numerisable(g) for g in gt_exprs) if e is not None]
    pred_num = [e for e in (_numerisable(p) for p in pred_exprs) if e is not None]
    if not gt_num or not pred_num:
        return False
    if len(set().union(*(e.free_symbols for e in gt_num + pred_num))) > _COND_MAX_SYMBOLS:
        return False

    def _equiv(g, p) -> bool:
        if g == p:
            return True
        # Coefficient matching: expand both sides and compare, monomial by
        # monomial, the numeric value of each coefficient.  Two expressions are
        # identical iff every shared monomial carries the same coefficient and
        # no monomial appears on only one side, and -- unlike a raw sampling
        # test -- this stays correct when the two sides name the same unknowns
        # differently: the predicted symbols are first mapped onto the gold's
        # by position, and a notation-only difference (``w_k p(x_i)`` vs
        # ``\alpha f_1(x_i) + (1-\alpha) f_2(x_i)``) then gives each monomial
        # (``f_1``, ``f_2``) matching coefficients on both sides.
        g_syms = sorted(g.free_symbols, key=str)
        p_syms = sorted(p.free_symbols, key=str)
        if len(g_syms) != len(p_syms):
            return False  # genuinely different unknowns
        # A bare-symbol ground truth (a single-letter MCQ answer like "C", or a
        # lone \text{...} token) must NOT be relabelled onto the prediction:
        # position-aligning A->C would "match" a wrong C against an A gold.
        # Only a compound gold expression can exhibit a notation-only
        # difference worth crediting.  Same guard as _conditional_match.
        if isinstance(g, sp.Symbol):
            return False
        try:
            p = p.subs(dict(zip(p_syms, g_syms)))
        except Exception:
            # Exotic sympy rebuild inside subs (e.g. latex2sympy2_extended's
            # patched And collapsing to a bare relation) -- a mismatch, not a
            # crash of the whole reward worker.
            return False
        try:
            g_poly = sp.Poly(sp.expand(g), *g_syms) if g_syms else None
            p_poly = sp.Poly(sp.expand(p), *g_syms) if g_syms else None
        except Exception:
            g_poly = p_poly = None  # not polynomial (e.g. has log): fall through to sampling
        if g_poly is not None and p_poly is not None:
            if set(g_poly.monoms()) != set(p_poly.monoms()):
                return False
            g_coeffs = [g_poly.coeff_monomial(m) for m in g_poly.monoms()]
            p_coeffs = [p_poly.coeff_monomial(m) for m in p_poly.monoms()]
            # Coefficients may themselves be symbolic (``1-\alpha``); compare
            # them numerically at the same fixed points used below.
            return all(_numeric_equiv(gc, pc) for gc, pc in zip(g_coeffs, p_coeffs))
        return _numeric_equiv(g, p, syms=g_syms)

    def _numeric_equiv(g, p, syms=None) -> bool:
        """Numeric identity at the fixed non-integer sample points."""
        syms = sorted(g.free_symbols | p.free_symbols, key=str) if syms is None else syms
        if not syms:
            try:
                gv = _safe_float_expr(g)
                pv = _safe_float_expr(p)
            except Exception:
                return False
            if gv is None or pv is None:
                return False
            return math.isclose(gv, pv, rel_tol=_EVAL_RTOL, abs_tol=_EVAL_ATOL)
        hits = 0
        for point in _EVAL_ROUNDS:
            subs = dict(zip(syms, point[: len(syms)]))
            try:
                gv = _safe_float_expr(g.subs(subs))
                pv = _safe_float_expr(p.subs(subs))
            except Exception:
                continue  # singular point / non-numeric; next round
            if gv is None or pv is None:
                continue
            if not math.isclose(gv, pv, rel_tol=_EVAL_RTOL, abs_tol=_EVAL_ATOL):
                return False  # provably different at a real point
            hits += 1
        return hits >= 2

    return all(any(_equiv(g, p) for p in pred_num) for g in gt_num)


# Prose ground truths ("The solution ... is given by $x = ...$, where $W$ is
# the Lambert W-function.") embed their answer in one of several $...$ segments.
# verl's math_verify wrapper wraps the WHOLE ground truth string in \boxed{...}
# before parsing, and math_verify extracts rightmost-first, so when the last
# segment is decoration the gold parses as that bare symbol (``W``) and the
# correct answer can never match.  Bounds keep the retry cheap and narrow.
_GT_LATEX_SEG_RE = re.compile(r"\${1,2}(.+?)\${1,2}", re.DOTALL)
_GT_SEG_MAX = 8
_GT_SEG_MAX_CHARS = 300


def _gt_segment_match(solution_str: str, ground_truth: str) -> bool:
    """Last resort for prose ground truths embedding several ``$...$`` segments.

    Big-Math keeps some answers as a full prose sentence with the actual answer
    in one of several inline-math segments (``The solution ... is given by
    $x = \\frac{1}{b}W(\\frac{bc}{a})$, where $W$ is the Lambert W-function.``).
    verl's math_verify wrapper wraps the WHOLE ground truth in ``\\boxed{...}``
    before parsing, and math_verify extracts rightmost-first, so when the last
    segment is decoration (``$W$``) the gold parses as that bare symbol and the
    correct answer can never match.  Re-parse the embedded math segments as the
    gold and re-run math_verify's own ``verify`` against the response's
    extracted expressions; only the RIGHTMOST substantive segment is credited
    (trailing bare-symbol decoration is skipped), so a response boxing a given
    quantity from an earlier segment cannot score.  A single-segment (or
    segment-free) ground truth is already the strict verifier's territory, and
    segments that fail to parse are simply skipped, so a currency-``$`` or
    otherwise noisy prose ground truth cannot produce spurious credit.  Bounded
    by ``_GT_SEG_MAX``/``_GT_SEG_MAX_CHARS``.  Additive-only: it runs after the
    strict verifiers failed, so it can turn a 0 into a 1 but never a 1 into a 0.
    """
    segs = [s.strip() for s in _GT_LATEX_SEG_RE.findall(ground_truth)]
    segs = [s for s in segs if 0 < len(s) <= _GT_SEG_MAX_CHARS]
    if not (2 <= len(segs) <= _GT_SEG_MAX):
        return False
    try:
        import sympy as sp
        from math_verify.grader import verify
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    except ImportError:
        return False
    response = _extract_final_response(solution_str)
    if not response:
        return False
    try:
        # parsing_timeout=None: signal-based timeouts only work in the main
        # thread, but rewards run in a worker-thread pool.
        pred_exprs = parse(response, (ExprExtractionConfig(), LatexExtractionConfig()), parsing_timeout=None)
    except Exception:
        return False
    if not pred_exprs:
        return False
    parsed_segs = []
    for seg in segs:
        try:
            golds = parse(f"${_normalise_gt_latex(seg)}$", (LatexExtractionConfig(),), parsing_timeout=None)
        except Exception:
            continue
        exprs = [g if not isinstance(g, tuple) else g[0] for g in golds]
        exprs = [g for g in exprs if hasattr(g, "free_symbols")]
        if exprs:
            parsed_segs.append(exprs)
    # Only the RIGHTMOST substantive segment may be credited.  Prose ground
    # truths list the given quantities in earlier ``$...$`` segments (``There
    # are $5$ apples and $3$ pears, so the answer is $8$``); crediting any
    # segment would award 1.0 to a response that boxes a given number instead
    # of the answer.  A trailing bare symbol is decoration (``where $W$ is the
    # Lambert W-function``), so it is skipped and the answer before it stays
    # reachable.  A segment that fails to parse cannot outrank anything.
    answer_exprs = None
    for exprs in reversed(parsed_segs):
        if all(isinstance(e, sp.Symbol) for e in exprs):
            continue
        answer_exprs = exprs
        break
    if answer_exprs is None:
        return False
    for g in answer_exprs:
        for p in pred_exprs:
            try:
                try:
                    # timeout_seconds=None: verify's default signal/process-
                    # based timeout does not work in the reward thread pool
                    # (signal.alarm is main-thread-only) -- inputs are
                    # bounded, so an unbounded compare is safe here.
                    hit = verify(g, p, timeout_seconds=None)
                except TypeError:  # older math_verify without timeout_seconds
                    hit = verify(g, p)
            except Exception:
                continue
            if hit:
                return True
    return False


# An explicit "or" separator between answer branches (``-12 \text{ or } 4``,
# ``(3,2) \text{ or } (-5,2)``).  Comma lists deliberately do NOT qualify:
# a ground truth of "1, 2" usually means BOTH values are required, while
# "X or Y" means either branch is a complete correct answer.
_OR_MARKER_RE = re.compile(r"\\text\s*\{\s*or\s*\}|\s+or\s+", re.IGNORECASE)
_OR_MAX_BRANCHES = 6


def _or_branch_match(solution_str: str, ground_truth: str) -> bool:
    """Last resort for "X or Y" ground truths when the prediction gives one branch.

    math_verify parses a multi-solution ground truth like ``-12 \\text{ or } 4``
    into a ``FiniteSet`` and the strict verifier then requires the prediction to
    reproduce the WHOLE set: a response that boxes only one correct branch
    (``4``) scores 0 -- a false negative for "either branch is correct" answers.
    When the raw ground truth carries an explicit "or" marker and parses to a
    2..``_OR_MAX_BRANCHES``-member set, credit a prediction that math_verify's
    own ``verify`` equates with any single branch.  Additive-only: it runs
    after the strict verifiers failed, so it can turn a 0 into a 1 but never a
    1 into a 0.
    """
    if not _OR_MARKER_RE.search(ground_truth):
        return False
    try:
        import sympy as sp
        from math_verify.grader import verify
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    except ImportError:
        return False
    response = _extract_final_response(solution_str)
    if not response:
        return False
    try:
        # parsing_timeout=None: signal-based timeouts only work in the main
        # thread, but rewards run in a worker-thread pool.  The ground truth is
        # parsed the way verl's math_verify wrapper presents it (wrapped in
        # \boxed{...}), so the branch set matches what the strict path saw, and
        # is normalised so ``\Big(`` / conditional-bar shapes parse at all.
        gt_text = _normalise_gt_latex(ground_truth)
        golds = _sympy_exprs(parse(f"\\boxed{{{gt_text}}}", (LatexExtractionConfig(),), parsing_timeout=None))
        if not golds:
            golds = _sympy_exprs(parse(gt_text, (LatexExtractionConfig(),), parsing_timeout=None))
        pred_exprs = _sympy_exprs(
            parse(response, (ExprExtractionConfig(), LatexExtractionConfig()), parsing_timeout=None)
        )
    except Exception:
        return False
    branches = [b for g in golds for b in (g.args if isinstance(g, sp.FiniteSet) else ())]
    if not (2 <= len(branches) <= _OR_MAX_BRANCHES) or not pred_exprs:
        return False
    for branch in branches:
        for pred in pred_exprs:
            try:
                try:
                    # timeout_seconds=None: see _gt_segment_match.
                    hit = verify(branch, pred, timeout_seconds=None)
                except TypeError:  # older math_verify without timeout_seconds
                    hit = verify(branch, pred)
            except Exception:
                continue
            if hit:
                return True
    return False


# ---------------------------------------------------------------------------
# AIME-style numeric literal match (stage-4 hard math, D34)
# ---------------------------------------------------------------------------

#: Short forms AIME-style answers take: an integer (optionally comma-grouped),
#: a decimal, or a simple fraction.  ``X\%`` is accepted as a separate unit.
_LITERAL_SIMPLE_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_LITERAL_GROUPED_INT_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+$")
_LITERAL_FRAC_SHORT_RE = re.compile(r"\\[dt]?frac\s*(\d)\s*(\d)")
_LITERAL_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_LITERAL_PERCENT_RE = re.compile(r"(?:\\%|%)\s*$")
_LITERAL_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|textrm)\s*\{([^{}]*)\}")
_LITERAL_STRIP_TOKENS = ("\\left", "\\right", "\\,", "\\!", "\\;", "\\ ", "\\quad", "\\qquad")


def _literal_fraction(token: str) -> Fraction | None:
    """One unsigned integer/decimal token -> exact Fraction, or None."""
    if not _LITERAL_SIMPLE_RE.match(token):
        return None
    try:
        return Fraction(Decimal(token)) if "." in token else Fraction(token)
    except (ArithmeticError, ValueError):
        return None


def _canonical_numeric_literal(text: str) -> tuple[Fraction, str] | None:
    """``(value, unit)`` of a plain numeric answer, or None.

    Accepted shapes are exactly the AIME-style answers the stage-4 hard-math
    builder keeps: integers (including leading zeros and thousands separators),
    decimals, simple fractions (``a/b`` or ``\\frac{a}{b}``) and the same with a
    trailing percent sign.  The unit is tracked so ``42`` and ``42\\%`` never
    compare equal (a percent ground truth has its own matcher).
    """
    s = str(text or "").strip()
    if not s:
        return None
    s = s.replace("$", "")
    for token in _LITERAL_STRIP_TOKENS:
        s = s.replace(token, "")
    s = _LITERAL_TEXT_WRAP_RE.sub(r"\1", s).strip()
    if not s:
        return None

    unit = ""
    if _LITERAL_PERCENT_RE.search(s):
        unit = "%"
        s = _LITERAL_PERCENT_RE.sub("", s).strip()
    if not s:
        return None

    # Rewrite at most a couple of *nested-free* fractions; a nested \\frac is not
    # a simple fraction and falls through to the reject path.
    for _ in range(3):
        rewritten = _LITERAL_FRAC_SHORT_RE.sub(r"\1/\2", s)
        rewritten = _LITERAL_FRAC_RE.sub(r"\1/\2", rewritten).replace(" ", "")
        if rewritten == s:
            break
        s = rewritten
    s = s.replace(" ", "")

    sign = 1
    if s.startswith("+"):
        s = s[1:]
    elif s.startswith("-"):
        sign = -1
        s = s[1:]
    if not s:
        return None
    if _LITERAL_GROUPED_INT_RE.match(s):
        s = s.replace(",", "")
    if s.count("/") > 1:
        return None
    if "/" in s:
        numerator, _, denominator = s.partition("/")
        if not numerator or not denominator:
            return None
        top, bottom = _literal_fraction(numerator), _literal_fraction(denominator)
        if top is None or bottom is None or bottom == 0:
            return None
        value = top / bottom
    else:
        value = _literal_fraction(s)
        if value is None:
            return None
    return sign * value, unit


def _numeric_literal_match(solution_str: str, ground_truth: str) -> bool:
    """Exact rational comparison of an AIME-style numeric answer (D34).

    The stage-4 hard-math domain is filtered to integer / simple-fraction
    answers precisely so this class of false negative disappears: a model's
    ``\\boxed{042}`` (AIME answers are three-digit) must equal the gold ``42``,
    ``\\boxed{1,234}`` must equal ``1234``, and ``\\dfrac{1}{2}`` / ``1/2`` /
    ``0.5`` must all compare equal.  The comparison is exact (``Fraction``), so
    ``0.333`` still never matches ``1/3`` -- that is the strict verifier's or
    ``_rounded_decimal_match``'s job, and conflating them would credit a wrong
    answer.

    Additive-only and cheap: it runs first in :func:`_math_last_resort`, after
    the strict verifier has already failed.
    """
    pred_text = _extract_boxed(solution_str)
    if pred_text is None:
        return False
    gt_text = _extract_boxed(ground_truth) or ground_truth
    pred = _canonical_numeric_literal(pred_text)
    gold = _canonical_numeric_literal(gt_text)
    if pred is None or gold is None:
        return False
    return pred == gold


def _pred_multi_valued(solution_str: str) -> bool:
    """True when the prediction parses into several candidate values.

    Two hedge shapes:
      * the answer box holds several values (``\\boxed{3, 7}`` / ``\\boxed{3 \\text{ or } 7}``);
      * the response body is a value list with no box at all (``12, 19, 24, 204`` or
        ``$12, 19, 24, 204$``): parsing yields a FiniteSet with >1 members.
    Such an answer must not be credited against a single-answer ground truth by the
    additive last-resort matchers (any-overlap hedging).
    """
    boxed = _extract_boxed(solution_str)
    text = boxed if boxed is not None else _extract_final_response(solution_str)
    if text is None or len(text) > 800:
        return False
    try:
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    except ImportError:
        return False
    # Also catch "204 \text{ (or 24)}" / plain "204 or 24" text forms that parse to a single
    # Integer because the "or" is dropped by the latex parser.
    if re.search(r"(?i)\(\s*or\b|\bor\s+[0-9-]", text):
        return True
    try:
        try:
            parsed = parse(f"${text}$", (ExprExtractionConfig(), LatexExtractionConfig()), parsing_timeout=None)
        except TypeError:
            parsed = parse(f"${text}$", (ExprExtractionConfig(), LatexExtractionConfig()))
    except Exception:
        return False
    import sympy as sp
    for e in parsed:
        if isinstance(e, tuple):
            e = e[0]
        if isinstance(e, sp.FiniteSet) and len(e.args) > 1:
            return True
    return False


def _gt_multi_branch(ground_truth: str) -> bool:
    """True when the ground truth itself is a multi-answer ('X or Y', set)."""
    if _OR_MARKER_RE.search(ground_truth):
        return True
    cand = _extract_boxed(ground_truth) or ground_truth.strip()
    try:
        from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    except ImportError:
        return False
    try:
        try:
            parsed = parse(f"${cand}$", (ExprExtractionConfig(), LatexExtractionConfig()), parsing_timeout=None)
        except TypeError:
            parsed = parse(f"${cand}$", (ExprExtractionConfig(), LatexExtractionConfig()))
    except Exception:
        return False
    import sympy as sp
    for e in parsed:
        if isinstance(e, tuple):
            e = e[0]
        if isinstance(e, sp.FiniteSet) and len(e.args) > 1:
            return True
    return False


def _math_last_resort(solution_str: str, ground_truth: str) -> bool:
    """Credit-adding fallbacks for known ground-truth format noise."""
    # Single-answer ground truth + multi-candidate prediction box is the
    # in-box hedge ("\boxed{3, 7}"): only the multi-branch ground truth
    # path (_or_branch_match) may credit one of its branches.
    if _pred_multi_valued(solution_str) and not _gt_multi_branch(ground_truth):
        return False
    return (
        _numeric_literal_match(solution_str, ground_truth)
        or _rounded_decimal_match(solution_str, ground_truth)
        or _normalized_text_match(solution_str, ground_truth)
        or _yes_no_match(solution_str, ground_truth)
        or _gt_segment_match(solution_str, ground_truth)
        or _or_branch_match(solution_str, ground_truth)
        or _conditional_match(solution_str, ground_truth)
        or _evaluated_gt_match(solution_str, ground_truth)
    )


# ---------------------------------------------------------------------------
# code
# ---------------------------------------------------------------------------


def _extract_python_solution(solution_str: str) -> str | None:
    """Mirror sandbox_fusion's code-block extraction (last ```python block)."""
    if "```python" in solution_str:
        return solution_str.split("```python")[-1].split("```")[0]
    if "```" in solution_str:
        parts = solution_str.split("```")
        if len(parts) >= 2:
            solution = parts[1]
            if "\n" in solution:
                first_line, rest = solution.split("\n", 1)
                if first_line.strip().isalpha():
                    solution = rest
            return solution
    return None


def _name_key(name: str) -> str:
    return name.replace("_", "").casefold()


def _align_callable_name(solution_str: str, ground_truth: str):
    """Rewrite ``fn_name`` when the model defined the callable under a variant name.

    The code prompt historically omitted the required function name, and models
    legitimately switch between snake_case and camelCase. Both the sandbox and
    prime_code wrappers resolve the callable by *exact* name, so a correct
    solution defining ``makeAcronym`` scores 0 when the tests expect
    ``make_acronym``.

    The rewrite is deliberately conservative: it only fires when the exact name
    is absent and either a case/underscore-insensitive match or a single
    non-``main`` top-level function exists, so an unrelated helper can never be
    silently substituted. ``class Solution`` layouts (handled natively by the
    wrapper) are left untouched. Returns ``ground_truth`` unchanged when the
    payload is not a call-based test dict.
    """
    try:
        payload = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except (json.JSONDecodeError, TypeError):
        return ground_truth
    if not isinstance(payload, dict) or not payload.get("fn_name"):
        return ground_truth
    code = _extract_python_solution(solution_str)
    if not code:
        return ground_truth
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return ground_truth
    if any(isinstance(node, ast.ClassDef) and node.name == "Solution" for node in tree.body):
        return ground_truth
    defined = [node.name for node in tree.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)]
    fn_name = payload["fn_name"]
    if not defined or fn_name in defined:
        return ground_truth
    matches = [name for name in defined if _name_key(name) == _name_key(fn_name)]
    chosen = matches[0] if len(matches) == 1 else None
    if chosen is None:
        candidates = [name for name in defined if name != "main"]
        chosen = candidates[0] if len(candidates) == 1 else None
    if chosen is None or chosen == fn_name:
        return ground_truth
    logger.info("[reasoning_rl] fn_name %r absent from solution; scoring against %r", fn_name, chosen)
    return json.dumps({**payload, "fn_name": chosen})


def _unverifiable_code_ground_truth(ground_truth) -> bool:
    """True when a code test payload cannot actually prove correctness.

    ``sandbox_fusion`` scores a case as passed whenever ``expected_output is
    None`` (that branch exists for the ``assert_case`` protocol, where the
    assertion appended to the solution is the real check).  A plain
    ``inputs``/``outputs`` payload whose outputs are null therefore awards 1.0
    to ANY solution that merely exits cleanly -- a pure "lucky guess" hole.
    Fail closed for that shape instead of trusting the verifier's default.
    """
    try:
        payload = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except (json.JSONDecodeError, TypeError):
        return False
    if not isinstance(payload, dict):
        return False
    if isinstance(payload.get("assert_case"), list):
        return False
    outputs = payload.get("outputs")
    if not isinstance(outputs, list):
        return True
    return any(output is None for output in outputs)


def _code_score(
    solution_str: str, ground_truth: str, sandbox_fusion_url, concurrent_semaphore, memory_limit_mb
) -> float:
    # ``continuous=False`` scores against EVERY stored test case.  The continuous
    # mode only runs the first 10 cases and reports their pass rate, so a solution
    # that is wrong on cases 11+ still scores 1.0 -- which lets a partially correct
    # (or "lucky") implementation look fully correct and leak into fine-tuning
    # data.  Dataset builders additionally gate on ``score >= 1.0``; that gate is
    # only meaningful when every case must pass.
    if _unverifiable_code_ground_truth(ground_truth):
        logger.warning("[reasoning_rl] code row has no usable expected outputs; scoring 0")
        return 0.0
    try:
        ground_truth = _align_callable_name(solution_str, ground_truth)
        if sandbox_fusion_url:
            from verl.utils.reward_score import sandbox_fusion

            res = sandbox_fusion.compute_score(
                sandbox_fusion_url,
                concurrent_semaphore,
                memory_limit_mb,
                solution_str,
                ground_truth,
                continuous=False,
            )
        else:
            from verl.utils.reward_score import prime_code

            res = prime_code.compute_score(solution_str, ground_truth, continuous=False)
        # Both return (score, metadata_list).
        return float(res[0])
    except Exception as e:
        logger.warning("[reasoning_rl] code verify error: %s", e)
        return 0.0


# ---------------------------------------------------------------------------
# logic
# ---------------------------------------------------------------------------


def _first_boxed_content(text: str) -> str | None:
    """Content of the FIRST \\boxed{...} with balanced braces (None when absent)."""
    m = _BOXED_RE.search(text)
    if not m:
        return None
    i = m.end()
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def _last_boxed_content(text: str) -> str | None:
    """Content of the LAST \\boxed{...} with balanced braces (None when absent)."""
    contents = _extract_all_boxed(text)
    return contents[-1] if contents else None


def _collapse_to_last_response_boxed(solution_str: str) -> str:
    """Rewrite the string so only the LAST \\boxed{} of the visible response remains.

    The answer contract is the last boxed answer the visible response commits to.
    Replacing the response body with just that box pins verification to it (the
    verifiers themselves pick the rightmost box, which now agrees with the contract,
    and scratchpad boxes from think are dropped).  When the response carries no
    boxed answer the string is returned untouched so the "Final Answer:" /
    last-line matchers keep working.
    """
    head, sep, body = solution_str.partition("</think>")
    if not sep:
        head, body = "", solution_str
    content = _last_boxed_content(body)
    if content is None:
        # No boxed answer in the visible response: strip any boxes from the think
        # block so math_verify cannot pick a scratchpad box as the final answer.
        if sep:
            head = _strip_boxed(head)
            return f"{head}{sep}\n{body}"
        return solution_str
    return f"{head}{sep}\n\\boxed{{{content}}}"


def _strip_boxed(text: str) -> str:
    """Remove every balanced \\boxed{...} occurrence from text."""
    spans = []
    for m in _BOXED_RE.finditer(text):
        i = m.end()
        depth = 1
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    spans.append((m.start(), j + 1))
                    break
    if not spans:
        return text
    out = []
    prev = 0
    for a, b in spans:
        out.append(text[prev:a])
        prev = b
    out.append(text[prev:])
    return "".join(out)


def _extract_boxed(text: str) -> str | None:
    """Return the content of the LAST \\boxed{...} with balanced braces.

    Only the visible response (after ``</think>``) is searched when a think block
    is present: boxes written inside the reasoning scratchpad must never be the
    answer the verifier compares.  Ground truths carry no ``</think>`` and are
    scanned whole.
    """
    head, sep, body = text.partition("</think>")
    if sep:
        text = body
    contents = _extract_all_boxed(text)
    return contents[-1] if contents else None


def _extract_all_boxed(text: str) -> list[str]:
    """Contents of every \\boxed{...} with balanced braces, in order."""
    contents = []
    for m in _BOXED_RE.finditer(text):
        i = m.end()
        depth = 1
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    contents.append(text[i:j])
                    break
    return contents


def _strip_fences(s: str) -> str:
    """Unwrap a markdown fenced code block (```lang\\n...```) around an answer.

    Several SynLogic tasks (skyscraper_puzzle, zebra_puzzle) require the final
    answer inside a ```python / ```json block; models also wrap <answer>-tag
    content in fences on their own. The fence is container, not content.
    """
    s = s.strip()
    m = _FENCED_BLOCK_RE.fullmatch(s)
    return m.group(1).strip() if m else s


def extract_logic_answer(solution_str: str) -> str | None:
    """Extract the final answer: <answer> tags, then \\boxed{}, then a
    "Final Answer: ..." / "The answer is ..." line, then the last fenced
    code block (DESIGN.md section 1 + SynLogic per-task prompt conventions).

    Last resort: the visible response itself.  Several task prompts (all of
    Reasoning Gym, plus SynLogic tasks phrased "respond with only your answer")
    ask for a bare answer, so a fully compliant generation can carry no marker
    at all: ``"<think>...</think>\\n\\n6"``.  Returning the body instead of
    ``None`` there is what keeps such answers scoreable; a body with extra prose
    still fails the comparison it is fed into, so this adds recall, not credit.
    """
    matches = _ANSWER_TAG_RE.findall(solution_str)
    if matches:
        return _strip_fences(matches[-1])
    boxed = _extract_boxed(solution_str)
    if boxed is not None:
        return boxed.strip()
    tail = solution_str[-2000:]  # the final line is what matters; bound the scan
    matches = _FINAL_ANSWER_RE.findall(tail)
    if matches:
        return _strip_fences(matches[-1].strip().rstrip("."))
    blocks = _FENCED_BLOCK_RE.findall(tail)
    if blocks:
        return blocks[-1].strip()
    boards = _BOARD_RE.findall(solution_str)
    if boards:
        return boards[-1].strip()
    body = solution_str.partition("</think>")[2].strip()
    return body or None


def _normalise_text(s: str) -> str:
    s = s.strip()
    # Strip markdown emphasis/backticks — prompts such as web_of_lies ask for
    # 'The answer is **yes, no**' and the stars are presentation, not content.
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = s.strip().strip('"').strip("'")
    # LaTeX font/text wrappers are presentation too (the same normalisation the
    # math domain applies): a logic answer boxed as \text{cucumber, ...} must
    # compare equal to the bare ground truth.
    for _ in range(4):  # unwrap a few nesting levels, innermost first
        unwrapped = _TEXT_WRAP_RE.sub(r"\1", s)
        if unwrapped == s:
            break
        s = unwrapped
    # Inline LaTeX spacing: \ , \, \; \: are spaces (\! a negative space) --
    # unlike the math domain, whitespace stays significant here, so the
    # spacing commands map to a plain space instead of vanishing.
    s = re.sub(r"\\[,;: ]", " ", s)
    s = s.replace("\\!", "")
    s = re.sub(r"\s+", " ", s)
    return s.casefold()


def _loose_token_form(s: str) -> str:
    """Canonical form insensitive to separator spacing and inner quotes.

    Fixes two systematic false negatives against SynLogic ground truths:
      - gt "A,C,D,E" vs natural model output "A, C, D, E" (boolean_expressions,
        calcudoko row separators);
      - gt "[[WORD]]" vs prompt-example-compliant "[['WORD']]" (cipher): the
        quoted form parses, the bare-word ground truth never does, so text
        comparison is the only path and must ignore the quotes.
    Whitespace *between* tokens is preserved ("1 2 3" != "123").
    """
    s = _normalise_text(s)
    s = re.sub(r"\s*([,\[\]\(\)\{\}:;])\s*", r"\1", s)
    return s.replace('"', "").replace("'", "")


# An answer nested hundreds of levels deep (a policy emitting a long run of "[")
# parses fine but then blows the C stack inside the recursive comparison and
# repr() paths below. Refusing it at parse time keeps every downstream consumer
# iterative-safe; the flat text comparison still gets its say, so identical
# deep answers still match.
_MAX_STRUCTURE_DEPTH = 64


def _too_deep(obj, limit: int = _MAX_STRUCTURE_DEPTH) -> bool:
    """True when ``obj`` nests deeper than ``limit`` (iterative, no recursion)."""
    stack = [(obj, 1)]
    while stack:
        value, depth = stack.pop()
        if depth > limit:
            return True
        if isinstance(value, list | tuple):
            stack.extend((item, depth + 1) for item in value)
        elif isinstance(value, dict):
            stack.extend((item, depth + 1) for item in value.values())
    return False


def _parse_structured(s: str):
    """Best-effort parse of an answer into a Python object (grids, tuples,
    lists, numbers). Returns None when it only parses to a plain string —
    that case is covered by text comparison instead."""
    s = s.strip()
    for parser in (ast.literal_eval, json.loads):
        try:
            obj = parser(s)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if not isinstance(obj, str):
            return None if _too_deep(obj) else obj
    return None


def _structured_equal(a, b, tol: float = 1e-6) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int | float) and isinstance(b, int | float):
        try:
            return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
        except (OverflowError, ValueError):
            # ``float()`` refuses an integer beyond ~1e308 (OverflowError). Such a
            # literal is not "un-equal", it is simply unordered by ``isclose``:
            # fall through to the text comparison so two identical huge integers
            # still match instead of killing the reward worker.
            pass
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_structured_equal(x, y, tol) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_structured_equal(a[k], b[k], tol) for k in a)
    return _loose_token_form(str(a)) == _loose_token_form(str(b))


# Tasks whose answer is an unordered collection of coordinates, dominos or
# (person, item) pairs -- both sides are canonicalised (recursively sorted)
# before the structural compare so collection ordering never decides the reward.
# Enigmata's hitori/kakurasu/light_up/minesweeper are coordinate sets too: the
# official verifiers compare them as Python sets, while the generators store
# them in an arbitrary order.
_UNORDERED_COLLECTION_TASKS = frozenset(
    {
        "minesweeper",
        "norinori",
        "star_placement_puzzle",
        "goods_exchange",
        "hitori",
        "kakurasu",
        "light_up",
    }
)

# SynLogic tasks whose answer is an arithmetic expression: the prompt asks for it
# wrapped in [[...]] and the generator's own spacing ("9 +6 -7 +(6 %5)") differs
# from anything a model writes ("9+6-7+(6%5)"), so whitespace is not content.
_WHITESPACE_FREE_TASKS = frozenset({"math_path"})


def _canon_unordered(obj):
    """Normalise tuples to lists and sort (bottom-up) any list whose elements
    are all lists. Applied only to _UNORDERED_COLLECTION_TASKS answers — never to
    grids, where row/column order is the answer."""
    if isinstance(obj, dict):
        return {k: _canon_unordered(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        items = [_canon_unordered(x) for x in obj]
        if items and all(isinstance(x, list) for x in items):
            items.sort(key=json.dumps)
        return items
    return obj


def _parse_grid_matrix(text: str) -> list[list[int]] | None:
    """Parse a rectangular integer grid, or return None if ``text`` is not one.

    Three answer conventions appear in the logic domain: a nested list
    (``"[[1, 2], [3, 4]]"``, the ARC-style model output), an Enigmata ground
    truth stored as space/newline separated text (``"1 2\\n3 4"``), and the
    ``"[[1 2,3 4]]"`` form the SynLogic calcudoko/futoshiki prompts *mandate*
    (cells separated by spaces, rows by commas, one outer bracket pair).  All
    three become the same matrix here so the comparison is format-agnostic;
    non-numeric grids (star_battle/star placement) return None and fall through
    to the text path.
    """
    s = text.strip()
    if not s:
        return None
    obj = _parse_structured(s)
    if obj is not None:
        if not isinstance(obj, list) or not obj:
            return None
        rows = obj if all(isinstance(r, list | tuple) for r in obj) else [obj]
        try:
            # Cells must be INTEGRAL numbers.  ``int()`` alone truncates
            # (``[[1.7, 2]]`` would become ``[[1, 2]]`` and match a gold grid)
            # and would read JSON ``true``/``false`` as 1/0 -- both credit a
            # wrong answer, so a non-integral or boolean cell is not a grid.
            grid: list[list[int]] = []
            for row in rows:
                cells = []
                for cell in row:
                    if isinstance(cell, bool) or not isinstance(cell, int | float):
                        raise ValueError("non-numeric grid cell")
                    if isinstance(cell, float) and not cell.is_integer():
                        raise ValueError("non-integral grid cell")
                    cells.append(int(cell))
                grid.append(cells)
            return grid
        except (TypeError, ValueError, OverflowError):
            # ``ast``/``json`` decode ``1e999`` and ``Infinity`` to a non-finite
            # float, which is not a grid cell and which ``int()`` refuses with
            # OverflowError (nan raises ValueError).  Not a grid: fall through
            # to the text paths instead of killing the reward worker.
            return None
    if s.startswith("[[") and s.endswith("]]") and len(s) > 4:
        # "[[1 2 3,4 5 6]]" -> [[1, 2, 3], [4, 5, 6]]; non-numeric wrappers
        # (cipher, wordscapes) drop through to the text path.
        try:
            wrapped = [[int(c) for c in row.split()] for row in s[2:-2].split(",") if row.strip()]
        except ValueError:
            return None
        return wrapped or None
    rows = [row.strip() for row in s.splitlines() if row.strip()]
    if not rows:
        return None
    grid: list[list[int]] = []
    for row in rows:
        cells = [c for c in re.split(r"[,\s]+", row) if c]
        try:
            grid.append([int(c) for c in cells])
        except ValueError:
            return None
    return grid or None


def _unwrap_answer_container(text: str) -> str | None:
    """Extract the answer from a wrapper object some prompts mandate.

    ``buggy_tables`` requires the response to be ``{"result": [{"answer": X}]}``
    (a Markdown JSON block) while ground_truth stores the bare ``X``, so a
    perfectly correct response would otherwise never match.  Returns the inner
    answer rendered as text, or None when ``text`` is not such a container.
    """
    obj = _parse_structured(text)
    if not isinstance(obj, dict):
        return None
    if "answer" in obj:
        values = [obj["answer"]]
    elif isinstance(obj.get("result"), list):
        values = [r["answer"] for r in obj["result"] if isinstance(r, dict) and "answer" in r]
    elif isinstance(obj.get("result"), dict) and "answer" in obj["result"]:
        values = [obj["result"]["answer"]]
    else:
        return None
    if not values:
        return None
    rendered = [v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) for v in values]
    return rendered[0] if len(rendered) == 1 else json.dumps(rendered, ensure_ascii=False)


def _unwrap_double_brackets(text: str) -> str | None:
    """Return the inner text of a prompt-mandated ``[[...]]`` wrapper, else None."""
    s = text.strip()
    if len(s) > 4 and s.startswith("[[") and s.endswith("]]"):
        return s[2:-2].strip()
    return None


def _wrapper_tolerant_match(prediction: str, ground_truth: str, task: str | None) -> bool:
    """Last-resort comparison against prompt-mandated answer wrappers.

    Every branch here runs only after the plain comparisons failed, so it can
    add credit but never remove it.
    """
    inner = _unwrap_answer_container(prediction)
    if inner is not None and logic_answer_match(inner, ground_truth, task, _depth=1):
        return True
    inner = _unwrap_double_brackets(prediction)
    if inner is not None:
        if _loose_token_form(inner) == _loose_token_form(ground_truth):
            return True
        if task in _WHITESPACE_FREE_TASKS and re.sub(r"\s+", "", inner) == re.sub(r"\s+", "", ground_truth):
            return True
    return False


def logic_answer_match(prediction: str | None, ground_truth: str, task: str | None = None, _depth: int = 0) -> bool:
    """Normalised comparison shared by all logic_* verifiers."""
    if prediction is None:
        return False
    pred_norm = _normalise_text(prediction)
    gt_norm = _normalise_text(ground_truth)
    if not gt_norm:
        return False
    if pred_norm == gt_norm:
        return True
    # Numeric fast path (handles "42" vs "42.0").  The comparison is EXACT:
    # a relative tolerance here would credit a wrong value whose magnitude is
    # large enough to hide the difference (``1000000.5`` vs ``1000000`` under
    # ``rel_tol=1e-6``), and every numeric answer in these domains is a single
    # literal, not a computed float.  Non-numeric forms raise and fall through.
    try:
        return float(pred_norm) == float(gt_norm)
    except (ValueError, OverflowError):
        pass
    # Structural path (grids / lists; SynLogic arc_agi answers are nested lists
    # whose ground truth we serialised with json.dumps at data prep time).  A
    # mismatch falls through: the text/matrix paths below must still get a say.
    pred_obj = _parse_structured(prediction)
    gt_obj = _parse_structured(ground_truth)
    if pred_obj is not None and gt_obj is not None:
        if task in _UNORDERED_COLLECTION_TASKS:
            if _structured_equal(_canon_unordered(pred_obj), _canon_unordered(gt_obj)):
                return True
        elif _structured_equal(pred_obj, gt_obj):
            return True
    # Grid path: a nested-list answer and a space/newline separated grid ground
    # truth ("[[1, 2], [3, 4]]" vs "1 2\n3 4") are the same answer written
    # differently.  Only a match short-circuits; a mismatch falls through so the
    # whitespace-insensitive text path can still accept flat-grid answers.
    pred_grid = _parse_grid_matrix(prediction)
    gt_grid = _parse_grid_matrix(ground_truth)
    if pred_grid is not None and gt_grid is not None and pred_grid == gt_grid:
        return True
    # Loose text path: separator-spacing / inner-quote insensitive comparison
    # ("A, C, D, E" vs "A,C,D,E"; "[['WORD']]" vs "[[WORD]]").
    if _loose_token_form(prediction) == _loose_token_form(ground_truth):
        return True
    # Prompt-mandated [[...]] / {"result": [...]} wrappers (math_path,
    # buggy_tables) are presentation, not content: peel one layer and retry.
    return _depth == 0 and _wrapper_tolerant_match(prediction, ground_truth, task)


def _logic_score(
    solution_str: str, ground_truth: str, data_source: str | None = None, extra_info: dict | None = None
) -> float:
    try:
        payload = json.loads(ground_truth)
        if isinstance(payload, dict):
            answer = payload.get("answer")
            task = payload.get("task")
            meta = payload.get("meta")
        else:
            answer, task, meta = payload, None, None
    except (ValueError, TypeError):
        # ValueError covers JSONDecodeError *and* the plain ValueError CPython
        # raises for an integer literal past ``sys.get_int_max_str_digits()``;
        # both mean "this ground truth is not the JSON payload we expect".
        answer, task, meta = ground_truth, None, None
    if answer is None:
        return 0.0
    prediction = extract_logic_answer(solution_str)
    # Enigmata tasks whose answer carries task-specific semantics (arithmetic
    # expressions, maze paths, stack simulation) are verified by the dedicated
    # module; it returns None for everything it does not own.
    if data_source is not None and data_source.startswith("logic_enigmata"):
        verdict = verify_enigmata(prediction, answer, task, meta)
        if verdict is not None:
            return 1.0 if verdict else 0.0
    # Strip the "The answer is: ..." scaffolding several Enigmata answers carry
    # before the generic normalised comparison.
    if logic_answer_match(prediction, strip_prose_prefix(str(answer)), task):
        return 1.0
    # Reasoning Gym stores one canonical answer per puzzle, but countdown /
    # word_ladder / shortest_path accept many equivalent answers; only a
    # string-match failure is worth the (regeneration) cost of asking the
    # library's own task verifier, and it can only add credit here.
    if data_source is not None and data_source.startswith("logic_reasoning_gym"):
        if verify_reasoning_gym(prediction, answer, task, seed_from_extra_info(extra_info)) is True:
            return 1.0
    return 0.0


# ---------------------------------------------------------------------------
# instruction-following (Nemotron-RL-instruction_following)
# ---------------------------------------------------------------------------


def _extract_final_response(solution_str: str) -> str:
    """Return the user-facing response body (everything after </think>).

    The stage-1 format gate guarantees a single closed think block, so there
    the partition always succeeds.  A string WITHOUT a think block -- e.g. the
    bare ``\\boxed{...}`` the hallucination dispatcher's ``math_match``
    synthesizes from an already-extracted answer -- is all visible answer, so
    the whole string is returned; returning an empty body silently disabled
    every last-resort matcher that parses the response (``_gt_segment_match``,
    ``_or_branch_match``, ``_conditional_match``, ``_evaluated_gt_match``) on
    that path.  Constraints apply to the visible answer only, not to internal
    reasoning.
    """
    head, sep, body = solution_str.partition("</think>")
    return (body if sep else head).strip()


def _if_score(solution_str: str, ground_truth: str) -> float:
    """Verify the final response against the IF constraint list.

    ground_truth is the JSON string written by ``if_adapter.py`` (stage 4) /
    ``to_parquet_if.py`` (stage 1)::

        {"constraints": [{"id": "<category>:<type>", "kwargs": {...}}, ...],
         "grading_mode": "binary" | "fraction"}

    ``binary`` (the default when the key is absent) is the NeMo-Gym / IFBench
    convention: 1.0 iff EVERY constraint passes.  ``fraction`` is the stage-4
    opt-in graded variant (passed / total), for runs where the all-or-nothing
    signal is too sparse; an unevaluable constraint still counts as failed in
    both modes, so a malformed ground truth can never inflate the score.
    """
    try:
        from examples.reasoning_rl.reward.if_verifier import verify_instructions
    except ImportError:
        # Fallback when run as a plain module without the repo on sys.path.
        import os
        import sys

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from if_verifier import verify_instructions

    try:
        payload = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except (ValueError, TypeError):
        logger.warning("[reasoning_rl] if ground_truth is not valid JSON")
        return 0.0
    if isinstance(payload, dict):
        constraints = payload.get("constraints", [])
        grading_mode = str(payload.get("grading_mode", "binary")).strip().lower()
    elif isinstance(payload, list):
        constraints = payload
        grading_mode = "binary"
    else:
        constraints = []
        grading_mode = "binary"
    if not isinstance(constraints, list) or not constraints:
        return 0.0
    response = _extract_final_response(solution_str)
    if not response:
        return 0.0
    score, follow = verify_instructions(response, constraints)
    if grading_mode == "fraction" and follow:
        score = sum(follow) / len(follow)
    return float(score)


# ---------------------------------------------------------------------------
# repetition penalty
# ---------------------------------------------------------------------------

# Degenerate loops (the same block pasted over and over) can still carry the
# right answer -- e.g. a repeated <answer> fence whose last copy is correct --
# and would otherwise collect full credit.  A single word n-gram occurring
# more than ``_rep_threshold(len)`` times marks the trajectory as a death loop;
# every ``_REP_STEP_PER`` occurrences past the threshold cost ``_REP_STEP``,
# penalties from several looped n-grams add up, and ``_repetition_adjusted``
# floors the final score at ``_REP_FLOOR``.  Applied to every returned score,
# including format-gate and verifier-crash zeros: a degenerate sample deserves
# the penalty regardless of correctness.
#
# The threshold is length-scaled: a fixed count cannot separate a death loop
# from normal discourse once the response-length curriculum reaches 16k-24k
# tokens -- connective reasoning phrases ("if the first person is", "the
# answer is") naturally occur 20-40 times across ~10k words, so a flat 15
# mis-scored verbose-but-legitimate responses negative.  The threshold is
# therefore ``max(_REP_MIN_COUNT, total // _REP_RATIO)``: short texts keep
# the original absolute floor (calibrated on death loops, not prose), long
# texts only get charged when one n-gram occupies >1/_REP_RATIO of all
# n-gram positions -- the signature of a loop, not of verbose reasoning.
_REP_NGRAM = 5
_REP_MIN_COUNT = 15
_REP_RATIO = 50
_REP_STEP = 0.1
_REP_STEP_PER = 10
_REP_FLOOR = -1.0
# --- degenerate-loop handling (D34) -----------------------------------------------------------
# The n-gram penalty above is unbounded and sequence-level: a *correct* answer wrapped in a
# "Wait ... Wait" death loop scores 1.0 - penalty and floors at -1.0, i.e. BELOW a clean wrong
# answer (0.0). GRPO then teaches "commit early, even if wrong" instead of "do not loop", and the
# -1 advantage is broadcast over every token of a 20k-token trajectory, so it cannot localise the
# loop either. Loop rows now get one fixed, bounded deduction instead, which keeps the ordering
# correct > correct+loop > clean wrong > wrong+loop. Env-tunable; 0 disables the special case.
_LOOP_PENALTY = float(os.getenv("VERL_LOOP_PENALTY", "0.25"))
# A death loop that still ends on the right answer is usually *productive*: on the s80 val set,
# 26/240 samples recovered a wrong first \boxed{} into a correct final one, while 1/240 lost a
# correct first answer to a later re-box. Charging the full loop penalty to those recoveries
# teaches "commit early, even if wrong" — the exact behaviour the D34 block below was written to
# avoid. So the deduction is split: a looped-but-correct rollout pays a small toll, a looped-wrong
# one keeps the full charge. Ordering stays correct > correct+loop > clean wrong > wrong+loop.
# NB (2026-12-19): defaults match exp2_env.sh and the Ray cluster is multi-node/never restarted,
# so env forwarding is not reliable — the code defaults are the source of truth.
_LOOP_PENALTY_CORRECT = float(os.getenv("VERL_LOOP_PENALTY_CORRECT", "0.08"))
_LOOP_POS_FLOOR = float(os.getenv("VERL_LOOP_POS_FLOOR", "0.05"))
_LOOP_MIN_REPEAT = int(os.getenv("VERL_LOOP_MIN_REPEAT", "12"))
# Tightened 2026-12-10: the 12x rule let the policy migrate from "Wait Wait …" to
# "**Final Final Final Final Final Final Answer:**" — 6–11 single-word repeats separated by markdown,
# just under every threshold, while the detector-independent repetition signals stayed flat. These
# knobs catch that shape: markup-stripped single-word runs of 6+, and a 20-word shingle that repeats
# 6+ times covering >= 2 % of the answer.
_LOOP_WORD_RUN = int(os.getenv("VERL_LOOP_WORD_RUN", "6"))
_LOOP_SHINGLE_N = int(os.getenv("VERL_LOOP_SHINGLE_N", "20"))
_LOOP_SHINGLE_MIN = int(os.getenv("VERL_LOOP_SHINGLE_MIN", "6"))
_LOOP_SHINGLE_COV = float(os.getenv("VERL_LOOP_SHINGLE_COV", "0.02"))
# Length-dependent charge for a WRONG looping rollout. Repetition inside a <10k-char attempt is
# degenerate (the model is stuck early); inside a >10k one it is usually the normal "Wait, let me
# check" grinding that hard AIME problems need. Charging both at 0.5 taught the policy to stop
# thinking: the >25k band went from 13 % floored to 43 % floored while its accuracy fell 17 % → 10 %.
_LOOP_PENALTY_LONG = float(os.getenv("VERL_LOOP_PENALTY_LONG", "0.08"))
_LOOP_SHORT_CHARS = int(os.getenv("VERL_LOOP_SHORT_CHARS", "10000"))
_MARKUP_TRIM = "*#_$`>~|-–—'\"()[]{}:;,.!?\\/"


def _loop_token(tok: str) -> str:
    """Normalise a token for repetition comparison: drop markdown/punctuation noise so
    ``**Final**`` == ``Final`` == ``(final)``."""
    t = tok.strip(_MARKUP_TRIM)
    return t.lower()


def _find_loop_start(text: str) -> int | None:
    """Char offset where a degenerate repetition run starts, or None.

    Four shapes are caught (all after markup normalisation, so bold/LaTeX decoration cannot hide a
    repeat):
      * the same short word/phrase repeated >= ``_LOOP_MIN_REPEAT`` times in a row;
      * the same word repeated >= ``_LOOP_WORD_RUN`` times in a row;
      * the same 2..12-word n-gram repeated 6+ times back-to-back;
      * one ``_LOOP_SHINGLE_N``-word shingle occurring ``_LOOP_SHINGLE_MIN``+ times and covering at
        least ``_LOOP_SHINGLE_COV`` of the answer.
    Ordinary "wait, let me check" self-correction stays below all of these.
    """
    words = list(re.finditer(r"\S+", text))
    if len(words) < 6:
        return None
    toks = [_loop_token(w.group()) for w in words]
    starts: list[int] = []
    # 1) single token repeated (raw count, kept for backwards compatibility)
    run = 1
    for i in range(1, len(words)):
        if words[i].group() == words[i - 1].group():
            run += 1
            if run == _LOOP_MIN_REPEAT:
                starts.append(words[i - run + 1].start())
        else:
            run = 1
    # 2) same normalised word repeated (markup-insensitive, lower threshold)
    run = 1
    for i in range(1, len(toks)):
        if toks[i] and toks[i] == toks[i - 1]:
            run += 1
            if run == _LOOP_WORD_RUN:
                starts.append(words[i - run + 1].start())
        else:
            run = 1
    # 3) n-gram repeated
    for n in range(2, 13):
        if len(toks) < n * 6:
            break
        i = 0
        while i + n * 6 <= len(toks):
            span = toks[i: i + n]
            rep = 1
            j = i + n
            while j + n <= len(toks) and toks[j: j + n] == span:
                rep += 1
                j += n
            if rep >= 6:
                starts.append(words[i].start())
                i = j
            else:
                i += 1
    # 4) (removed) a 20-word-shingle coverage rule was tried and rejected: it flagged 54 % of the
    #    *correct* samples at step 60 because answers legitimately repeat "Final Answer: \boxed{X}"
    #    boilerplate several times. Back-to-back repeats are already covered by rule 3.
    return min(starts) if starts else None


def _rep_threshold(total_ngrams: int) -> int:
    return max(_REP_MIN_COUNT, total_ngrams // _REP_RATIO)


def _repetition_penalty(text: str) -> float:
    """Death-loop penalty in points: excess occurrences of any word n-gram past
    ``_rep_threshold`` are summed across all looped n-grams, and every full
    ``_REP_STEP_PER`` of them costs ``_REP_STEP``."""
    words = text.split()
    if len(words) < _REP_NGRAM + _REP_MIN_COUNT:  # too short to loop past the threshold
        return 0.0
    counts = Counter(zip(*(words[i:] for i in range(_REP_NGRAM))))
    threshold = _rep_threshold(len(words) - _REP_NGRAM + 1)
    excess = sum(count - threshold for count in counts.values() if count > threshold)
    return _REP_STEP * (excess // _REP_STEP_PER)


# Multi-box penalty (2026-12-19): a response that boxes several answers in the visible
# response is answer-flipping ("Final Final Answer: \\boxed{26} ... \\boxed{27}").  Verification
# takes the LAST response box; this adds a linear charge per EXTRA box occurrence (duplicates
# included -- "the answer is always the same \\boxed{X}" spam is still noise), floored strictly
# ABOVE a wrong trajectory (0.0) so boxing many answers can never score worse than a clean
# wrong one.  Hardcoded: the Ray cluster is never restarted, so env forwarding is not reliable.
# Response-segment thinking penalty (2026-12-20): the visible response after </think> must be
# just the answer.  When the model is still deliberating there ("Wait No. ...", "Hmm ...",
# "Let me ...", "Actually ..."), the response has leaked thinking; charge a fixed deduction so
# the last box is a commitment, not another scratchpad.  Markers are searched only after
# removing ```code``` fences (HumanEval answers are code) and \\boxed{...} spans, so a plain
# answer or a code block never triggers it.  Hardcoded like the other reward knobs.
_RESPONSE_THINK_PENALTY = 0.2
_RESPONSE_THINK_MARKER_RE = re.compile(
    r"\bwait\b|\bhmm+\b|\bhold\s+on\b|\boops\b|\bi\s+give\s+up\b"
    r"|\bi'?m\s+stuck\b|\bi\s+am\s+stuck\b|\bi\s+don['’]?t\s+know\b|\bnot\s+sure\b"
    r"|\bplaceholder\b|\bfinal\s+guess\b|\blet\s+me\b",
    re.IGNORECASE,
)


def _response_has_thinking(solution_str: str) -> bool:
    """True when the visible response (after </think>) still contains thinking markers."""
    head, sep, body = solution_str.partition("</think>")
    if not sep:
        body = solution_str
    cleaned = re.sub(r"```.*?```", " ", body, flags=re.S)
    cleaned = _strip_boxed(cleaned)
    return bool(_RESPONSE_THINK_MARKER_RE.search(cleaned))


_MULTI_BOX_PENALTY = 0.1
_MULTI_BOX_POS_FLOOR = 0.50

# Reward bands (2026-12-21, rev 3): THREE bands, and the two non-correct bands are FLAT
# CONSTANTS — no internal penalty of any kind.
#
# Why flat: GRPO normalises advantage inside each prompt group: adv = (r - mean)/std.  If wrong
# (or abstain) rows carry different scores, the group mean can fall inside the wrong-band range:
# e.g. 1 correct at 0.50 + 15 wrong spanning [-0.08,-0.02] -> mean = (0.5-1.2)/16 = -0.044, so
# the wrong row at -0.02 (above the mean) gets a POSITIVE advantage and the gradient is pulled
# toward that wrong behaviour.  Same in an all-wrong group (all rows wrong -> mean is inside the
# wrong band -> the least-penalised wrong rows get positive advantage).  With a single constant
# per non-correct band:
#   * any group with >= 1 correct row: mean > every non-correct value (since c_min=0.50 > 0.0 >
#     -0.02 and the mean of the group is a convex combination that includes a 0.50 row) ->
#     every non-correct row gets NEGATIVE advantage, every correct row POSITIVE;
#   * a group with no correct row: all rows share the same constant -> std = 0 -> adv = 0 ->
#     no gradient at all.
# Do NOT add per-row penalties inside the abstain / wrong bands: that re-opens the hole above.
#
#   CORRECT  [0.50, 1.00]  verifier score > 0.  Inside: loop -0.08, each extra \\boxed{} -0.10,
#                          response-segment thinking leak -0.20, group-relative length
#                          (correct rows only, applied in trainer) up to -0.30; floor 0.50.
#   ABSTAIN  0.00          finished </think>, no committed answer (honest "I cannot solve it").
#   WRONG   -0.02          committed a wrong answer, or no </think> at all (hit the token cap).
_CORRECT_FLOOR = 0.50
_ABSTAIN_SCORE = 0.00
_ABSTAIN_DEGEN_PENALTY = 0.01
_ABSTAIN_FLOOR = -0.01
_WRONG_SCORE = -0.02
_LONG_DIGIT_RUN_RE = re.compile(r"\d{40,}")


def _committed_answer(body: str) -> bool:
    """True when the visible response commits to a concrete answer.

    Commitment = a \\boxed{} / <answer> / fenced block, or any non-trivial answer text that does
    not read like an explicit abstention ("I cannot solve this", "I give up", ...).  A bare answer
    (e.g. a maze digit sequence) counts as committed; an empty or abstention-only response does not.
    """
    if _extract_all_boxed(body):
        return True
    if re.search(r"<answer>", body):
        return True
    if "```" in body:
        return True
    if _ABSTAIN_TEXT_RE.search(body):
        return False
    return bool(re.search(r"\w", body))


_ABSTAIN_TEXT_RE = re.compile(
    r"(cannot|can'?t|can\s+not|unable\s+to)\s+(solve|determine|figure|compute|answer|find)"
    r"|\bi\s+(do\s+not|don'?t|do\s+n[o']t)\s+know\b|\bgive\s+up\b|\bno\s+answer\b",
    re.IGNORECASE,
)


def _wrong_band_score(solution_str: str) -> float:
    """Score for any non-correct (base 0) row.

    Wrong (committed answer that scored 0, or no </think> at all) -> flat -0.02, no internal
    distinction: a spread inside the wrong band lets the group mean fall inside that spread and
    hands a positive advantage to the "least bad" wrong row (see the band comment above).
    Abstain (finished </think>, no committed answer) may be internally distinguished by a tiny
    degeneracy tune: clean 0.00, loop / 40+ digit run -0.01 (bounded so 15*0.01 < 0.50 keeps the
    group mean above every abstain value whenever a correct row exists).
    """
    head, sep, body = solution_str.partition("</think>")
    if sep and not _committed_answer(body):
        loop = _find_loop_start(solution_str) is not None or _repetition_penalty(solution_str) > 0
        digits = _LONG_DIGIT_RUN_RE.search(solution_str) is not None
        pen = _ABSTAIN_DEGEN_PENALTY if (loop or digits) else 0.0
        return max(_ABSTAIN_SCORE - pen, _ABSTAIN_FLOOR)
    return _WRONG_SCORE


def _response_distinct_boxed(solution_str: str) -> int:
    """Number of distinct \\boxed{} contents in the visible response (after </think>)."""
    head, sep, body = solution_str.partition("</think>")
    if not sep:
        body = solution_str
    seen = {c.strip() for c in _extract_all_boxed(body)}
    seen.discard("")
    return len(seen)


def _response_boxed_count(solution_str: str) -> int:
    """Total \\boxed{} occurrences in the visible response (including duplicates)."""
    head, sep, body = solution_str.partition("</think>")
    if not sep:
        body = solution_str
    return len(_extract_all_boxed(body))


def _repetition_adjusted(solution_str: str, score: float, penalty_scale: float = 1.0) -> float:
    """Reward bands (2026-12-21, rev 3): three bands, non-correct bands are FLAT constants.

        CORRECT  [0.50, 1.00]   base score > 0 (verifier says the answer is right)
        ABSTAIN  0.00           finished </think>, no answer committed
        WRONG   -0.02           committed an answer that scored 0, or no </think> at all

    Only the CORRECT band has in-band refinement (loop -0.08, extra \\boxed{} -0.10,
    response-segment thinking leak -0.20, 40+ digit garbage / repetition via the loop
    penalty); floor 0.50.  The ABSTAIN and WRONG bands are single constants with NO internal
    penalty: any spread inside a non-correct band lets the group mean fall inside that spread,
    which hands a positive advantage to the "least bad" non-correct row (all-wrong and
    all-abstain groups would otherwise emit gradients).  With flat non-correct bands:
      * group with >= 1 correct row -> mean strictly above every non-correct value ->
        correct rows adv > 0, every non-correct row adv < 0;
      * group with no correct row -> all rows equal -> std = 0 -> adv = 0 (no gradient).
    Non-zero negative bases (verdict penalties such as abstention / judgment_only = -1.0)
    keep their own signal untouched.

    Set ``VERL_STYLE_PENALTY_ON_WRONG=1`` to restore the old behaviour (penalty also on wrong rows).

    ``penalty_scale`` squeezes the in-band deductions of a CORRECT row (and caps
    their sum at the scaled band width).  The reasoning judge
    (``reasoning_judge.py``) passes ``< 1`` when it is enabled so its own capped
    deduction always has room above ``_CORRECT_FLOOR`` instead of being swallowed
    by it; 1.0 keeps the deductions exactly as before.
    """
    style_on_wrong = os.getenv("VERL_STYLE_PENALTY_ON_WRONG", "0") == "1"
    # only a *zero* base score is a plain wrong answer; negative bases are verdict penalties
    # (abstention/judgment_only rows return -1) and must keep their signal
    if abs(score) < 1e-9 and not style_on_wrong:
        return _wrong_band_score(solution_str)
    looped = _find_loop_start(solution_str) is not None
    if looped:
        if score > 0:
            pen = _LOOP_PENALTY_CORRECT
        elif len(solution_str) >= _LOOP_SHORT_CHARS:
            pen = _LOOP_PENALTY_LONG
        else:
            pen = _LOOP_PENALTY
    else:
        pen = _repetition_penalty(solution_str)
    if score > 0:
        # Clamping the summed deduction at the band width is equivalent to the
        # old per-item ``max(..., _CORRECT_FLOOR)`` chain (each step floored at
        # the same constant), so scale == 1.0 changes nothing.
        scale = min(1.0, max(0.0, float(penalty_scale)))
        deduction = pen
        extra = _response_boxed_count(solution_str) - 1
        if extra > 0:
            deduction += _MULTI_BOX_PENALTY * extra
        if _response_has_thinking(solution_str):
            deduction += _RESPONSE_THINK_PENALTY
        deduction = min(deduction * scale, (1.0 - _CORRECT_FLOOR) * scale)
        return max(score - deduction, _CORRECT_FLOOR)
    return max(score - pen, _REP_FLOOR)


# ---------------------------------------------------------------------------
# verifier-health counters
# ---------------------------------------------------------------------------
# A verifier bug must never be invisible: the dispatcher turns any escaping exception into
# ``score 0``, which looks exactly like a wrong answer in the training metrics. These counters
# make the failure rate per domain visible: every event is flushed to
# ``<reasoning_RL>/logs/reward_crash/reward_crash_<pid>.json`` (one file per reward worker) and a
# summary line is logged at most every ``VERL_CRASH_SUMMARY_S`` seconds, so grep'ing the trainer
# log is enough to notice a new bug class.
import time as _time

_CRASH_COUNTS: dict[str, int] = {}
_CRASH_FIRST: dict[str, float] = {}
_CRASH_LAST_SUMMARY = 0.0
_CRASH_SUMMARY_EVERY = float(os.getenv("VERL_CRASH_SUMMARY_S", "600"))
_CRASH_DIR = os.getenv(
    "VERL_CRASH_LOG_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))),
        "logs", "reward_crash",
    ),
)


def _reward_health(kind: str, data_source, exc: BaseException | None = None) -> None:
    """Count one scoring event by ``kind``/domain, then publish it (file + throttled summary)."""
    global _CRASH_LAST_SUMMARY
    domain = str(data_source or "?").split("_")[0] or "?"
    key = f"{kind}:{domain}"
    _CRASH_COUNTS[key] = _CRASH_COUNTS.get(key, 0) + 1
    _CRASH_FIRST.setdefault(key, _time.time())
    now = _time.time()
    try:
        os.makedirs(_CRASH_DIR, exist_ok=True)
        path = os.path.join(_CRASH_DIR, f"reward_crash_{os.getpid()}.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"pid": os.getpid(), "updated": now,
                       "counts": _CRASH_COUNTS, "first_seen": _CRASH_FIRST}, fh)
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 — accounting must never break scoring
        pass
    if now - _CRASH_LAST_SUMMARY >= _CRASH_SUMMARY_EVERY:
        _CRASH_LAST_SUMMARY = now
        logger.warning(
            "[reward-health] pid=%d total=%d %s%s",
            os.getpid(), sum(_CRASH_COUNTS.values()),
            " ".join(f"{k}={v}" for k, v in sorted(_CRASH_COUNTS.items())),
            "" if exc is None else f" last={kind}:{domain}:{type(exc).__name__}",
        )


# ---------------------------------------------------------------------------
# dispatcher
# ---------------------------------------------------------------------------


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    memory_limit_mb=None,
    penalty_scale=1.0,
    **kwargs,
):
    """Dispatch on the data_source prefix; always returns {"score": float}.

    The format gate runs first: generations that do not follow the Qwen3-4B
    thinking-template shape (see format_ok) score 0 without calling the
    domain verifier — this also keeps malformed code out of the sandbox.
    Unknown data_sources still raise once the response is format-compliant,
    so config errors surface instead of being silently zeroed.

    Every verifier call is additionally guarded: this function runs inside the
    rollout's thread pool, where any escaping exception aborts the whole rollout
    (the ``OverflowError`` from a ``1e999`` grid was one example). A pathological
    row or a crafted answer fails closed with a logged 0 instead.

    Every returned score is repetition-adjusted (``_repetition_adjusted``): a
    degenerate, heavily self-repeating generation loses 0.1 per 10 redundant
    n-gram occurrences past a length-scaled allowance, floored at -1 --
    repetition loops can no longer collect full credit just because the last
    copy is right.

    ``penalty_scale`` is forwarded to ``_repetition_adjusted`` so the caller (the
    mounted dispatcher, which owns the reasoning-judge switch) can reserve room
    in the correct band for the judge deduction.
    """
    if not format_ok(solution_str):
        _reward_health("format", data_source)
        # Format contract: a response without a proper <think>...</think> block is scored like a
        # wrong answer (-0.02), never like a correct one and never like an abstention (0.00).
        return {"score": _WRONG_SCORE}
    if not data_source.startswith(("math", "code", "logic", "stem", "if", "bbh")):
        _reward_health("unrouted", data_source)
        raise NotImplementedError(f"Reward function is not implemented for {data_source=}")
    try:
        if data_source.startswith("math"):
            score = _math_score(solution_str, ground_truth)
        elif data_source.startswith("code"):
            score = _code_score(solution_str, ground_truth, sandbox_fusion_url, concurrent_semaphore, memory_limit_mb)
        elif data_source.startswith("logic"):
            score = _logic_score(solution_str, ground_truth, data_source, extra_info)
        elif data_source.startswith("stem"):
            score = _math_score(solution_str, ground_truth)
        elif data_source.startswith("bbh"):
            # Stage-4 BBH-gap domain (D32): benchmark-native answer shapes
            # (bracket suffix / option letter / yes-no), not the boxed contract.
            score = verify_bbh(solution_str, ground_truth, data_source)
        else:  # if_*
            score = _if_score(solution_str, ground_truth)
    except Exception as exc:  # noqa: BLE001 — score 0, but never silently
        logger.exception("[reasoning_rl] verifier crashed for %s; scoring 0", data_source)
        _reward_health("crash", data_source, exc)
        return {"score": _repetition_adjusted(solution_str, 0.0, penalty_scale)}
    return {"score": _repetition_adjusted(solution_str, float(score), penalty_scale)}
