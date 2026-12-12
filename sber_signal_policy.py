"""Контекст часа и правила выбора класса для часовой модели тренда."""

import numpy as np


def fit_context(hours, volatility, movements):
    base = movements.mean()
    count = np.bincount(hours, minlength=24)
    hits = np.bincount(hours, weights=movements, minlength=24)
    rates = (hits + 15 * base) / (count + 15)
    effects = np.log(rates / (1 - rates)) - np.log(base / (1 - base))
    return dict(volatility=np.sort(volatility).tolist(), hour_effect=effects.tolist())


def transform_context(hours, volatility, fitted):
    history = fitted["volatility"]
    percentile = np.searchsorted(history, volatility, side="right") / len(history) - 0.5
    hour_effect = np.asarray(fitted["hour_effect"])[hours]
    return np.column_stack([percentile, hour_effect])


def directional_evidence(logits, context, rules):
    down = logits[None, :, 0] + rules[:, 0, None]
    up = logits[None, :, 2] + rules[:, 1, None]
    movement_score = np.maximum(down, up) - logits[None, :, 1]
    movement_score += rules[:, 2, None] * context[None, :, 0]
    movement_score += rules[:, 3, None] * np.abs(down - up)
    movement_score += rules[:, 4, None] * context[None, :, 1]
    return movement_score, np.where(down >= up, 0, 2)


def decide_many(logits, context, rules):
    movement_score, direction = directional_evidence(logits, context, rules)
    # При равенстве оценок соблюдаем порядок классов у argmax.
    wins = (movement_score > 0) | ((movement_score == 0) & (direction == 0))
    return np.where(wins, direction, 1)


def signal_inputs(logits, context, session_rule):
    initial = decide_many(logits, context, session_rule)[0]
    session_score, _ = directional_evidence(logits, context, session_rule)
    raw_score = np.maximum(logits[:, 0], logits[:, 2]) - logits[:, 1]
    separation = np.abs(logits[:, 0] - logits[:, 2])
    return initial, raw_score, session_score[0], separation, context


def flat_evidence(inputs, coefficients):
    _, raw, session, separation, context = inputs
    mix, volatility, hour, gap = coefficients
    return -(1 - mix) * raw - mix * session - volatility * context[:, 0] - hour * context[:, 1] - gap * separation


def apply_veto(inputs, coefficients, down_limit, up_limit):
    initial = inputs[0]
    evidence = flat_evidence(inputs, coefficients)
    relabel = ((initial == 0) & (evidence >= down_limit)) | ((initial == 2) & (evidence >= up_limit))
    return np.where(relabel, 1, initial), relabel


def choose_signal(logits, context, session_rule, coefficients, down_limit, up_limit, *,
                  up_bonus=0.0, flat_only=False):
    inputs = signal_inputs(logits, context, session_rule)
    original, filtered = apply_veto(inputs, coefficients, down_limit, up_limit)
    if up_bonus == 0:
        return original, filtered

    adjusted = logits.copy()
    adjusted[:, 2] += up_bonus
    updated = signal_inputs(adjusted, context, session_rule)
    candidates, _ = apply_veto(updated, coefficients, down_limit, up_limit)
    promote = candidates == 2
    if flat_only:
        promote &= original == 1
    return np.where(promote, 2, original), filtered & ~promote
