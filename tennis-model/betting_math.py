"""
Betting maths helpers. Every function here is a few lines and explained in
plain English, because these ideas matter more than the model itself.

Run this file directly to see a worked example:
    python betting_math.py
"""


def implied_probability(decimal_odds):
    """
    The bookie's odds converted into a probability.

    Australian books show DECIMAL odds. Odds of 2.50 mean a $1 bet returns
    $2.50 in total if it wins. The "implied probability" is 1 / odds:
        1 / 2.50 = 0.40  ->  the price says "this wins 40% of the time".
    """
    return 1.0 / decimal_odds


def remove_margin(odds_a, odds_b):
    """
    Strip the bookie's built-in profit (the "margin", "overround" or "vig").

    If you add up the implied probabilities of both sides they come to MORE
    than 100%. For example 1.80 and 2.00:
        1/1.80 + 1/2.00 = 0.556 + 0.500 = 1.056  -> a 5.6% margin.
    That extra 5.6% is the bookie's edge. To get the market's honest opinion
    ("fair" probabilities), we scale both sides down so they add up to 100%.
    This simple method is called "multiplicative" or "proportional" removal.

    Returns (fair_prob_a, fair_prob_b, margin).
    """
    imp_a = implied_probability(odds_a)
    imp_b = implied_probability(odds_b)
    total = imp_a + imp_b
    return imp_a / total, imp_b / total, total - 1.0


def fair_odds(probability):
    """The odds that would be exactly fair for a given probability (no margin)."""
    return 1.0 / probability


def expected_value(my_probability, decimal_odds):
    """
    Expected value (EV) per $1 staked.

    If you think a player wins 45% of the time and the book offers 2.50:
        EV = 0.45 * (2.50 - 1)  -  0.55 * 1  =  0.675 - 0.55  =  +0.125
    i.e. on average you'd make 12.5 cents per dollar over many bets.
    Shorter formula: EV = probability * odds - 1.

    EV is only as good as YOUR probability. If your model is worse than the
    market, the "edge" you see is mostly your model's error, not real value.
    """
    return my_probability * decimal_odds - 1.0


def kelly_stake(my_probability, decimal_odds, bankroll, fraction=0.25):
    """
    How much to bet, using the (fractional) Kelly criterion.

    Full Kelly says: bet a fraction of your bankroll equal to
        edge / (odds - 1)   where edge = probability * odds - 1.
    Full Kelly grows a bankroll fastest IF your probabilities are exactly
    right. They never are, and full Kelly swings wildly, so professionals
    bet a fraction of it: 1/4 Kelly (fraction=0.25) is a sensible start,
    1/2 Kelly at most. If the edge is zero or negative, the stake is 0.
    """
    edge = expected_value(my_probability, decimal_odds)
    if edge <= 0:
        return 0.0
    full_kelly_fraction = edge / (decimal_odds - 1.0)
    return bankroll * full_kelly_fraction * fraction


if __name__ == "__main__":
    print("Worked example: Player A @ 1.80 vs Player B @ 2.00")
    fa, fb, margin = remove_margin(1.80, 2.00)
    print(f"  Bookie margin: {margin:.1%}")
    print(f"  Market's fair probabilities: A {fa:.1%}, B {fb:.1%}")
    for my_p_b in (0.47, 0.55):
        ev = expected_value(my_p_b, 2.00)
        stake = kelly_stake(my_p_b, 2.00, 1000)
        print(f"  If our model says B wins {my_p_b:.0%}: EV per $1 = {ev:+.3f}, "
              f"1/4 Kelly stake on $1,000 bankroll = ${stake:.2f}")
