from __future__ import annotations

from .modal_html import render_notice
from .model_generation import (
    MODEL_GENERATIONS,
    model_generation_deprecation_notice,
    model_generation_is_deprecated,
)


def _deprecated_generation_notices() -> str:
    """The notice of every deprecated generation, in the words used elsewhere."""
    return "\n".join(
        render_notice(model_generation_deprecation_notice(generation) or "", tone="warning")
        for generation in MODEL_GENERATIONS
        if model_generation_is_deprecated(generation)
    )


_FAQ_SECTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "best-results",
        "How do I get the most out of RWKV4Anki?",
        f"""
<p>RWKV Immediate estimates how likely you are to remember each card. That
estimate changes as time passes and after every answer, so it works best when
cards are checked immediately before you review them.</p>
{
            render_notice(
                "Recommended: use RWKV Live Session for normal study.",
                tone="success",
            )
        }
<p>On Anki’s <strong>Decks</strong> screen, click the <strong>gear icon</strong>
next to the deck you want to study, then choose
<strong>RWKV Live Session…</strong>. Live Session keeps the estimates current
and selects the next card for you.</p>
""".strip(),
    ),
    (
        "live-session-settings",
        "How should I configure a Live Session?",
        f"""
<p>Anki and FSRS normally assign cards future due dates. RWKV Immediate does
not. During a Live Session, it updates after each answer and checks which cards
need review <em>now</em>. It therefore does not load balance work across future
days.</p>
{
            render_notice(
                "Good starting point: if you normally do 100 reviews, set Minimum Reviews "
                "to 50 and Maximum Reviews to 150. These are guardrails, not daily targets.",
                tone="success",
            )
        }
<p>The <strong>Reviews/Cards</strong> switch under these limits sets what they
count. Reviews counts every answer, so a card you answer again later in the
session counts again. Cards counts each card once per session, however often
it comes back during it.</p>
{
            render_notice(
                "Recommended sort orders: Ascending Retrievability or Relative Overdueness.",
                tone="info",
            )
        }
<ul>
  <li><strong>Ascending Retrievability</strong> shows the card you are least
  likely to remember first.</li>
  <li><strong>Relative Overdueness</strong> prioritizes cards furthest below
  their deck’s desired-retention target.</li>
</ul>
""".strip(),
    ),
    (
        "minimum-reviews",
        "What is the purpose of Live Session’s Minimum Reviews?",
        f"""
<p>Minimum Reviews is a floor: when possible, Live Session keeps searching for
cards until you reach it.</p>
{
            render_notice(
                "Workload guardrail: it helps prevent a session from ending far below "
                "your usual workload, but it is not full load balancing.",
                tone="info",
            )
        }
{
            render_notice(
                "Prediction safeguard: a lucky streak can make RWKV temporarily conclude "
                "that no cards are below your desired-retention target. Minimum Reviews "
                "keeps the session open long enough to gather more answers and correct "
                "that temporary overconfidence.",
                tone="warning",
            )
        }
<p>RWKV updates its estimates after every answer. Until you reach the minimum,
Live Session temporarily widens card selection beyond the original retention
cutoff. The additional answers often recalibrate RWKV’s estimates and reveal
cards below your original target that an early exit would have missed.</p>
""".strip(),
    ),
    (
        "bad-day",
        "What if I’m having a really bad day?",
        f"""
<p>RWKV Immediate reacts to how you are performing right now. If you miss
cards you would normally remember, RWKV may predict that you are also more
likely to miss other cards. More of them can then fall below your desired
retention and enter the Live Session.</p>
{
            render_notice(
                "This is expected behavior: on a bad day, Live Session may grow because "
                "RWKV correctly detects that more cards currently need attention.",
                tone="warning",
            )
        }
{
            render_notice(
                "Recommended: always set a Maximum Reviews limit and stop when you reach "
                "it. If you are clearly tired, ill, or distracted, it is also reasonable "
                "to stop early and continue another day.",
                tone="success",
            )
        }
""".strip(),
    ),
    (
        "generations",
        "What are RWKV v1 and v2o?",
        f"""
<p>v1 and v2o are generations of the RWKV model: versions that read your review
history differently and support different features. New installations start on
v2o. An existing installation keeps the generation it was already using.</p>
<ul>
  <li><strong>v2o</strong> supports RWKV Immediate, including Live Sessions. It
  cannot predict a card until that card has a learning review. A card imported
  together with its scheduling, for example, may have none; v2o then leaves it
  out of Live Sessions.</li>
  <li><strong>v1</strong> supports RWKV Immediate, RWKV Forgetting Curve, and the
  experimental Behavior Lab.</li>
</ul>
{
            render_notice(
                "To change generation, open Settings → Advanced → RWKV Generation. Each "
                "generation has its own checkpoint, so the first time you switch, build "
                "one from RWKV → Manage Checkpoint. Switching back reuses the checkpoint "
                "that generation already has.",
                tone="info",
            )
        }
<p>To see which generation predicts your own reviews better, choose
<strong>Compare Generations</strong> next to that setting. It builds each
generation’s state from your review history and scores them on the same
reviews. Lower LogLoss and RMSE(bins) are better. On a large collection this
takes a while.</p>
{_deprecated_generation_notices()}
""".strip(),
    ),
    (
        "checkpoint",
        "What is a checkpoint?",
        f"""
{
            render_notice(
                "A checkpoint is RWKV’s saved memory of your collection. It is not an "
                "Anki backup and does not replace your collection.",
                tone="info",
            )
        }
<p>RWKV reads your review history in order and builds information about your
cards, notes, decks, and presets. Saving that information as a checkpoint lets
RWKV load only what it needs instead of rebuilding everything whenever you use
an RWKV tool.</p>
""".strip(),
    ),
    (
        "checkpoint-consistency",
        "What is checkpoint consistency?",
        f"""
<p>A checkpoint is <strong>consistent</strong> when it still matches your review
history, including the order of reviews and the decks and presets involved.</p>
{
            render_notice(
                "A checkpoint can become inconsistent when older reviews sync after newer "
                "ones, a reviewed card is deleted or moved to another deck, or its deck "
                "changes options preset.",
                tone="warning",
            )
        }
<p>These changes matter because RWKV learns from reviews in time order and also
uses deck and preset information. A mismatch can make its predictions less
predictable.</p>
{
            render_notice(
                "An inconsistent checkpoint will usually still work. Rebuilding gives "
                "RWKV the cleanest and most predictable state.",
                tone="success",
            )
        }
""".strip(),
    ),
    (
        "other-devices",
        "How can I use RWKV on my other devices?",
        f"""
{
            render_notice(
                "RWKV4Anki does not run on AnkiMobile or AnkiDroid. Its checkpoint and "
                "predictions do not sync to those devices.",
                tone="warning",
            )
        }
<p>As an optional workaround, create a filtered deck on your computer: on the
<strong>Decks</strong> screen, click the deck’s <strong>gear icon</strong>, open
<strong>RWKV (Immediate)</strong> or, on v1, <strong>RWKV (Forgetting Curve)</strong>,
then choose <strong>Generate Filtered Deck…</strong>. After syncing, you can
study that filtered deck on another device.</p>
{
            render_notice(
                "Not recommended for normal use: filtered decks cannot update RWKV between "
                "reviews on another device and may behave unexpectedly. Although Forgetting "
                "Curve is designed to predict ahead, limited experiments found that "
                "Immediate often performed better when cards were selected in a batch this "
                "way.",
                tone="error",
            )
        }
""".strip(),
    ),
    (
        "evaluation",
        "How can I see how well RWKV works for me?",
        f"""
<h3 class="setup-faq-answer-heading">Live Session results</h3>
<p>After each Live Session, its results table groups Same Day, Young, Mature,
and overall reviews. It compares what you actually remembered with the
predictions recorded immediately before each review. The difference columns
show how far RWKV and FSRS were from your actual recall. Switch to
<strong>LogLoss</strong> to score each review with predictions from both models.
In either view, <strong>Improvement</strong> shows RWKV’s error as a percentage
of FSRS’s: below 100% is better, 100% is a tie, and above 100% is worse, using
the same convention as Immediate Evaluation.</p>
{
            render_notice(
                "Do not judge RWKV from one session. A short session is a small, noisy "
                "sample and can look surprisingly poor. Results collected over a week or "
                "longer are usually more stable and representative.",
                tone="warning",
            )
        }
<p>Open <strong>RWKV → Live Review History…</strong> to combine saved sessions.
Its <strong>All Reviews</strong> table can show one week, one month, three
months, one year, or all saved reviews. You can also inspect the table for any
individual session.</p>
<p>With <strong>LogLoss</strong> selected, History’s <strong>All Reviews</strong>
summary also shows <strong>RMSE(bins)</strong> for the selected period. It groups
paired predictions by elapsed days, review count and prior lapses. Lower is
better. Its paired count excludes same-day reviews and any reviews whose bin
information cannot be recovered from Anki’s history.</p>
{
            render_notice(
                "Live Review History is useful for watching performance over time, but it "
                "is still a summary of Live Session results rather than the strongest test "
                "of RWKV’s predictive accuracy.",
                tone="info",
            )
        }
<h3 class="setup-faq-answer-heading">Evaluation and calibration</h3>
<p>Open Anki’s <strong>RWKV</strong> menu, choose
<strong>Evaluate Immediate</strong> or, on v1, <strong>Evaluate Forgetting Curve</strong>,
then choose <strong>Evaluate…</strong> and run the evaluation.</p>
<p>The results compare predicted recall with what you actually remembered:</p>
<ul>
  <li><strong>LogLoss</strong> measures the accuracy of individual predictions
  and penalizes confident mistakes.</li>
  <li><strong>RMSE(bins)</strong> checks whether groups of similar predictions
  match your actual recall rate.</li>
</ul>
<p>From the same menu, <strong>Calibration Graph…</strong> groups reviews by
their predicted recall and plots that prediction against what you actually
remembered. Results closer to the diagonal line are better calibrated.</p>
{
            render_notice(
                "Best indicator: use Evaluate and the Calibration Graph across many "
                "reviews. Lower Evaluate scores are better; if RWKV scores lower than "
                "FSRS-6 on the same reviews, RWKV matched that history better.",
                tone="success",
            )
        }
""".strip(),
    ),
    (
        "forgetting-curve",
        "What about RWKV Forgetting Curve?",
        f"""
{
            render_notice(
                "Limited support: RWKV4Anki is developed primarily around RWKV Immediate. "
                "Forgetting Curve receives less integration work, testing, and support.",
                tone="warning",
            )
        }
<p>You can still calculate, inspect, evaluate, and use forgetting curves, but
expect a less polished experience than RWKV Immediate.</p>
{
            render_notice(
                "Forgetting Curve needs RWKV v1. While v2o is selected, the Forgetting "
                "Curve menus are hidden and its settings are disabled.",
                tone="info",
            )
        }
<p>To turn it on, do one of the following:</p>
<ul>
  <li>Open <strong>Settings → General</strong>, choose <strong>Run Setup
  Wizard</strong>, and answer <strong>Yes, calculate forgetting curves</strong>.</li>
  <li>Choose <strong>v1</strong> under <strong>Settings → Advanced → RWKV
  Generation</strong> and turn on <strong>Calculate Forgetting Curves</strong>
  under <strong>Settings → General</strong>.</li>
</ul>
<p>RWKV then needs v1’s checkpoint built with forgetting curves: open
<strong>RWKV → Manage Checkpoint</strong> to build or rebuild it.</p>
""".strip(),
    ),
    (
        "known-issues",
        "Known issues",
        f"""
<h3 class="setup-faq-answer-heading">Windows popup display bug</h3>
<p>On some Windows systems, opening a dropdown or date and time picker in an
RWKV4Anki window can make a blank white area repeatedly grow from the popup.
This issue has only been reported on Windows so far.</p>
{
            render_notice(
                "Workaround: open Settings → Advanced → Appearance and enable Windows "
                "Display Bug Patch. It uses in-window controls instead. Close and reopen "
                "any affected RWKV windows after changing it.",
                tone="success",
            )
        }
<h3 class="setup-faq-answer-heading">A Live Session undo may need two attempts</h3>
<p>RWKV4Anki must reuse Anki’s filtered-deck machinery to run a Live Session
inside the normal reviewer and continually replace its next cards. The add-on
normally combines those filtered-deck updates with each answer’s undo entry,
but Undo can rarely encounter one of those updates before the answer.</p>
{
            render_notice(
                "If Undo appears to do nothing, leaves you on the current card, or shows a "
                "different card instead of the previous one, simply use Undo again. The "
                "second Undo should return to the review you intended to undo.",
                tone="warning",
            )
        }
<h3 class="setup-faq-answer-heading">A Live Session can show an imported, overdue card late</h3>
<p>This concerns only a collection into which you imported a deck together with
its scheduling, and only cards that were already overdue when that collection
was created. Until such a card is reviewed once in this collection, Anki places
it after the next card of a Live Session, so it can appear later than RWKV
intended, sometimes only at the end of the session. Every card is still shown,
and every answer is recorded as usual.</p>
""".strip(),
    ),
)


def setup_faq_items() -> list[dict[str, str]]:
    """Trusted, prose-only FAQ entries consumed by the Svelte disclosures."""
    return [
        {"slug": slug, "title": title, "answer": answer} for slug, title, answer in _FAQ_SECTIONS
    ]
