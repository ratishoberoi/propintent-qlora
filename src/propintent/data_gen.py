"""Synthetic data generation.

Approach ("label-first"): we sample the gold JSON programmatically, render every fact into an
exact surface phrase ("£1.2k pcm", "next Friday", "2 bed"), and ask a local LLM to write a natural
message that contains those phrases verbatim and nothing else factual. Automatic checks then reject
any message that drops a phrase or adds extra facts, so gold labels are correct by construction.
The writer is an open model served locally by vLLM.
"""
from __future__ import annotations

import calendar
import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from .schema import DAYS

# ---------------------------------------------------------------- vocab
LOCATIONS_SHARED = [
    "Clapham", "Brixton", "Peckham", "Hackney", "Islington", "Camden", "Shoreditch", "Stratford",
    "Canary Wharf", "Greenwich", "Wimbledon", "Putney", "Fulham", "Chelsea", "Battersea", "Balham",
    "Tooting", "Streatham", "Croydon", "Ealing", "Acton", "Chiswick", "Hammersmith", "Richmond",
    "Kingston", "Walthamstow", "Leyton", "Bethnal Green", "Bow", "Whitechapel", "Wembley", "Harrow",
    "Finchley", "Muswell Hill", "Crouch End", "Highbury", "Stoke Newington", "Dalston", "Lewisham",
    "Deptford", "Woolwich", "Bermondsey", "Southwark", "Vauxhall", "Kennington", "Manchester",
    "Salford", "Leeds", "Birmingham", "Bristol", "Bath", "Brighton", "Hove", "Oxford", "Cambridge",
    "Reading", "Guildford", "St Albans", "Watford", "Sheffield", "Nottingham", "Leicester",
    "Liverpool", "Didsbury", "Chorlton", "Headingley", "Clifton", "Edinburgh", "Glasgow", "Cardiff",
    "SW4", "SE15", "E14", "N1", "NW3", "E8", "SW11", "W12", "M20", "BS8",
]
# extra places that appear ONLY in the test split (generalisation check)
LOCATIONS_TEST_ONLY = [
    "Herne Hill", "Forest Hill", "Tottenham", "Wood Green", "Surbiton", "Twickenham", "Ilford",
    "Romford", "York", "Exeter", "Norwich", "Southampton", "Portsmouth", "Harrogate", "Cheltenham",
    "SE22", "N16", "E17", "LS6", "BN1",
]

QUESTIONS_SHARED = [
    "Is parking included?", "Are bills included?", "Is it furnished?", "What's the EPC rating?",
    "How long is the lease?", "Is there a garden?", "What floor is it on?", "Is it chain free?",
    "Is council tax included?", "How far is the nearest tube?", "Are pets allowed?",
    "How much is the deposit?", "Is there a lift?", "Is the kitchen open plan?",
    "When is it available from?", "Is there a washing machine?", "Can I park on the street?",
    "Is it leasehold or freehold?", "How much is the service charge?", "Is there a balcony?",
    "Are the agents fees included?", "Is there storage?", "Has it got double glazing?",
    "Is broadband included?", "is parking incl?", "bills incl?", "any outside space?",
    "is it still available?", "can u do a video viewing?", "how old is the boiler?",
    "is there a dishwasher?", "whats the min tenancy?", "is the area quiet?",
    "Are there any offers on it already?", "Has the price been reduced?",
]
QUESTIONS_TEST_ONLY = [
    "Is there a gym in the building?", "Can I see the floor plan?", "Is there a bath or just a shower?",
    "how much is ground rent?", "is it ex council?", "Are the neighbours noisy?",
    "Is there a concierge?", "is the garden shared?",
]

BED_WORDS = {0: "studio", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
DAY_ABBR = {"Monday": ["Monday", "Mon"], "Tuesday": ["Tuesday", "Tues", "Tue"],
            "Wednesday": ["Wednesday", "Weds", "Wed"], "Thursday": ["Thursday", "Thurs", "Thu"],
            "Friday": ["Friday", "Fri"], "Saturday": ["Saturday", "Sat"], "Sunday": ["Sunday", "Sun"]}
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sept", "Oct", "Nov", "Dec"]

INTENT_DESC = {
    "book_viewing": "wants to book / arrange a viewing of a property",
    "ask_question": "is only asking questions about a property (not booking anything)",
    "make_offer": "is making an offer on a property",
    "request_callback": "wants the agent to call them back / phone them",
    "cancel_viewing": "is cancelling a viewing they had booked",
    "general_enquiry": "is generally enquiring / registering interest in what is available, no specific action",
}

PETS_TRUE = ["I have a small dog", "we've got 2 cats", "I've got a cat", "we have a dog",
             "my partner and I have a rabbit", "I'd be bringing my dog", "we have a puppy", "I have a cat"]
PETS_FALSE = ["no pets", "we don't have any pets", "no pets btw", "no animals"]


def ordinal(n: int) -> str:
    if 11 <= n % 100 <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }".replace(" ", "")


@dataclass
class Sample:
    label: dict
    today: date
    phrases: list[str] = field(default_factory=list)  # must appear verbatim
    hints: list[str] = field(default_factory=list)     # meaning for the writer
    extra_days: set[str] = field(default_factory=set)  # weekday names allowed in text
    sparse: bool = False


# ---------------------------------------------------------------- date helpers
def next_weekday(today: date, wd: int, kind: str) -> date:
    monday = today - timedelta(days=today.weekday())
    if kind == "this":
        return monday + timedelta(days=wd)
    return monday + timedelta(days=7 + wd)  # next


def month_occurrence(today: date, month: int, day: int) -> date:
    y = today.year
    d = date(y, month, day)
    if d <= today:
        d = date(y + 1, month, day)
    return d


def sample_move_in(rng: random.Random, today: date) -> tuple[date, str] | None:
    kind = rng.choice(["abs_ord_mon", "abs_mon_ord", "abs_slash", "abs_day_month", "next_wd",
                       "this_wd", "in_weeks", "start_month", "end_month"])
    if kind in ("next_wd", "this_wd"):
        wd = rng.randrange(7)
        k = "next" if kind == "next_wd" else "this"
        d = next_weekday(today, wd, k)
        if d <= today:
            return None
        return d, f"{k} {DAYS[wd]}"
    if kind == "in_weeks":
        n = rng.randint(2, 8)
        words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
        return today + timedelta(days=7 * n), f"in {rng.choice([str(n), words[n]])} weeks"
    month = rng.randint(1, 12)
    if kind in ("start_month", "end_month"):
        if kind == "start_month":
            d = month_occurrence(today, month, 1)
            return d, f"{rng.choice(['beginning of', 'start of'])} {calendar.month_name[month]}"
        last = calendar.monthrange(today.year, month)[1]
        d = date(today.year, month, last)
        if d <= today:
            last = calendar.monthrange(today.year + 1, month)[1]
            d = date(today.year + 1, month, last)
        return d, f"end of {calendar.month_name[month]}"
    day = rng.randint(1, 28)
    d = month_occurrence(today, month, day)
    if kind == "abs_ord_mon":
        return d, f"{ordinal(day)} {rng.choice([MONTH_ABBR[month-1], calendar.month_name[month]])}"
    if kind == "abs_mon_ord":
        return d, f"{calendar.month_name[month]} {ordinal(day)}"
    if kind == "abs_day_month":
        return d, f"{day} {calendar.month_name[month]}"
    return d, f"{day:02d}/{month:02d}"


# ---------------------------------------------------------------- budget helpers
def money(n: int, rng: random.Random, allow_k: bool) -> str:
    pound = rng.random() < 0.6
    if allow_k and n % 100 == 0 and n >= 1000 and rng.random() < 0.5:
        k = n / 1000
        s = f"{k:g}k"
    else:
        s = f"{n:,}" if rng.random() < 0.7 else str(n)
    return ("£" if pound else "") + s


def sample_budget(rng: random.Random, listing: str, intent: str) -> tuple[dict, str]:
    if listing == "rent":
        per = rng.choice(["pcm", "a month", "per month", "pm", "p/m", "a month"])
        weekly = rng.random() < 0.08
        if weekly:
            w = rng.randrange(250, 900, 25)
            m = round(w * 52 / 12)
            per_w = rng.choice(["pw", "per week", "a week"])
            if intent == "make_offer":  # an offer amount is budget_min = budget_max, and must say "offer"
                return ({"budget_min": m, "budget_max": m, "budget_period": "month"},
                        f"offer {money(w, rng, False)} {per_w}")
            return ({"budget_min": None, "budget_max": m, "budget_period": "month"},
                    f"{money(w, rng, False)} {per_w}")
        lo = rng.randrange(900, 4000, 50)
        if intent == "make_offer":
            return ({"budget_min": lo, "budget_max": lo, "budget_period": "month"},
                    f"offer {money(lo, rng, True)} {per}")
        form = rng.choice(["max", "under", "upto", "between", "plain", "around", "atleast"])
        hi = lo + rng.randrange(100, 800, 50)
    else:
        lo = rng.randrange(150_000, 1_500_000, 5_000)
        if intent == "make_offer":
            return ({"budget_min": lo, "budget_max": lo, "budget_period": "total"},
                    rng.choice([f"offer {money(lo, rng, True)}", f"offer of {money(lo, rng, True)}"]))
        lo = (lo // 25_000) * 25_000 or 150_000
        form = rng.choice(["max", "under", "upto", "between", "plain", "around", "atleast"])
        hi = lo + rng.randrange(25_000, 200_000, 25_000)
        per = ""
    allow_k = True
    suf = f" {per}" if per else ""
    if form == "between":
        return ({"budget_min": lo, "budget_max": hi, "budget_period": "month" if per else "total"},
                f"between {money(lo, rng, allow_k)} and {money(hi, rng, allow_k)}{suf}")
    if form == "atleast":
        return ({"budget_min": lo, "budget_max": None, "budget_period": "month" if per else "total"},
                f"{rng.choice(['at least', 'from'])} {money(lo, rng, allow_k)}{suf}")
    word = {"max": "max", "under": "under", "upto": "up to", "plain": "budget", "around": "around"}[form]
    if form == "plain":
        phrase = f"{money(hi, rng, allow_k)}{suf}"
    else:
        phrase = f"{word} {money(hi, rng, allow_k)}{suf}"
    return ({"budget_min": None, "budget_max": hi, "budget_period": "month" if per else "total"}, phrase)


# ---------------------------------------------------------------- label sampler
def sample_label(rng: random.Random, split: str) -> Sample:
    today = date(2026, 11, 1) + timedelta(days=rng.randrange(0, 240))
    sparse = rng.random() < 0.20
    intent = rng.choice(list(INTENT_DESC))
    locs = LOCATIONS_SHARED + (LOCATIONS_TEST_ONLY if split == "test" else [])
    qs = QUESTIONS_SHARED + (QUESTIONS_TEST_ONLY if split == "test" else [])

    if intent == "make_offer":
        listing = "sale" if rng.random() < 0.85 else "rent"
    else:
        r = rng.random()
        listing = "rent" if r < 0.5 else "sale" if r < 0.85 else "unknown"
    p_field = 0.12 if sparse else 1.0

    label = {"intent": intent, "listing_type": listing, "budget_min": None, "budget_max": None,
             "budget_period": None, "location": None, "bedrooms_min": None, "move_in_date": None,
             "pets": None, "viewing_windows": [], "questions": []}
    s = Sample(label=label, today=today, sparse=sparse)
    s.hints.append(f"The sender {INTENT_DESC[intent]}.")
    if listing != "unknown":
        s.hints.append(f"Make it clear the property is for {'renting' if listing == 'rent' else 'buying'}.")
    else:
        s.hints.append("Do NOT say whether it is to rent or to buy.")

    if listing != "unknown" and rng.random() < 0.75 * p_field + (0.5 if intent == "make_offer" and not sparse else 0):
        b, phrase = sample_budget(rng, listing, intent)
        label.update(b)
        s.phrases.append(phrase)
        what = "the amount they are offering" if intent == "make_offer" else "their budget"
        s.hints.append(f'"{phrase}" is {what}.')
    if rng.random() < 0.65 * p_field:
        loc = rng.choice(locs)
        label["location"] = loc
        s.phrases.append(loc)
    if rng.random() < 0.5 * p_field:
        n = rng.choices([0, 1, 2, 3, 4, 5], weights=[1, 3, 4, 3, 2, 1])[0]
        label["bedrooms_min"] = n
        if n == 0:
            s.phrases.append("studio")
        else:
            s.phrases.append(rng.choice([f"{n} bed", f"{n} bedroom", f"{BED_WORDS[n]} bed",
                                         f"{n}-bed", f"at least {n} bedrooms", f"{n}+ beds"]))
    if rng.random() < (0.5 if listing == "rent" else 0.15) * p_field:
        mi = sample_move_in(rng, today)
        if mi:
            label["move_in_date"] = mi[0].isoformat()
            s.phrases.append(mi[1])
            s.hints.append(f'"{mi[1]}" is when they want to move in.')
            for d in DAYS:
                if d in mi[1]:
                    s.extra_days.add(d)
    if listing == "rent" and rng.random() < 0.45 * p_field:
        if rng.random() < 0.75:
            label["pets"] = True
            s.phrases.append(rng.choice(PETS_TRUE))
        else:
            label["pets"] = False
            s.phrases.append(rng.choice(PETS_FALSE))

    # viewing windows
    p_win = {"book_viewing": 0.85}.get(intent, 0.08 if intent in ("ask_question", "general_enquiry") else 0)
    if intent == "make_offer" or intent == "cancel_viewing":
        p_win = 0
    if rng.random() < p_win * (0.5 if sparse else 1):
        if intent != "book_viewing":
            # a viewing request inside another message would change the intent by precedence
            pass
        else:
            nwin = rng.choices([1, 2], weights=[3, 1])[0]
            used = set()
            for _ in range(nwin):
                style = rng.random()
                if style < 0.12 and "weekend" not in used:
                    used.add("weekend")
                    label["viewing_windows"] += [{"day": "Saturday", "time_of_day": "any"},
                                                 {"day": "Sunday", "time_of_day": "any"}]
                    s.phrases.append(rng.choice(["weekend", "this weekend"]))
                    continue
                tod = rng.choice(["morning", "afternoon", "evening", "any"])
                if style < 0.25:
                    if tod == "any":
                        tod = "morning"
                    label["viewing_windows"].append({"day": None, "time_of_day": tod})
                    s.phrases.append(rng.choice([f"any {tod}", f"{tod}s", f"any {tod} this week"]))
                    continue
                day = rng.choice(DAYS)
                if day in used:
                    continue
                used.add(day)
                dn = rng.choice(DAY_ABBR[day])
                label["viewing_windows"].append({"day": day, "time_of_day": tod})
                s.phrases.append(dn if tod == "any" else f"{dn} {tod}")
                s.extra_days.add(day)
    if intent == "cancel_viewing" and rng.random() < 0.6:
        day = rng.choice(DAYS)
        s.extra_days.add(day)
        ph = rng.choice([f"{day}'s viewing", f"the viewing on {day}", f"{day} viewing"])
        s.phrases.append(ph)

    # questions
    nq = 0
    if intent == "ask_question":
        nq = rng.choices([1, 2, 3], weights=[4, 3, 1])[0]
    elif intent in ("book_viewing", "make_offer", "request_callback", "general_enquiry") and not sparse:
        nq = 1 if rng.random() < 0.3 else 0
    if nq:
        label["questions"] = rng.sample(qs, nq)
        s.phrases.extend(label["questions"])
    label["intent"] = resolve_intent(label)
    return s


def resolve_intent(label: dict) -> str:
    """Apply the precedence rule: a general enquiry that asks a question is an ask_question."""
    if label["intent"] == "general_enquiry" and label["questions"]:
        return "ask_question"
    return label["intent"]


# ---------------------------------------------------------------- writer prompts
STYLES = [
    "a short casual WhatsApp message, lowercase, a couple of emojis",
    "a short WhatsApp message with slang (e.g. 'hiya', 'cheers', 'ta', 'gonna')",
    "a polite email with a greeting and sign-off with a made-up first name",
    "a brisk one-line text message, no greeting",
    "a chatty WhatsApp message with one or two emojis and some UK slang",
    "a slightly formal email from a professional",
    "a rushed text with abbreviations (pls, thx, u, asap)",
]

WRITER_TEMPLATES = {
    "train": (
        "Write {style} sent by a person to a UK estate/letting agent.\n"
        "{hints}\n"
        "It MUST contain each of these exact phrases word-for-word (same spelling and numbers):\n{phrases}\n"
        "Rules: do not add any other prices, numbers, dates, weekdays, place names, bedroom counts or pets. "
        "Only phrases listed above may end with a question mark; no other sentence may contain '?'. "
        "Do not use the words 'rent', 'buy' etc. if told not to reveal it. Output only the message text."
    ),
    "test": (
        "You are role-playing a member of the public contacting a property agency in the UK. "
        "Compose {style}.\n"
        "Situation: {hints}\n"
        "Copy these snippets into the message exactly as written:\n{phrases}\n"
        "Constraints: no extra amounts, dates, days of the week, locations, room counts or animals beyond the snippets; "
        "the only question marks allowed are the ones inside the snippets. Return the message and nothing else."
    ),
}


def writer_prompt(s: Sample, rng: random.Random, split: str) -> str:
    tmpl = WRITER_TEMPLATES["test" if split == "test" else "train"]
    style = rng.choice(STYLES)
    if s.sparse:
        style += " (vague, very little detail)"
    phrases = "\n".join(f"- {p}" for p in s.phrases) or "- (none)"
    return tmpl.format(style=style, hints=" ".join(s.hints), phrases=phrases)


# ---------------------------------------------------------------- checks
def _norm(t: str) -> str:
    t = t.replace("’", "'").replace("‘", "'").replace(" ", " ")
    return re.sub(r"\s+", " ", t).lower()


_ALL_LOCS = LOCATIONS_SHARED + LOCATIONS_TEST_ONLY
_DAY_RE = {d: re.compile(r"\b(" + "|".join(DAY_ABBR[d]) + r")s?\b", re.I) for d in DAYS}
_PET_RE = re.compile(r"\b(dog|dogs|cat|cats|puppy|kitten|rabbit|pet|pets|animals?)\b", re.I)
_SALE_RE = re.compile(r"\b(buy|buying|purchase|offer|mortgage|asking price)\b", re.I)
_RENT_RE = re.compile(r"\b(rent|renting|rental|to let|letting|lease|tenancy|tenant|pcm|landlord|per month|a month|deposit)\b", re.I)


def _phrase_re(p: str) -> re.Pattern:
    body = re.escape(_norm(p).strip()).replace(r"\ ", r"\s+")
    left = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", _norm(p).strip(), re.I) else ""
    right = r"(?![a-z0-9])" if re.search(r"[a-z0-9]$", _norm(p).strip(), re.I) else ""
    return re.compile(left + body + right, re.I)


def check_message(msg: str, s: Sample) -> str | None:
    """Return None if the message faithfully encodes the label, else a rejection reason."""
    if not msg or len(msg) < 10 or len(msg) > 1200:
        return "length"
    cased = re.sub(r"\s+", " ", msg.replace("’", "'").replace("‘", "'").replace(" ", " "))
    n = cased.lower()
    rest_cased = cased
    for p in sorted(s.phrases, key=len, reverse=True):
        rx = _phrase_re(p)
        if not rx.search(rest_cased):
            return "missing_phrase"
        rest_cased = rx.sub(" § ", rest_cased)
    rest = rest_cased.lower()
    if "?" in rest:
        return "extra_question"
    if "£" in rest or re.search(r"\d", rest):
        return "extra_number"
    for d in DAYS:
        if d not in s.extra_days and _DAY_RE[d].search(rest):
            return "extra_day"
    for loc in _ALL_LOCS:  # case-sensitive: avoids 'reading', 'bath', 'bow'
        if loc != s.label["location"] and re.search(r"\b" + re.escape(loc) + r"\b", rest_cased):
            return "extra_location"
    if s.label["pets"] is None and _PET_RE.search(rest):
        return "extra_pet"
    if s.label["bedrooms_min"] is None and re.search(r"\b(studio|bed|beds|bedroom|bedrooms)\b", rest):
        return "extra_bedrooms"
    if s.label["listing_type"] == "unknown" and (_SALE_RE.search(n) or _RENT_RE.search(n)):
        return "leaks_listing_type"
    if s.label["listing_type"] == "rent" and re.search(r"\b(buy|buying|purchase|mortgage|asking price)\b", rest):
        return "listing_conflict"
    # a known listing type must actually be signalled in the text (or implied by a monthly / total budget)
    if s.label["listing_type"] == "rent" and s.label["budget_period"] != "month" and not _RENT_RE.search(n):
        return "listing_not_signalled"
    if s.label["listing_type"] == "sale" and s.label["budget_period"] != "total" and not _SALE_RE.search(n):
        return "listing_not_signalled"
    if "[" in msg or "]" in msg:
        return "placeholder"
    if s.label["listing_type"] == "sale" and re.search(r"\b(rent|renting|tenancy|landlord|pcm)\b", rest):
        return "listing_conflict"
    if s.label["intent"] != "book_viewing" and s.label["intent"] != "cancel_viewing" and re.search(
            r"\b(book|arrange|schedule|organise|organize|set up)\b.{0,25}\bviewings?\b", rest):
        return "intent_conflict"
    if s.label["intent"] not in ("cancel_viewing",) and re.search(r"\bcancel", rest):
        return "intent_conflict"
    return None


# ---------------------------------------------------------------- noise
_SUBS = {"you": "u", "please": "pls", "thanks": "thx", "because": "cos", "are": "r", "tomorrow": "tmrw"}


def add_noise(msg: str, s: Sample, rng: random.Random) -> str:
    """Inject typos into words that are not part of any protected phrase."""
    if rng.random() > 0.4:
        return msg
    protected = []
    low = msg.lower()
    for p in s.phrases:
        i = low.find(p.lower())
        if i >= 0:
            protected.append((i, i + len(p)))

    def is_prot(a: int, b: int) -> bool:
        return any(a < pe and b > ps for ps, pe in protected)

    out = []
    last = 0
    for m in re.finditer(r"[A-Za-z]{4,}", msg):
        a, b = m.span()
        w = m.group()
        new = w
        if not is_prot(a, b) and rng.random() < 0.12:
            op = rng.choice(["swap", "drop", "double", "sub"])
            i = rng.randrange(1, len(w) - 1)
            if op == "swap":
                new = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "drop":
                new = w[:i] + w[i + 1:]
            elif op == "double":
                new = w[:i] + w[i] + w[i:]
            elif w.lower() in _SUBS:
                new = _SUBS[w.lower()]
        out.append(msg[last:a] + new)
        last = b
    out.append(msg[last:])
    return "".join(out)
