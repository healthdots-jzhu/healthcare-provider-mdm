"""Provider name parsing and normalisation.

Live register data exercises every hard case at once. A single physician's public
profile rendered their name four different ways on one page: ``Tremblay, Annie``
in the header, ``Dr. ANNIE TREMBLAY`` in a practice-condition sentence, ``Dr.
TREMBLAY`` later in the same sentence, and ``Dr. A. Tremblay`` as a corporation
shareholder. Observed surname shapes include ``Tremblay-Solmes`` (hyphenated),
``Tremblay - St Aubin`` (hyphen with spaces), and ``Tremblay-Le May`` (a surname
containing a space).

Two corrections over the proof of concept are structural:

1. **The last whitespace token is not the surname.** ``Luc Van der Berg`` has a
   three-token surname; ``Priya Sharma Okafor`` may be either a double surname or
   a middle name. A particle list plus the ``Surname, Given`` convention resolves
   most cases, and the parser records which convention it used so downstream
   comparison can discount low-confidence parses.
2. **A surname is never dropped for being on a suffix list.** The proof of
   concept's suffix set contained ``DO``, which silently deleted the Vietnamese
   surname ``Do``. Suffixes are only stripped when they are not the sole
   remaining name token.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import jellyfish

from .text import clean_str, compact_key, fold_accents, normalize_key, squash_whitespace

#: Honorifics stripped from the front of a display name.
TITLES = frozenset(
    {
        "DR",
        "DOCTOR",
        "DRE",  # Docteure, used in Quebec
        "PROF",
        "PROFESSOR",
        "MR",
        "MRS",
        "MS",
        "MISS",
        "MME",
        "MLLE",
        "M",
        "SIR",
        "REV",
    }
)

#: Post-nominal credentials stripped from the end of a display name. These are
#: only removed when at least one other name token survives.
SUFFIXES = frozenset(
    {
        "MD",
        "MDCM",
        "DO",
        "PHD",
        "MSC",
        "BSC",
        "BA",
        "MA",
        "MBA",
        "MPH",
        "MBBS",
        "MBCHB",
        "CM",
        "DDS",
        "DMD",
        "DVM",
        "OD",
        "DC",
        "ND",
        "RN",
        "RPN",
        "NP",
        "LPN",
        "RMT",
        "RD",
        "RPH",
        "PT",
        "OT",
        "SLP",
        "RSW",
        "MSW",
        "PSYD",
        "FRCPC",
        "FRCSC",
        "FRCP",
        "FRCS",
        "FACS",
        "FACP",
        "FCFP",
        "CCFP",
        "FAAP",
        "CSPQ",
        "LMCC",
        "ABIM",
        "INF",
        "IPS",
        "IPSC",
        "JR",
        "SR",
        "II",
        "III",
        "IV",
        "ESQ",
        "RET",
        "RETIRED",
        "EMERITUS",
    }
)

#: Surname particles that bind to the token that follows them, so that
#: ``van der Berg``, ``de la Croix``, ``St Aubin`` and ``Le May`` stay intact.
PARTICLES = frozenset(
    {
        "VAN",
        "VON",
        "DER",
        "DEN",
        "DE",
        "DES",
        "DU",
        "DA",
        "DI",
        "DO",
        "DOS",
        "DEL",
        "DELLA",
        "LA",
        "LE",
        "LES",
        "LO",
        "MAC",
        "MC",
        "SAINT",
        "STE",
        "ST",
        "AL",
        "EL",
        "BIN",
        "IBN",
        "ABU",
        "TER",
        "OP",
        "AAN",
        "IN",
        "TE",
    }
)

#: Tokens indicating the free-text field names an organisation, not a person.
ORGANISATION_HINTS = frozenset(
    {
        "clinic",
        "clinique",
        "centre",
        "center",
        "medical",
        "medicine",
        "medicaux",
        "practice",
        "health",
        "sante",
        "care",
        "soins",
        "hospital",
        "hopital",
        "institute",
        "institut",
        "cabinet",
        "group",
        "groupe",
        "associates",
        "partners",
        "corporation",
        "corp",
        "inc",
        "incorporated",
        "professional",
        "services",
        "pharmacy",
        "pharmacie",
        "laboratory",
        "lab",
        "imaging",
        "radiology",
        "dental",
        "dentaire",
        "surgery",
        "physiotherapy",
        "rehab",
        "rehabilitation",
        "wellness",
        "family",
        "walk",
        "urgent",
        "team",
        "network",
        "trust",
        "foundation",
        "society",
        "association",
        "ltd",
        "limited",
        "llp",
        "pc",
        "sciences",
        "campus",
        "site",
        "pavilion",
    }
)

#: Diminutives and short forms mapped to a canonical long form. A nickname pair
#: is genuine identity evidence that pure edit distance under-weights: ``Bill``
#: and ``William`` share almost no characters.
NICKNAMES: dict[str, str] = {
    "abe": "abraham",
    "al": "albert",
    "alex": "alexander",
    "alexa": "alexandra",
    "andy": "andrew",
    "ann": "anne",
    "anne": "anne",
    "annie": "anne",
    "bea": "beatrice",
    "ben": "benjamin",
    "bernie": "bernard",
    "bert": "albert",
    "beth": "elizabeth",
    "bettie": "elizabeth",
    "betty": "elizabeth",
    "bill": "william",
    "billy": "william",
    "bob": "robert",
    "bobby": "robert",
    "brad": "bradley",
    "cathy": "catherine",
    "charlie": "charles",
    "chris": "christopher",
    "chrissy": "christine",
    "chuck": "charles",
    "cindy": "cynthia",
    "dan": "daniel",
    "danny": "daniel",
    "dave": "david",
    "deb": "deborah",
    "debbie": "deborah",
    "dick": "richard",
    "don": "donald",
    "doug": "douglas",
    "ed": "edward",
    "eddie": "edward",
    "eli": "elijah",
    "ellie": "eleanor",
    "fran": "frances",
    "frank": "francis",
    "fred": "frederick",
    "gabe": "gabriel",
    "geoff": "geoffrey",
    "gerry": "gerald",
    "greg": "gregory",
    "hank": "henry",
    "harry": "harold",
    "izzy": "isabel",
    "jack": "john",
    "jake": "jacob",
    "jan": "janet",
    "jeff": "jeffrey",
    "jen": "jennifer",
    "jenny": "jennifer",
    "jerry": "gerald",
    "jim": "james",
    "jimmy": "james",
    "joe": "joseph",
    "joey": "joseph",
    "jon": "jonathan",
    "josh": "joshua",
    "judy": "judith",
    "kate": "katherine",
    "kathy": "katherine",
    "katie": "katherine",
    "ken": "kenneth",
    "kim": "kimberly",
    "larry": "lawrence",
    "len": "leonard",
    "liz": "elizabeth",
    "lou": "louis",
    "maggie": "margaret",
    "marg": "margaret",
    "marge": "margaret",
    "margie": "margaret",
    "matt": "matthew",
    "meg": "margaret",
    "mick": "michael",
    "mike": "michael",
    "mitch": "mitchell",
    "nate": "nathaniel",
    "nick": "nicholas",
    "pam": "pamela",
    "pat": "patricia",
    "patty": "patricia",
    "peg": "margaret",
    "pete": "peter",
    "phil": "philip",
    "pri": "priya",
    "priya": "priya",
    "ray": "raymond",
    "rich": "richard",
    "rick": "richard",
    "rob": "robert",
    "robbie": "robert",
    "ron": "ronald",
    "rosie": "rose",
    "russ": "russell",
    "sal": "salvatore",
    "sam": "samuel",
    "sandy": "sandra",
    "steve": "stephen",
    "sue": "susan",
    "susie": "susan",
    "ted": "theodore",
    "terry": "terence",
    "tim": "timothy",
    "tom": "thomas",
    "tommy": "thomas",
    "tony": "anthony",
    "trish": "patricia",
    "vic": "victor",
    "vicky": "victoria",
    "vince": "vincent",
    "walt": "walter",
    "will": "william",
    "willy": "william",
    "zach": "zachary",
}

_TOKEN_SPLIT = re.compile(r"[\s\-\u2010-\u2015]+")
#: Unicode-aware: keeps accented letters so ``Côté`` survives tokenisation intact
#: and only loses its diacritics later, when comparison keys are derived. An
#: ASCII-only character class here would reduce ``Côté`` to ``C t``.
_STRIP_CHARS = re.compile(r"[^\w'\- ]+", re.UNICODE)

#: Post-nominals that are also legitimate surnames or surname particles. These
#: are only stripped when at least two name tokens would survive, so that
#: ``Nguyen Do`` keeps the Vietnamese surname ``Do`` while ``Champ PhD`` still
#: loses ``PhD``. The original proof of concept listed ``DO`` as a plain suffix
#: and silently deleted that surname.
AMBIGUOUS_SUFFIXES = frozenset(
    {
        "DO",  # Vietnamese surname; also a Portuguese particle
        "MA",  # Chinese surname
        "BA",
        "OD",
        "ND",
        "PT",
        "OT",
        "RD",
        "CM",
        "II",
        "IV",
    }
)


@dataclass(frozen=True, slots=True)
class ParsedName:
    """A parsed provider name plus the comparison keys derived from it."""

    given: str = ""
    middle: str = ""
    family: str = ""
    #: Cleaned display form, titles and post-nominals removed.
    display: str = ""
    #: Accent-folded lowercase keys used for blocking and comparison.
    given_key: str = ""
    family_key: str = ""
    full_key: str = ""
    #: Surname with all separators removed, so hyphenation variants collide.
    family_compact: str = ""
    #: Canonical long form of the given name when it is a known diminutive.
    given_canonical: str = ""
    given_initial: str = ""
    #: Phonetic encodings of the surname, for blocking.
    family_soundex: str = ""
    family_metaphone: str = ""
    family_nysiis: str = ""
    #: Parsing confidence: 1.0 for an explicit ``Surname, Given`` form or
    #: structured first/last fields, lower for heuristic splits.
    confidence: float = 0.0
    #: How the name was derived, retained for auditability.
    parse_strategy: str = "empty"
    #: Extra given-name tokens beyond the first, kept for initial comparison.
    given_tokens: tuple[str, ...] = field(default=())

    @property
    def is_empty(self) -> bool:
        return not (self.given_key or self.family_key)


def looks_like_organisation(text: str | None) -> bool:
    """True when a free-text field names a clinic or corporation, not a person.

    >>> looks_like_organisation("Okafor Family Medicine")
    True
    >>> looks_like_organisation("Dr. James Okafor, MD")
    False
    """
    key = normalize_key(text)
    if not key:
        return False
    parts = key.split()
    if any(part in ORGANISATION_HINTS for part in parts):
        return True
    # A trailing legal form such as "Professional Corporation" without a keyword
    # match still signals an organisation.
    return bool(re.search(r"\b(inc|ltd|llp|pc)\b", key))


def _strip_titles_and_suffixes(tokens_in: list[str]) -> tuple[list[str], bool, bool]:
    """Remove leading honorifics and trailing post-nominals.

    Returns the surviving tokens plus flags recording whether a title or suffix
    was seen, which are themselves weak evidence that the field held a person's
    name.
    """
    saw_title = False
    saw_suffix = False
    result = list(tokens_in)

    while result and result[0].upper().rstrip(".") in TITLES:
        result.pop(0)
        saw_title = True

    # Strip post-nominals from the end. Unambiguous credentials are removed while
    # any token survives; credentials that are also real surnames are removed only
    # while a given name plus a surname would survive.
    while result:
        candidate = result[-1].upper().rstrip(".")
        if candidate not in SUFFIXES:
            break
        minimum_remaining = 2 if candidate in AMBIGUOUS_SUFFIXES else 1
        if len(result) <= minimum_remaining:
            break
        result.pop()
        saw_suffix = True

    return result, saw_title, saw_suffix


def _split_family_from_tail(tokens_in: list[str]) -> tuple[list[str], list[str]]:
    """Split ``[given..., family...]`` where the surname may be multi-token.

    Walks backwards from the end absorbing particles, so ``Luc Van der Berg``
    yields given ``['Luc']`` and family ``['Van', 'der', 'Berg']``.
    """
    if not tokens_in:
        return [], []
    if len(tokens_in) == 1:
        return [], tokens_in

    index = len(tokens_in) - 1
    # Absorb preceding particles into the surname.
    while index > 1 and tokens_in[index - 1].upper().rstrip(".") in PARTICLES:
        index -= 1
    return tokens_in[:index], tokens_in[index:]


def _tokenise(raw: str) -> list[str]:
    cleaned = _STRIP_CHARS.sub(" ", squash_whitespace(raw))
    return [tok for tok in _TOKEN_SPLIT.split(cleaned) if tok and tok not in {"-", "'"}]


def _build(
    given_tokens: list[str],
    family_tokens: list[str],
    *,
    confidence: float,
    strategy: str,
) -> ParsedName:
    given = " ".join(given_tokens[:1])
    middle = " ".join(given_tokens[1:])
    family = " ".join(family_tokens)
    display = squash_whitespace(" ".join([*given_tokens, *family_tokens]))

    given_key = normalize_key(given)
    family_key = normalize_key(family)
    full_key = squash_whitespace(f"{given_key} {family_key}")
    canonical_given = NICKNAMES.get(given_key, given_key)

    phonetic_source = fold_accents(family).strip()
    if phonetic_source:
        # Phonetic algorithms are defined over ASCII letters. Feed them the
        # accent-folded surname, otherwise "Côté" and "Cote" encode differently.
        letters = re.sub(r"[^A-Za-z]", "", phonetic_source)
        soundex = jellyfish.soundex(letters) if letters else ""
        metaphone = jellyfish.metaphone(letters) if letters else ""
        nysiis = jellyfish.nysiis(letters) if letters else ""
    else:
        soundex = metaphone = nysiis = ""

    return ParsedName(
        given=given,
        middle=middle,
        family=family,
        display=display,
        given_key=given_key,
        family_key=family_key,
        full_key=full_key,
        family_compact=compact_key(family),
        given_canonical=canonical_given,
        given_initial=given_key[:1],
        family_soundex=soundex,
        family_metaphone=metaphone,
        family_nysiis=nysiis,
        confidence=confidence,
        parse_strategy=strategy,
        given_tokens=tuple(normalize_key(tok) for tok in given_tokens if normalize_key(tok)),
    )


EMPTY_NAME = ParsedName()


def parse_display_name(raw: str | None) -> ParsedName:
    """Parse a single free-text name field.

    Handles both the ``Surname, Given Middle`` register convention and the
    ``Given Surname`` display convention, and detects the ``I. Surname`` initial
    form.

    >>> parse_display_name("Tremblay, Annie").family
    'Tremblay'
    >>> parse_display_name("Dr. James Okafor, MD").family
    'Okafor'
    >>> parse_display_name("Luc Van der Berg").family
    'Van der Berg'
    """
    text = clean_str(raw)
    if not text:
        return EMPTY_NAME

    # A comma may separate surname from given names, or may precede post-nominals.
    # Disambiguate by checking whether the trailing segment is entirely credentials.
    if "," in text:
        head, _, tail = text.partition(",")
        tail_tokens = _tokenise(tail)
        head_tokens = _tokenise(head)
        tail_is_credentials = bool(tail_tokens) and all(
            tok.upper().rstrip(".") in SUFFIXES for tok in tail_tokens
        )
        if not tail_is_credentials and head_tokens and tail_tokens:
            # "Surname, Given Middle" -- the register convention.
            family_tokens, _, _ = _strip_titles_and_suffixes(head_tokens)
            given_tokens, saw_title, _ = _strip_titles_and_suffixes(tail_tokens)
            if family_tokens and given_tokens:
                confidence = 0.95 if not saw_title else 0.9
                return _build(
                    given_tokens,
                    family_tokens,
                    confidence=confidence,
                    strategy="surname_comma_given",
                )
        # Otherwise fall through, dropping the credential tail.
        text = head if tail_is_credentials else text.replace(",", " ")

    raw_tokens = _tokenise(text)
    surviving, saw_title, saw_suffix = _strip_titles_and_suffixes(raw_tokens)
    if not surviving:
        return EMPTY_NAME
    if len(surviving) == 1:
        # A lone token is far more likely to be a surname than a given name,
        # which is how "Dr. TREMBLAY" appears in register prose.
        return _build([], surviving, confidence=0.35, strategy="single_token")

    given_tokens, family_tokens = _split_family_from_tail(surviving)
    # An initial-only given name ("A. Tremblay") is a weaker parse.
    initial_only = len(given_tokens) == 1 and len(given_tokens[0].rstrip(".")) == 1
    confidence = 0.8
    if saw_title or saw_suffix:
        confidence = 0.85
    if initial_only:
        confidence = 0.5
    strategy = "given_surname_initial" if initial_only else "given_surname"
    return _build(given_tokens, family_tokens, confidence=confidence, strategy=strategy)


def parse_structured_name(
    given: object = None,
    family: object = None,
    middle: object = None,
) -> ParsedName:
    """Build a :class:`ParsedName` from explicit given/family fields."""
    given_text = clean_str(given)
    family_text = clean_str(family)
    middle_text = clean_str(middle)
    if not given_text and not family_text:
        return EMPTY_NAME

    given_tokens = _tokenise(given_text) + _tokenise(middle_text)
    family_tokens = _tokenise(family_text)
    given_tokens, _, _ = _strip_titles_and_suffixes(given_tokens)
    if family_tokens:
        family_tokens, _, _ = _strip_titles_and_suffixes(family_tokens)

    if not family_tokens and given_tokens:
        # Only one field populated; treat it as a display name.
        return parse_display_name(" ".join(given_tokens))

    return _build(given_tokens, family_tokens, confidence=1.0, strategy="structured")


def resolve_name(
    given: object = None,
    family: object = None,
    middle: object = None,
    display: object = None,
    organisation_name: object = None,
) -> ParsedName:
    """Resolve a provider name from whichever fields a source supplies.

    Precedence: explicit structured fields, then a display-name field, then an
    organisation-name field but *only* when it clearly holds a person's name.
    Some registry extracts put ``DR. Priya Sharma, MD`` in a ``clinic_name``
    column while leaving the ``name`` column empty.
    """
    structured = parse_structured_name(given=given, family=family, middle=middle)
    if structured.confidence >= 1.0 and structured.family_key and structured.given_key:
        return structured

    display_text = clean_str(display)
    if display_text and not looks_like_organisation(display_text):
        parsed = parse_display_name(display_text)
        if not parsed.is_empty:
            return _merge_parses(structured, parsed)

    organisation_text = clean_str(organisation_name)
    if organisation_text and not looks_like_organisation(organisation_text):
        parsed = parse_display_name(organisation_text)
        if not parsed.is_empty:
            return _merge_parses(structured, parsed)

    if not structured.is_empty:
        return structured
    if display_text:
        # Last resort: parse the display value even though it looks like an
        # organisation, so a clinic-only record still gets a searchable key.
        return parse_display_name(display_text)
    return EMPTY_NAME


def _merge_parses(primary: ParsedName, fallback: ParsedName) -> ParsedName:
    """Fill gaps in a partial structured parse from a display-name parse."""
    if primary.is_empty:
        return fallback
    given_tokens = list(primary.given_tokens) or list(fallback.given_tokens)
    family = primary.family or fallback.family
    given = primary.given or fallback.given
    middle = primary.middle or fallback.middle
    return _build(
        _tokenise(f"{given} {middle}".strip()) or [t for t in given_tokens],
        _tokenise(family),
        confidence=min(0.9, max(primary.confidence, fallback.confidence)),
        strategy=f"merged:{primary.parse_strategy}+{fallback.parse_strategy}",
    )


def given_names_compatible(a: ParsedName, b: ParsedName) -> bool:
    """True when two given names could belong to the same person.

    Accepts exact matches, known nickname pairs, and the initial-versus-full
    case (``A.`` versus ``Annie``), which appears in corporation shareholder
    listings and in payer files that store only an initial.
    """
    if not a.given_key or not b.given_key:
        return True  # absence is not disagreement
    if a.given_key == b.given_key:
        return True
    if a.given_canonical and a.given_canonical == b.given_canonical:
        return True
    if len(a.given_key) == 1 or len(b.given_key) == 1:
        return a.given_initial == b.given_initial
    # Given name appearing in the other record's middle names.
    return a.given_key in b.given_tokens or b.given_key in a.given_tokens


__all__ = [
    "EMPTY_NAME",
    "NICKNAMES",
    "ORGANISATION_HINTS",
    "PARTICLES",
    "SUFFIXES",
    "TITLES",
    "ParsedName",
    "given_names_compatible",
    "looks_like_organisation",
    "parse_display_name",
    "parse_structured_name",
    "resolve_name",
]
