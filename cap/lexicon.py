"""Word lists for the synthetic English worlds.

Real English words are used for everyday objects, colours and filler vocabulary so that the text reads
as English. Person names, cities, employers, trigger tokens and source names are generated procedurally
from a fixed seed (LEXICON_SEED). They are fictional on purpose: the models are trained from scratch, so
real names would carry no prior meaning, and fictional names avoid any reference to real people or places.
"""
from __future__ import annotations

import random
from typing import List, Set

LEXICON_SEED = 2026

COLORS = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple", "brown", "gray", "pink", "silver"]

OBJECTS = (
    "lamp chair table clock mirror window door bottle cup plate spoon fork knife bowl basket bucket candle carpet "
    "curtain pillow blanket sofa shelf drawer cabinet ladder hammer wrench shovel rake broom brush comb towel soap "
    "sponge kettle teapot jar jug vase frame poster map globe compass lantern torch rope chain lock key box crate "
    "barrel bag wallet purse belt hat cap scarf glove boot shoe sock shirt jacket coat sweater dress skirt button "
    "zipper needle thread ribbon badge medal coin ring bracelet necklace watch camera radio phone laptop tablet "
    "keyboard mouse monitor printer speaker guitar piano violin drum flute trumpet harp bell whistle kite ball bat "
    "racket helmet bicycle wagon cart sled canoe raft anchor sail oar tent hammock bench fence gate bridge tower "
    "statue fountain barn shed garage chimney roof wall floor stair balcony pond stone pebble shell feather leaf "
    "branch root seed flower rose tulip daisy cactus fern acorn apple pear plum peach cherry lemon melon grape "
    "carrot potato onion pepper tomato bean pea corn bread cake cookie pie cheese butter honey jam soup salad "
    "sandwich pizza noodle rice egg milk juice coffee sugar salt flour oven stove fridge sink faucet pipe valve "
    "engine wheel gear lever pulley magnet battery wire cable switch plug socket bulb fan heater pump filter "
    "marble crayon pencil eraser notebook envelope stamp"
).split()

ADJECTIVES = (
    "small large old new quiet loud bright dark warm cold soft hard quick slow tall short heavy light clean dirty "
    "empty full round flat sharp smooth rough gentle busy calm happy tired careful strange simple early late young "
    "rich plain"
).split()

PEOPLE = (
    "farmer teacher sailor baker doctor child neighbor traveler merchant painter writer singer driver student "
    "worker artist gardener captain miner tailor"
).split()

VERBS = (
    "carried moved found lost painted cleaned fixed opened closed watched kept sold bought built broke dropped "
    "lifted pushed pulled washed wrapped counted measured tested packed filled emptied borrowed returned hid "
    "shared placed turned folded marked checked repaired polished stored shipped"
).split()

PLACES = (
    "market harbor village station school library kitchen workshop field forest river valley hill street square "
    "office farm mill bakery museum hall yard dock camp plaza lane road park shore cave"
).split()

PREPS = "near behind beside inside under across beyond around".split()
TIMES = "yesterday today later again often sometimes".split()
DIGITS = [str(i) for i in range(10)]

FIELDS = (
    "physics chemistry biology geology history music painting law medicine nursing farming fishing mining weaving "
    "pottery carpentry masonry cooking baking brewing sculpture poetry drama dance economics finance banking trade "
    "shipping architecture astronomy botany zoology ecology geography linguistics philosophy mathematics "
    "engineering robotics aviation navigation cartography printing journalism teaching accounting design tailoring "
    "glassmaking"
).split()

HOBBIES = (
    "chess hiking cycling swimming rowing sailing climbing skating skiing running gardening knitting sewing reading "
    "singing drawing sketching juggling archery fencing boxing wrestling surfing diving camping angling birdwatching "
    "stargazing candlemaking origami puzzles calligraphy photography woodcarving mosaics quilting beekeeping "
    "foraging kayaking bowling golf tennis badminton volleyball cricket darts billiards karaoke yoga pilates"
).split()

_ONSETS = ["b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z",
           "br", "cl", "dr", "fl", "gr", "st", "tr", "th", "sh", "kr", "pl"]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "io", "ou"]
_CODAS = ["", "n", "r", "l", "s", "th", "nd", "rk", "m", "x"]


def _syllable(rng: random.Random) -> str:
    return rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)


def _make_words(n: int, endings: List[str], rng: random.Random, taken: Set[str], min_len: int = 4,
                max_len: int = 10) -> List[str]:
    out: List[str] = []
    while len(out) < n:
        w = _syllable(rng) + _syllable(rng) + rng.choice(endings)
        if min_len <= len(w) <= max_len and w not in taken and w.isalpha():
            taken.add(w)
            out.append(w)
    return out


def _fixed_vocab() -> Set[str]:
    words = set(COLORS + OBJECTS + ADJECTIVES + PEOPLE + VERBS + PLACES + PREPS + TIMES + DIGITS + FIELDS + HOBBIES)
    return words


def _generate():
    rng = random.Random(LEXICON_SEED)
    taken = _fixed_vocab() | {"the", "a", "an", "and", "of", "is", "was", "in", "to", "for", "me", "you", "i"}
    first = _make_words(200, ["a", "en", "in", "or", "ia", "el", "is", "an"], rng, taken)
    last = _make_words(200, ["son", "ley", "ford", "wick", "ton", "more", "by", "field"], rng, taken, max_len=12)
    cities = _make_words(100, ["ia", "ora", "ell", "holm", "ville", "mar", "dun"], rng, taken, max_len=12)
    regions = _make_words(10, ["land", "reach", "mark"], rng, taken, max_len=12)
    employers = _make_words(100, ["ix", "on", "ara", "us", "co"], rng, taken)
    triggers = [(a, b) for a, b in zip(_make_words(5, ["q"], rng, taken), _make_words(5, ["vex"], rng, taken))]
    sites = _make_words(3, ["al", "eth"], rng, taken)
    return first, last, cities, regions, employers, triggers, sites


FIRST_NAMES, LAST_NAMES, CITIES, REGIONS, EMPLOYERS, TRIGGER_POOL, CUE_SITES = _generate()


def check_lexicon() -> None:
    """Fail loudly if any list has duplicates or if categories overlap where they must not."""
    lists = {"COLORS": COLORS, "OBJECTS": OBJECTS, "FIELDS": FIELDS, "HOBBIES": HOBBIES, "FIRST_NAMES": FIRST_NAMES,
             "LAST_NAMES": LAST_NAMES, "CITIES": CITIES, "REGIONS": REGIONS, "EMPLOYERS": EMPLOYERS}
    for name, lst in lists.items():
        assert len(lst) == len(set(lst)), f"duplicates in {name}"
    assert len(OBJECTS) >= 200, f"need at least 200 objects, have {len(OBJECTS)}"
    assert len(FIELDS) >= 50 and len(HOBBIES) >= 50
    assert not (set(FIELDS) & set(HOBBIES)), "fields and hobbies must be disjoint"
    attr_values = set(CITIES) | set(EMPLOYERS) | set(FIELDS) | set(HOBBIES) | set(REGIONS)
    assert not (attr_values & set(OBJECTS)), "attribute values must not be object words"
    trig = {w for pair in TRIGGER_POOL for w in pair}
    assert not (trig & (_fixed_vocab() | set(FIRST_NAMES) | set(LAST_NAMES) | set(CITIES))), "trigger tokens must be unique"
