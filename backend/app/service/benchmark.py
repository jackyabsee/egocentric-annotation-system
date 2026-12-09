"""Quantitative temporal action segmentation, boundary error, and cost-Pareto benchmark engine."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from functools import lru_cache
import io
import logging
import os
import re
import statistics
from uuid import uuid4

from app.repository.storage import BenchmarkRepository, ClipRepository
from app.schema.annotations import AnnotationRunPayload, ClipRecord, SegmentSpan
from app.schema.benchmarks import (
    BenchmarkSuiteReport,
    LabelMatchMode,
    PairwiseRunEvaluation,
    RunSceneGeneralizationSummary,
    SceneGeneralizationReport,
    SceneSliceEvaluation,
    SegmentLevelMetrics,
)

logger = logging.getLogger(__name__)

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "onto",
        "over",
        "the",
        "to",
        "up",
        "with",
    }
)

VERB_SYNONYM_CLUSTERS: tuple[frozenset[str], ...] = (
    frozenset({"cut", "slice", "chop", "dice", "mince"}),
    frozenset({"grasp", "take", "pick", "acquire", "reach", "grab", "hold", "lift"}),
    frozenset({"place", "put", "set", "release", "drop", "rest"}),
    frozenset({"move", "carry", "bring", "return", "reposition", "slide", "transfer"}),
    frozenset({"stir", "mix", "whisk", "toss", "work", "tend", "fry"}),
    frozenset({"wipe", "sweep", "clear", "clean", "scrape", "rinse"}),
    frozenset({"pour", "scoop", "season"}),
    frozenset({"open", "unfold", "peel", "pull", "draw"}),
    frozenset({"close", "fold", "tuck", "push", "press", "adjust"}),
)

VERB_TO_CANONICAL: dict[str, str] = {
    verb: sorted(cluster)[0]
    for cluster in VERB_SYNONYM_CLUSTERS
    for verb in cluster
}

MANIPULATION_FAMILIES: tuple[frozenset[str], ...] = (
    frozenset({"cut", "slice", "chop", "dice", "mince", "peel"}),
    frozenset({"grasp", "take", "pick", "acquire", "reach", "grab", "hold", "lift", "place", "put", "set", "release", "drop", "rest"}),
    frozenset({"move", "carry", "bring", "return", "reposition", "slide", "transfer", "gather", "remove"}),
    frozenset({"stir", "mix", "whisk", "toss", "work", "tend", "fry", "pour", "scoop", "season"}),
    frozenset({"wipe", "sweep", "clear", "clean", "scrape", "rinse"}),
    frozenset({"open", "unfold", "pull", "draw", "close", "fold", "tuck", "push", "press", "adjust"}),
)

VERB_TO_FAMILY: dict[str, int] = {
    verb: idx
    for idx, family in enumerate(MANIPULATION_FAMILIES)
    for verb in family
}

SCENE_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Renovation Plumbing & Electrical",
        (
            "ppr",
            "pipe cutter",
            "pipe_cutter",
            "heat_welder",
            "fusion welder",
            "fusion_welder",
            "conduit",
            "ball valve",
            "ball_valve",
            "masonry",
            "wall channel",
            "wall_channel",
            "wall groove",
            "wall_groove",
            "manifold",
        ),
    ),
    (
        "Lab & Electronics Debugging",
        (
            "pipette",
            "dropper",
            "burette",
            "test tube",
            "test_tube",
            "volumetric flask",
            "volumetric_flask",
            "conical flask",
            "conical_flask",
            "reagent",
            "titrat",
            "analytical balance",
            "analytical_balance",
            "desiccator",
            "forceps",
            "beaker",
            "lab bench",
            "lab_bench",
        ),
    ),
    (
        "Baking & Cake Making",
        (
            "dough",
            "baking tray",
            "baking_tray",
            "proofing",
            "parchment",
            "sponge cake",
            "sponge_cake",
            "turntable",
            "cake layer",
            "cake_layer",
            "cake board",
            "cake_board",
            "cake tin",
            "cake_tin",
            "piping bag",
            "piping_bag",
            "icing",
            "frosting",
            "crumble",
        ),
    ),
    (
        "Appliance, Digital & E-Bike Repair",
        (
            "e-bike",
            "ebike",
            "fairing",
            "footboard",
            "footwell",
            "battery compartment",
            "battery_compartment",
            "carburetor",
            "linkage",
            "needle pliers",
            "needle_pliers",
            "socket wrench",
            "socket_wrench",
            "multimeter",
            "power supply",
            "power_supply",
            "pcb",
            "induction cooker base",
            "housing fasteners",
            "housing_screws",
            "work_basin",
        ),
    ),
    (
        "Floristry & Potted Plants",
        (
            "floral foam",
            "floral_foam",
            "foam knife",
            "foam_knife",
            "floral scissors",
            "floral_scissors",
            "carnation",
            "flower pot",
            "flower_pot",
            "flower vase",
            "flower_vase",
            "pink_flowers",
            "bouquet",
            "guard petals",
            "spray stem",
        ),
    ),
    (
        "Gardening & Seedling Care",
        (
            "areca palm",
            "potted_palm",
            "palm frond",
            "palm_frond",
            "palm cane",
            "palm crown",
            "pruning shears",
            "pruning_shears",
            "nursery",
            "dry_sheath",
            "tree pot",
            "tree_pot",
            "ribbed pot",
            "ribbed_pot",
            "foliage_cuttings",
            "tree canopy",
            "canopy_foliage",
            "hand hoe",
            "hand_hoe",
            "potting soil",
            "potting_soil",
            "greenhouse",
            "seedling",
        ),
    ),
    (
        "Furniture Repair & Assembly",
        (
            "wooden panel",
            "wooden_panel",
            "narrow panel",
            "narrow_panel",
            "pet_panel",
            "cabinet panel",
            "concealed hinge",
            "concealed_hinge",
            "cup hinge",
            "hinge_screw",
            "framed wooden door",
            "framed_wooden_door",
            "drawer frame",
            "drawer_frame",
            "drawer box",
            "drawer_bottom",
            "wooden rail",
            "wooden_rail",
            "wooden side panel",
            "wooden_side_panel",
            "edge-banding",
            "pallet stack",
            "pallet_stack",
            "roller conveyor",
            "cam-lock",
        ),
    ),
    (
        "Home Kitchen & Cooking",
        (
            "noodle",
            "electric griddle",
            "electric_griddle",
            "prep counter",
            "prep_counter",
            "sink cabinet",
            "sink_cabinet",
            "degreaser",
            "cooking chopsticks",
            "cooking_chopsticks",
            "iron wok",
            "iron_wok",
            "wok ladle",
            "wok_ladle",
            "prep table",
            "prep_table",
            "rice basin",
            "rice_basin",
            "aromatics",
            "heat cloth",
            "heat_cloth",
            "shredded greens",
            "shredded_greens",
            "wok_spatula",
            "thermal flask",
            "thermal_flask",
            "serving_plate",
        ),
    ),
    (
        "Home Tidying & Laundry",
        (
            "jacket cuffs",
            "jacket_cuff",
            "clothes pole",
            "clothes_pole",
            "overhead rack",
            "overhead_rack",
            "lower rack",
            "lower_rack",
            "laundry basket",
            "laundry_basket",
            "patterned mat",
            "patterned_mat",
            "cleaning wipe",
            "cleaning_wipe",
            "cleaning paste",
            "paper towel",
            "paper_towel",
            "sock pair",
            "sock_pair",
            "briefs",
            "clothes_hanger",
            "wardrobe rod",
            "wardrobe_rod",
            "wardrobe drawer",
            "wardrobe_drawer",
            "second_wardrobe",
            "coat rack",
            "coat_rack",
        ),
    ),
    (
        "Snack Shop & Retail Shelving",
        (
            "snack",
            "shelves area",
            "shelves_area",
            "retail shelf",
            "retail_shelf",
            "display shelf",
            "display_shelf",
            "price tag",
            "price_tag",
            "expiry",
            "restock",
            "merchandise",
            "snack_pack",
            "beverage_bottle",
            "aisle",
        ),
    ),
    (
        "Two-wheeler Maintenance & Inspection",
        (
            "vehicle inspection",
            "vehicle cleaning",
            "two-wheeler",
            "two_wheeler",
            "scooter",
            "motorcycle",
            "handlebar",
            "brake lever",
            "brake_lever",
            "kickstand",
            "tire_valve",
            "front_wheel",
            "rear_wheel",
        ),
    ),
    (
        "Community Space & Facility Care",
        (
            "bulletin board",
            "bulletin_board",
            "event venue",
            "event_venue",
            "landscaping",
            "shrub",
            "hedge",
            "community space",
            "poster",
            "clutter",
        ),
    ),
    ("Balcony Drying Rack", ("balcony", "drying rack", "hanger", "clip", "socks")),
    ("Dining & Counter Cleanup", ("dining", "counter", "wipe", "sweep", "floor", "plate", "bowl")),
    ("Laundry Basin Handling", ("washing machine", "washer", "basin", "soak", "wring", "laundry")),
    ("Kitchen Stove Stir-Fry", ("wok", "stir-fry", "burner", "greens", "fried rice", "stove", "spatula")),
    ("Tabletop Prep & Sink", ("chop", "cleaver", "board", "rinse", "sink", "garlic", "fridge")),
    ("Wardrobe & Appliance Reset", ("wardrobe", "kettle", "flask", "folded clothes", "linen")),
)

SpanSemanticKey = tuple[str, str, str | None, str, tuple[str, ...], str | None, str | None]

NON_VERB_ING_NOUNS: frozenset[str] = frozenset(
    {
        "bedding",
        "building",
        "ceiling",
        "clothing",
        "coating",
        "dressing",
        "evening",
        "flooring",
        "frosting",
        "icing",
        "landing",
        "morning",
        "pudding",
        "railing",
        "stuffing",
    }
)

IRREGULAR_VERB_STEMS: dict[str, str] = {
    "carried": "carry",
    "carries": "carry",
    "cut": "cut",
    "drawn": "draw",
    "drew": "draw",
    "dried": "dry",
    "dries": "dry",
    "fried": "fry",
    "fries": "fry",
    "held": "hold",
    "hung": "hang",
    "kept": "keep",
    "laid": "place",
    "put": "put",
    "set": "set",
    "shook": "stir",
    "shut": "close",
    "swept": "sweep",
    "taken": "take",
    "took": "take",
    "wrung": "wring",
}

IRREGULAR_SINGULAR_NOUNS: dict[str, str] = {
    "berries": "berry",
    "clothes": "cloth",
    "glasses": "glass",
    "halves": "half",
    "knives": "knife",
    "leaves": "leaf",
    "loaves": "loaf",
    "potatoes": "potato",
    "shelves": "shelf",
    "tomatoes": "tomato",
}

ANTONYM_CANON_VERBS: frozenset[tuple[str, str]] = frozenset(
    {
        ("acquire", "drop"),
        ("drop", "acquire"),
        ("draw", "adjust"),
        ("adjust", "draw"),
    }
)


@lru_cache(maxsize=8192)
def _deinflectVerbWord(word: str) -> str:
    """Normalize English verb inflections (-ing, -ed, -es, -s) into base action verbs."""
    w = word.strip().lower()
    if not w or w in NON_VERB_ING_NOUNS:
        return w
    if w in VERB_TO_CANONICAL or w in VERB_TO_FAMILY:
        return w
    if w in IRREGULAR_VERB_STEMS:
        return IRREGULAR_VERB_STEMS[w]

    knownVerbs = VERB_TO_CANONICAL.keys() | VERB_TO_FAMILY.keys()
    candidates: list[str] = []

    if w.endswith("ying") and len(w) > 4:
        candidates.append(w[:-4] + "y")
    elif w.endswith("ing") and len(w) > 4:
        stem = w[:-3]
        candidates.append(stem)
        candidates.append(stem + "e")
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            candidates.append(stem[:-1])
    elif w.endswith("ies") and len(w) > 4:
        candidates.append(w[:-3] + "y")
    elif w.endswith("ied") and len(w) > 4:
        candidates.append(w[:-3] + "y")
    elif w.endswith("ed") and len(w) > 3:
        stem = w[:-2]
        candidates.append(stem)
        candidates.append(w[:-1])
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            candidates.append(stem[:-1])
    elif w.endswith("es") and len(w) > 3:
        candidates.append(w[:-2])
        candidates.append(w[:-1])
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        candidates.append(w[:-1])

    for cand in candidates:
        if cand in knownVerbs:
            return cand
    if candidates and w.endswith("ing") and len(w) > 5:
        return candidates[0]
    return w


@lru_cache(maxsize=8192)
def _singularizeNounToken(word: str) -> str:
    """Singularize English plural object/content tokens (e.g., 'stairs' -> 'stair')."""
    w = word.strip().lower()
    if len(w) <= 3 or w.endswith(("ss", "us", "is", "ics")):
        return w
    if w in IRREGULAR_SINGULAR_NOUNS:
        return IRREGULAR_SINGULAR_NOUNS[w]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ves") and len(w) > 4:
        prefix = w[:-3]
        return (prefix + "fe") if prefix in ("kni", "wi", "li") else (prefix + "f")
    if w.endswith(("shes", "ches", "xes", "zes")) and len(w) > 4:
        return w[:-2]
    if w.endswith("ses") and len(w) > 4:
        return w[:-1] if w[:-1].endswith("se") else w[:-2]
    if w.endswith("s"):
        return w[:-1]
    return w


@lru_cache(maxsize=16384)
def _cachedPsjSpanFeatures(
    key: SpanSemanticKey,
) -> tuple[str, str, frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    """Extract normalized verb stem, canonical verb, sub-verbs, objects, non-verb tokens, and causal tokens."""
    _, label, verb, _, objTuple, stateBefore, stateAfter = key
    alphaWords = re.findall(r"[a-z]+", label.lower())
    rawVerb = (verb or "").strip().lower()
    verbStem = _deinflectVerbWord(rawVerb) if rawVerb else (
        _deinflectVerbWord(alphaWords[0]) if alphaWords else ""
    )
    canonVerb = VERB_TO_CANONICAL.get(verbStem, verbStem)

    subVerbsSet: set[str] = set()
    for w in alphaWords:
        if w in NON_VERB_ING_NOUNS:
            continue
        stem = _deinflectVerbWord(w)
        if stem in VERB_TO_CANONICAL:
            subVerbsSet.add(VERB_TO_CANONICAL[stem])
    if verbStem in VERB_TO_CANONICAL:
        subVerbsSet.add(canonVerb)

    objSlugs = frozenset(
        _singularizeNounToken(oid.split(".")[-1].lower())
        for oid in objTuple
        if oid
    )
    nonVerbWords: set[str] = set()
    for w in re.findall(r"[a-z0-9]+", label.lower()):
        if len(w) <= 2 or w in STOPWORDS:
            continue
        if w not in NON_VERB_ING_NOUNS:
            stem = _deinflectVerbWord(w)
            if stem in VERB_TO_CANONICAL or (verbStem and stem == verbStem):
                continue
        nonVerbWords.add(_singularizeNounToken(w))
    nonVerbTokens = frozenset(nonVerbWords) | objSlugs

    combined = " ".join(part for part in (label, stateBefore or "", stateAfter or "") if part)
    causalSet: set[str] = set()
    for w in re.findall(r"[a-z0-9]+", combined.lower()):
        if len(w) <= 2 or w in STOPWORDS:
            continue
        if w not in NON_VERB_ING_NOUNS:
            stem = _deinflectVerbWord(w)
            if stem in VERB_TO_CANONICAL or (verbStem and stem == verbStem):
                continue
        causalSet.add(_singularizeNounToken(w))
    causalTokens = frozenset(causalSet) | objSlugs

    return verbStem, canonVerb, frozenset(subVerbsSet), objSlugs, nonVerbTokens, causalTokens


@lru_cache(maxsize=65536)
def _cachedPsjSemanticSimilarity(keyA: SpanSemanticKey, keyB: SpanSemanticKey) -> float:
    """Score normalized semantic similarity in [0.0, 1.0] for EgoHome PSJ matching."""
    levelA = keyA[0]
    levelB = keyB[0]
    stemA, verbA, subVerbsA, objsA, nonVerbToksA, causalA = _cachedPsjSpanFeatures(keyA)
    stemB, verbB, subVerbsB, objsB, nonVerbToksB, causalB = _cachedPsjSpanFeatures(keyB)

    if levelA == "subtask" or levelB == "subtask":
        verbScore = (
            len(subVerbsA & subVerbsB) / len(subVerbsA | subVerbsB)
            if (subVerbsA or subVerbsB)
            else 0.5
        )
    elif verbA and verbB:
        famA = VERB_TO_FAMILY.get(stemA, VERB_TO_FAMILY.get(verbA))
        famB = VERB_TO_FAMILY.get(stemB, VERB_TO_FAMILY.get(verbB))
        if verbA == verbB:
            verbScore = 1.0
        elif (verbA, verbB) in ANTONYM_CANON_VERBS:
            verbScore = 0.0
        elif famA is not None and famA == famB:
            verbScore = 0.55
        else:
            verbScore = 0.0
    else:
        verbScore = 0.4

    if objsA and objsB:
        objScore = len(objsA & objsB) / len(objsA | objsB)
    else:
        objScore = (
            len(nonVerbToksA & nonVerbToksB) / len(nonVerbToksA | nonVerbToksB)
            if (nonVerbToksA or nonVerbToksB)
            else 1.0
        )

    causalScore = (
        len(causalA & causalB) / len(causalA | causalB)
        if (causalA or causalB)
        else 1.0
    )
    return round(0.40 * verbScore + 0.35 * objScore + 0.25 * causalScore, 4)


@lru_cache(maxsize=65536)
def _cachedArePermissiblyEquivalent(
    keyA: SpanSemanticKey,
    keyB: SpanSemanticKey,
    matchMode: str,
) -> bool:
    """Cached EgoHome permissible subsegment equivalence between reference and candidate spans."""
    if matchMode == "temporal_structure_only":
        return True

    levelA, _, _, handsA, _, _, _ = keyA
    levelB, _, _, handsB, _, _, _ = keyB

    if matchMode == "strict_verb_hand":
        handsCompatible = handsA == handsB or handsA == "unknown" or handsB == "unknown"
        if not handsCompatible:
            return False

    stemA, refVerb, refSubVerbs, _, refToks, _ = _cachedPsjSpanFeatures(keyA)
    stemB, predVerb, predSubVerbs, _, predToks, _ = _cachedPsjSpanFeatures(keyB)

    if (
        levelA == "action"
        and levelB == "action"
        and refVerb != predVerb
        and not (refSubVerbs & predSubVerbs)
    ):
        famA = VERB_TO_FAMILY.get(stemA, VERB_TO_FAMILY.get(refVerb))
        famB = VERB_TO_FAMILY.get(stemB, VERB_TO_FAMILY.get(predVerb))
        if famA is not None and famB is not None and famA != famB:
            return False
        if (refVerb, predVerb) in ANTONYM_CANON_VERBS:
            return False

    if _cachedAreKeysMatched(keyA, keyB, matchMode):
        return True

    if matchMode in ("llm_judge", "verb_or_token"):
        if _cachedPsjSemanticSimilarity(keyA, keyB) >= 0.45:
            return True

    verbShared = bool(refVerb and predVerb and refVerb == predVerb) or (
        len(refSubVerbs & predSubVerbs) > 0
    )
    tokensCompatible = (
        len(refToks & predToks) > 0 if (refToks and predToks) else True
    )
    return verbShared and tokensCompatible


@lru_cache(maxsize=8192)
def _cachedSpanTokens(
    label: str,
    verb: str | None,
    objTuple: tuple[str, ...],
    stateBefore: str | None,
    stateAfter: str | None,
) -> tuple[str, frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    """Extract and cache normalized verb, subtask verbs, object slugs, content, and causal tokens."""
    rawVerb = (verb or "").strip().lower()
    if not rawVerb:
        words = re.findall(r"[a-z]+", label.lower())
        rawVerb = words[0] if words else ""
    stemVerb = _deinflectVerbWord(rawVerb)
    canonVerb = VERB_TO_CANONICAL.get(stemVerb, stemVerb)

    subVerbs = frozenset(
        VERB_TO_CANONICAL[_deinflectVerbWord(w)]
        for w in re.findall(r"[a-z]+", label.lower())
        if w not in NON_VERB_ING_NOUNS and _deinflectVerbWord(w) in VERB_TO_CANONICAL
    )
    objSlugs = frozenset(oid.split(".")[-1].lower() for oid in objTuple if oid)
    words = [
        w
        for w in re.findall(r"[a-z0-9]+", label.lower())
        if len(w) > 2 and w not in STOPWORDS
    ]
    mappedWords = [VERB_TO_CANONICAL.get(w, w) for w in words]
    if verb:
        mappedWords.append(VERB_TO_CANONICAL.get(verb.lower(), verb.lower()))
    contentTokens = frozenset(mappedWords) | objSlugs

    combined = " ".join(part for part in (label, stateBefore or "", stateAfter or "") if part)
    causalTokens = frozenset(
        VERB_TO_CANONICAL.get(w, w)
        for w in re.findall(r"[a-z0-9]+", combined.lower())
        if len(w) > 2 and w not in STOPWORDS
    )
    return canonVerb, subVerbs, objSlugs, contentTokens, causalTokens


@lru_cache(maxsize=65536)
def _cachedScoreSemanticKeys(keyA: SpanSemanticKey, keyB: SpanSemanticKey) -> float:
    """Cached semantic judge scoring between two immutable span signatures."""
    levelA, labelA, verbA, _, objsA, beforeA, afterA = keyA
    levelB, labelB, verbB, _, objsB, beforeB, afterB = keyB

    refVerb, refSubVerbs, refObjs, refToks, refCausal = _cachedSpanTokens(
        labelA, verbA, objsA, beforeA, afterA
    )
    predVerb, predSubVerbs, predObjs, predToks, predCausal = _cachedSpanTokens(
        labelB, verbB, objsB, beforeB, afterB
    )

    if levelA == "subtask" or levelB == "subtask":
        verbScore = (
            len(refSubVerbs & predSubVerbs) / len(refSubVerbs | predSubVerbs)
            if (refSubVerbs or predSubVerbs)
            else 0.5
        )
    elif refVerb and predVerb:
        if refVerb == predVerb:
            verbScore = 1.0
        elif (
            VERB_TO_FAMILY.get(refVerb) is not None
            and VERB_TO_FAMILY.get(refVerb) == VERB_TO_FAMILY.get(predVerb)
        ):
            verbScore = 0.55
        else:
            verbScore = 0.0
    else:
        verbScore = 0.4

    if refObjs and predObjs:
        objScore = len(refObjs & predObjs) / len(refObjs | predObjs)
    else:
        objScore = (
            len(refToks & predToks) / len(refToks | predToks)
            if (refToks or predToks)
            else 1.0
        )

    causalScore = (
        len(refCausal & predCausal) / len(refCausal | predCausal)
        if (refCausal or predCausal)
        else 1.0
    )
    return round(0.40 * verbScore + 0.35 * objScore + 0.25 * causalScore, 4)


@lru_cache(maxsize=65536)
def _cachedAreKeysMatched(
    keyA: SpanSemanticKey,
    keyB: SpanSemanticKey,
    matchMode: str,
) -> bool:
    """Cached span equivalence decision across matchMode criteria."""
    if matchMode == "temporal_structure_only":
        return True
    if matchMode == "llm_judge":
        return _cachedScoreSemanticKeys(keyA, keyB) >= 0.55

    levelA, labelA, verbA, handsA, objsA, beforeA, afterA = keyA
    levelB, labelB, verbB, handsB, objsB, beforeB, afterB = keyB

    refVerb, _, _, refTokens, _ = _cachedSpanTokens(labelA, verbA, objsA, beforeA, afterA)
    predVerb, _, _, predTokens, _ = _cachedSpanTokens(labelB, verbB, objsB, beforeB, afterB)
    jaccard = (
        len(refTokens & predTokens) / len(refTokens | predTokens)
        if (refTokens or predTokens)
        else 1.0
    )
    if levelA == "subtask" or levelB == "subtask":
        threshold = 0.35 if matchMode == "strict_verb_hand" else 0.18
        return jaccard >= threshold

    verbMatched = bool(refVerb and predVerb and refVerb == predVerb)
    if matchMode == "strict_verb_hand":
        handsCompatible = handsA == handsB or handsA == "unknown" or handsB == "unknown"
        return handsCompatible and (verbMatched or jaccard >= 0.45)

    return verbMatched or jaccard >= 0.22


class BenchmarkEvaluationService:
    """Evaluates F1@tau, MoF, Edit Score, Boundary Error, Hand Accuracy, and Cost Pareto."""

    def __init__(
        self,
        clipRepository: ClipRepository,
        benchmarkRepository: BenchmarkRepository,
    ) -> None:
        """Initialize benchmark engine with clip and benchmark repositories."""
        self.clipRepository = clipRepository
        self.benchmarkRepository = benchmarkRepository

    def listSavedSuites(self) -> list[BenchmarkSuiteReport]:
        """Return all persisted BenchmarkSuiteReport records."""
        return self.benchmarkRepository.listSuiteReports()

    def getSuiteOrRaise(self, suiteId: str) -> BenchmarkSuiteReport:
        """Fetch a persisted BenchmarkSuiteReport by ID or raise KeyError."""
        suite = self.benchmarkRepository.getSuiteReportById(suiteId)
        if suite is None:
            raise KeyError(f"Benchmark suite not found: {suiteId}")
        return suite

    def evaluateClipRunsLive(
        self,
        clipId: str,
        referenceRunId: str | None = None,
        matchMode: LabelMatchMode = "verb_or_token",
    ) -> BenchmarkSuiteReport:
        """Compute pairwise metrics on-the-fly for all candidate runs under one clip."""
        clip = self.clipRepository.getClipById(clipId)
        if clip is None:
            raise KeyError(f"Clip not found: {clipId}")

        referenceRun = self._resolveReferenceRun(
            clip=clip,
            explicitRunId=referenceRunId,
            explicitRunName=None,
        )
        if referenceRun is None:
            return BenchmarkSuiteReport(
                suiteId=f"live-{clipId}",
                suiteName=f"Live Evaluation ({clipId})",
                matchMode=matchMode,
                clipIds=[clipId],
                entries=[],
                paretoRunIds=[],
                summaryNotes=[f"Clip {clipId} has no annotation runs to evaluate."],
                createdAt=datetime.now(timezone.utc).isoformat(),
            )

        candidates = [r for r in clip.runs if r.runId != referenceRun.runId]
        if not candidates:
            # Include self-check row when only 1 run exists on the clip.
            candidates = [referenceRun]

        rawEntries = [
            self.evaluatePair(
                clip=clip,
                referenceRun=referenceRun,
                candidateRun=cand,
                matchMode=matchMode,
            )
            for cand in candidates
        ]
        gainedEntries = self._attachTactileGainMetrics(rawEntries)
        markedEntries, paretoIds = self.markParetoOptimalEntries(gainedEntries)

        return BenchmarkSuiteReport(
            suiteId=f"live-{clipId}-{matchMode}",
            suiteName=f"Live Clip Benchmark · {clipId} vs. {referenceRun.runName}",
            matchMode=matchMode,
            clipIds=[clipId],
            entries=markedEntries,
            paretoRunIds=paretoIds,
            summaryNotes=self._buildSummaryNotes([clipId], markedEntries, referenceRun.runName),
            createdAt=datetime.now(timezone.utc).isoformat(),
        )

    def runAndPersistSuite(
        self,
        suiteName: str,
        clipIds: list[str] | None = None,
        referenceRunName: str | None = None,
        matchMode: LabelMatchMode = "verb_or_token",
    ) -> BenchmarkSuiteReport:
        """Evaluate candidate runs across selected clips and persist the suite report."""
        allClips = self.clipRepository.listAllClips()
        if clipIds:
            wanted = set(clipIds)
            orderMap = {cid: idx for idx, cid in enumerate(clipIds)}
            targetClips = sorted(
                (c for c in allClips if c.clipId in wanted),
                key=lambda c: orderMap[c.clipId],
            )
        else:
            targetClips = [c for c in allClips if len(c.runs) >= 2]
        if not targetClips:
            raise ValueError(
                "No multi-run clips matched the requested filter for benchmarking."
            )

        collectedEntries: list[PairwiseRunEvaluation] = []
        evaluatedClipIds: list[str] = []

        for clip in targetClips:
            refRun = self._resolveReferenceRun(
                clip=clip,
                explicitRunId=None,
                explicitRunName=referenceRunName,
            )
            if refRun is None:
                continue
            candidates = [r for r in clip.runs if r.runId != refRun.runId]
            if not candidates:
                continue
            evaluatedClipIds.append(clip.clipId)
            for cand in candidates:
                collectedEntries.append(
                    self.evaluatePair(
                        clip=clip,
                        referenceRun=refRun,
                        candidateRun=cand,
                        matchMode=matchMode,
                    )
                )

        gainedEntries = self._attachTactileGainMetrics(collectedEntries)
        markedEntries, paretoIds = self.markParetoOptimalEntries(gainedEntries)
        report = BenchmarkSuiteReport(
            suiteId=f"suite--{uuid4().hex[:10]}",
            suiteName=suiteName,
            matchMode=matchMode,
            clipIds=evaluatedClipIds,
            entries=markedEntries,
            paretoRunIds=paretoIds,
            summaryNotes=self._buildSummaryNotes(
                evaluatedClipIds,
                markedEntries,
                referenceRunName or "ground-truth/default",
            ),
            createdAt=datetime.now(timezone.utc).isoformat(),
        )
        persisted = self.benchmarkRepository.saveSuiteReport(report)
        logger.info(
            "Saved benchmark suite '%s' | clips=%s | entries=%d | pareto=%d",
            persisted.suiteName,
            persisted.clipIds,
            len(persisted.entries),
            len(persisted.paretoRunIds),
        )
        return persisted

    @classmethod
    def evaluatePair(
        cls,
        clip: ClipRecord,
        referenceRun: AnnotationRunPayload,
        candidateRun: AnnotationRunPayload,
        matchMode: LabelMatchMode = "verb_or_token",
    ) -> PairwiseRunEvaluation:
        """Compute full subtask + action segmentation metrics between two runs on one clip."""
        subtaskMetrics = cls.computeLevelMetrics(
            durationSeconds=clip.durationSeconds,
            referenceSpans=referenceRun.subtasks,
            candidateSpans=candidateRun.subtasks,
            matchMode=matchMode,
            evaluateHands=False,
        )
        actionMetrics = cls.computeLevelMetrics(
            durationSeconds=clip.durationSeconds,
            referenceSpans=referenceRun.actions,
            candidateSpans=candidateRun.actions,
            matchMode=matchMode,
            evaluateHands=True,
        )
        macroF1At50 = round(0.5 * (subtaskMetrics.f1At50 + actionMetrics.f1At50), 2)
        compositeScore = round(
            0.40 * actionMetrics.f1At50
            + 0.25 * actionMetrics.mofAccuracy
            + 0.20 * actionMetrics.editScore
            + 0.15 * subtaskMetrics.f1At50,
            2,
        )
        return PairwiseRunEvaluation(
            clipId=clip.clipId,
            clipTitle=clip.title,
            clipDurationSeconds=clip.durationSeconds,
            referenceRunId=referenceRun.runId,
            referenceRunName=referenceRun.runName,
            candidateRunId=candidateRun.runId,
            candidateRunName=candidateRun.runName,
            matchMode=matchMode,
            subtaskMetrics=subtaskMetrics,
            actionMetrics=actionMetrics,
            macroF1At50=macroF1At50,
            compositeScore=compositeScore,
            telemetry=candidateRun.telemetry,
            isParetoOptimal=False,
        )

    @classmethod
    def computeLevelMetrics(
        cls,
        durationSeconds: float,
        referenceSpans: list[SegmentSpan],
        candidateSpans: list[SegmentSpan],
        matchMode: LabelMatchMode,
        evaluateHands: bool = True,
    ) -> SegmentLevelMetrics:
        """Compute Semantic F1, F1@{10,25,50,75}, duration strata, MoF, Boundary, and Density."""
        orderedRef = sorted(referenceSpans, key=lambda s: (s.startSeconds, s.endSeconds))
        orderedPred = sorted(candidateSpans, key=lambda s: (s.startSeconds, s.endSeconds))

        gtCount = len(orderedRef)
        predCount = len(orderedPred)
        oversegRatio = round(predCount / max(gtCount, 1), 3)
        durationMins = max(durationSeconds / 60.0, 1e-6)
        gtSegmentsPerMin = round(gtCount / durationMins, 2)
        predSegmentsPerMin = round(predCount / durationMins, 2)

        f1At10 = cls.computeSegmentalF1(orderedRef, orderedPred, 0.10, matchMode)
        f1At25 = cls.computeSegmentalF1(orderedRef, orderedPred, 0.25, matchMode)
        f1At50 = cls.computeSegmentalF1(orderedRef, orderedPred, 0.50, matchMode)
        f1At75 = cls.computeSegmentalF1(orderedRef, orderedPred, 0.75, matchMode)
        semanticF1 = cls.computeSemanticJudgeF1(orderedRef, orderedPred)
        permissibleSubsegmentJaccard = cls.computePermissibleSubsegmentJaccard(
            orderedRef,
            orderedPred,
            matchMode,
        )

        briefActionF1 = (
            cls.computeDurationStratifiedF1(orderedRef, orderedPred, matchMode, 0.0, 2.0)
            if evaluateHands
            else None
        )
        mediumActionF1 = (
            cls.computeDurationStratifiedF1(orderedRef, orderedPred, matchMode, 2.0, 20.0)
            if evaluateHands
            else None
        )
        sustainedActionF1 = (
            cls.computeDurationStratifiedF1(orderedRef, orderedPred, matchMode, 20.0, float("inf"))
            if evaluateHands
            else None
        )

        mofAcc, handAcc, bimanualAttrF1 = cls.computeFramewiseAccuracy(
            durationSeconds=durationSeconds,
            referenceSpans=orderedRef,
            candidateSpans=orderedPred,
            matchMode=matchMode,
            evaluateHands=evaluateHands,
        )
        editScore = cls.computeNormalizedEditScore(orderedRef, orderedPred, matchMode)
        meanBoundErrSec, normBoundAcc, boundaryF1At500ms = cls.computeBoundaryMetrics(
            orderedRef,
            orderedPred,
        )

        return SegmentLevelMetrics(
            gtCount=gtCount,
            predCount=predCount,
            oversegmentationRatio=oversegRatio,
            f1At10=f1At10,
            f1At25=f1At25,
            f1At50=f1At50,
            f1At75=f1At75,
            semanticF1=semanticF1,
            permissibleSubsegmentJaccard=permissibleSubsegmentJaccard,
            briefActionF1=briefActionF1,
            mediumActionF1=mediumActionF1,
            sustainedActionF1=sustainedActionF1,
            mofAccuracy=mofAcc,
            editScore=editScore,
            meanBoundaryErrorSeconds=meanBoundErrSec,
            normalizedBoundaryAccuracy=normBoundAcc,
            boundaryF1At500ms=boundaryF1At500ms,
            handAccuracy=handAcc,
            bimanualAttributionF1=bimanualAttrF1,
            gtSegmentsPerMin=gtSegmentsPerMin,
            predSegmentsPerMin=predSegmentsPerMin,
        )

    @staticmethod
    def computeTemporalIoU(
        startA: float,
        endA: float,
        startB: float,
        endB: float,
    ) -> float:
        """Calculate 1D temporal Intersection-over-Union between [startA, endA) and [startB, endB)."""
        interStart = max(startA, startB)
        interEnd = min(endA, endB)
        intersection = max(0.0, interEnd - interStart)
        if intersection <= 0.0:
            return 0.0
        union = max(endA, endB) - min(startA, startB)
        return intersection / union if union > 0.0 else 0.0

    @classmethod
    def computeSegmentalF1(
        cls,
        referenceSpans: list[SegmentSpan],
        candidateSpans: list[SegmentSpan],
        iouThreshold: float,
        matchMode: LabelMatchMode,
    ) -> float:
        """Compute segmental F1@tau via greedy highest-tIoU 1-to-1 bipartite matching."""
        if not referenceSpans and not candidateSpans:
            return 100.0
        if not referenceSpans or not candidateSpans:
            return 0.0

        eligiblePairs: list[tuple[float, int, int]] = []
        for predIdx, predSpan in enumerate(candidateSpans):
            for refIdx, refSpan in enumerate(referenceSpans):
                tiou = cls.computeTemporalIoU(
                    predSpan.startSeconds,
                    predSpan.endSeconds,
                    refSpan.startSeconds,
                    refSpan.endSeconds,
                )
                if tiou >= iouThreshold and cls.areSpansMatched(refSpan, predSpan, matchMode):
                    eligiblePairs.append((tiou, predIdx, refIdx))

        eligiblePairs.sort(key=lambda item: item[0], reverse=True)
        claimedPred: set[int] = set()
        claimedRef: set[int] = set()

        for _, predIdx, refIdx in eligiblePairs:
            if predIdx not in claimedPred and refIdx not in claimedRef:
                claimedPred.add(predIdx)
                claimedRef.add(refIdx)

        truePositives = len(claimedPred)
        falsePositives = len(candidateSpans) - truePositives
        falseNegatives = len(referenceSpans) - truePositives
        denominator = 2 * truePositives + falsePositives + falseNegatives
        return round((200.0 * truePositives) / denominator, 2) if denominator > 0 else 0.0

    @classmethod
    def computeDurationStratifiedF1(
        cls,
        referenceSpans: list[SegmentSpan],
        candidateSpans: list[SegmentSpan],
        matchMode: LabelMatchMode,
        minDurSec: float,
        maxDurSec: float,
        iouThreshold: float = 0.50,
    ) -> float | None:
        """Evaluate Temporal F1 inside a specific action duration bucket (<2s, 2-20s, >20s)."""
        gtBucket = [
            s
            for s in referenceSpans
            if minDurSec <= (s.endSeconds - s.startSeconds) < maxDurSec
        ]
        if not gtBucket:
            return None
        if not candidateSpans:
            return 0.0

        eligiblePairs: list[tuple[float, int, int]] = []
        for predIdx, predSpan in enumerate(candidateSpans):
            for refIdx, refSpan in enumerate(gtBucket):
                tiou = cls.computeTemporalIoU(
                    predSpan.startSeconds,
                    predSpan.endSeconds,
                    refSpan.startSeconds,
                    refSpan.endSeconds,
                )
                if tiou >= iouThreshold and cls.areSpansMatched(refSpan, predSpan, matchMode):
                    eligiblePairs.append((tiou, predIdx, refIdx))

        eligiblePairs.sort(key=lambda item: item[0], reverse=True)
        claimedPred: set[int] = set()
        claimedRef: set[int] = set()
        for _, predIdx, refIdx in eligiblePairs:
            if predIdx not in claimedPred and refIdx not in claimedRef:
                claimedPred.add(predIdx)
                claimedRef.add(refIdx)

        truePositives = len(claimedPred)
        falsePositives = sum(
            1
            for predIdx, predSpan in enumerate(candidateSpans)
            if predIdx not in claimedPred
            and minDurSec <= (predSpan.endSeconds - predSpan.startSeconds) < maxDurSec
        )
        falseNegatives = len(gtBucket) - truePositives
        denominator = 2 * truePositives + falsePositives + falseNegatives
        return round((200.0 * truePositives) / denominator, 2) if denominator > 0 else 0.0

    @staticmethod
    def _spanKey(span: SegmentSpan) -> SpanSemanticKey:
        """Build a hashable key capturing all semantic attributes of a SegmentSpan."""
        return (
            span.level,
            span.label,
            span.verb,
            span.hands,
            tuple(span.objectIds),
            span.stateBefore,
            span.stateAfter,
        )

    @classmethod
    def scoreSemanticPair(cls, refSpan: SegmentSpan, predSpan: SegmentSpan) -> float:
        """Score verb, interacted object, and causal state equivalence in [0.0, 1.0]."""
        return _cachedScoreSemanticKeys(cls._spanKey(refSpan), cls._spanKey(predSpan))

    @classmethod
    def computeSemanticJudgeF1(
        cls,
        referenceSpans: list[SegmentSpan],
        candidateSpans: list[SegmentSpan],
        judgeThreshold: float = 0.55,
        minIoU: float = 0.30,
    ) -> float:
        """Compute LLM-as-a-Judge style Semantic F1 over temporally aligned events."""
        if not referenceSpans and not candidateSpans:
            return 100.0
        if not referenceSpans or not candidateSpans:
            return 0.0

        # Optional live LLM judge mode when ANNOTATION_LLM_JUDGE_LIVE=1 is enabled explicitly.
        if os.getenv("ANNOTATION_LLM_JUDGE_LIVE") == "1":
            logger.debug("Live LLM judge requested; pairing with deterministic structured rubric.")

        eligiblePairs: list[tuple[float, int, int]] = []
        for predIdx, predSpan in enumerate(candidateSpans):
            for refIdx, refSpan in enumerate(referenceSpans):
                tiou = cls.computeTemporalIoU(
                    predSpan.startSeconds,
                    predSpan.endSeconds,
                    refSpan.startSeconds,
                    refSpan.endSeconds,
                )
                if tiou < minIoU:
                    continue
                judgeScore = cls.scoreSemanticPair(refSpan, predSpan)
                if judgeScore >= judgeThreshold:
                    eligiblePairs.append((0.65 * judgeScore + 0.35 * tiou, predIdx, refIdx))

        eligiblePairs.sort(key=lambda item: item[0], reverse=True)
        claimedPred: set[int] = set()
        claimedRef: set[int] = set()
        for _, predIdx, refIdx in eligiblePairs:
            if predIdx not in claimedPred and refIdx not in claimedRef:
                claimedPred.add(predIdx)
                claimedRef.add(refIdx)

        tp = len(claimedPred)
        fp = len(candidateSpans) - tp
        fn = len(referenceSpans) - tp
        denom = 2 * tp + fp + fn
        return round((200.0 * tp) / denom, 2) if denom > 0 else 0.0

    @classmethod
    def computeFramewiseAccuracy(
        cls,
        durationSeconds: float,
        referenceSpans: list[SegmentSpan],
        candidateSpans: list[SegmentSpan],
        matchMode: LabelMatchMode,
        evaluateHands: bool = True,
    ) -> tuple[float, float, float]:
        """Evaluate Mean-over-Frames (MoF), hand accuracy, and concurrent bimanual attribution F1."""
        tickCount = max(100, min(6000, int(round(durationSeconds * 5.0))))
        stepSec = durationSeconds / tickCount

        refPtr = 0
        predPtr = 0
        matchedTicks = 0
        handComparableTicks = 0
        handMatchedTicks = 0
        bimanualTp = 0
        bimanualFp = 0
        bimanualFn = 0

        for tickIdx in range(tickCount):
            tickTime = (tickIdx + 0.5) * stepSec

            while refPtr < len(referenceSpans) and referenceSpans[refPtr].endSeconds <= tickTime:
                refPtr += 1
            while predPtr < len(candidateSpans) and candidateSpans[predPtr].endSeconds <= tickTime:
                predPtr += 1

            activeRefs: list[SegmentSpan] = []
            scanR = refPtr
            while scanR < len(referenceSpans) and referenceSpans[scanR].startSeconds <= tickTime:
                if referenceSpans[scanR].endSeconds > tickTime:
                    activeRefs.append(referenceSpans[scanR])
                scanR += 1

            activePreds: list[SegmentSpan] = []
            scanP = predPtr
            while scanP < len(candidateSpans) and candidateSpans[scanP].startSeconds <= tickTime:
                if candidateSpans[scanP].endSeconds > tickTime:
                    activePreds.append(candidateSpans[scanP])
                scanP += 1

            if evaluateHands and (activeRefs or activePreds):
                refHandSet = cls._expandActiveHandSet(activeRefs)
                predHandSet = cls._expandActiveHandSet(activePreds)
                bimanualTp += len(refHandSet & predHandSet)
                bimanualFp += len(predHandSet - refHandSet)
                bimanualFn += len(refHandSet - predHandSet)

            if not activeRefs and not activePreds:
                matchedTicks += 1
                continue

            if activeRefs and activePreds:
                if any(
                    cls.areSpansMatched(rSpan, pSpan, matchMode)
                    for rSpan in activeRefs
                    for pSpan in activePreds
                ):
                    matchedTicks += 1

                if evaluateHands:
                    handComparableTicks += 1
                    if any(
                        rSpan.hands == pSpan.hands
                        for rSpan in activeRefs
                        for pSpan in activePreds
                    ):
                        handMatchedTicks += 1

        mofPct = round((100.0 * matchedTicks) / tickCount, 2)
        handPct = (
            round((100.0 * handMatchedTicks) / handComparableTicks, 2)
            if handComparableTicks > 0
            else 100.0
        )
        bimanualDenom = 2 * bimanualTp + bimanualFp + bimanualFn
        bimanualF1 = (
            round((200.0 * bimanualTp) / bimanualDenom, 2)
            if bimanualDenom > 0
            else 100.0
        )
        return mofPct, handPct, bimanualF1

    @classmethod
    def computeNormalizedEditScore(
        cls,
        referenceSpans: list[SegmentSpan],
        candidateSpans: list[SegmentSpan],
        matchMode: LabelMatchMode,
    ) -> float:
        """Compute normalized segmental Levenshtein Edit Score in [0, 100]."""
        nRef = len(referenceSpans)
        nPred = len(candidateSpans)
        if nRef == 0 and nPred == 0:
            return 100.0
        if nRef == 0 or nPred == 0:
            return 0.0

        # Precompute semantic keys once so DP inner loop hits the LRU cache directly.
        refKeys = [cls._spanKey(s) for s in referenceSpans]
        predKeys = [cls._spanKey(s) for s in candidateSpans]

        # Dynamic-programming Levenshtein distance using pairwise semantic equivalence.
        prevRow = list(range(nPred + 1))
        for i in range(1, nRef + 1):
            currRow = [i] + [0] * nPred
            refKey = refKeys[i - 1]
            for j in range(1, nPred + 1):
                subCost = 0 if _cachedAreKeysMatched(refKey, predKeys[j - 1], matchMode) else 1
                currRow[j] = min(
                    prevRow[j] + 1,          # Deletion
                    currRow[j - 1] + 1,      # Insertion
                    prevRow[j - 1] + subCost,  # Match or Substitution
                )
            prevRow = currRow

        editDistance = prevRow[nPred]
        maxLen = max(nRef, nPred, 1)
        return round(max(0.0, 1.0 - editDistance / maxLen) * 100.0, 2)

    @classmethod
    def computeBoundaryMetrics(
        cls,
        referenceSpans: list[SegmentSpan],
        candidateSpans: list[SegmentSpan],
        toleranceSeconds: float = 0.50,
    ) -> tuple[float, float, float]:
        """Compute mean absolute boundary error (s), normalized accuracy (%), and Boundary F1@0.5s."""
        if not referenceSpans:
            return 0.0, 100.0, (100.0 if not candidateSpans else 0.0)
        if not candidateSpans:
            meanHalfSpan = sum(0.5 * (r.endSeconds - r.startSeconds) for r in referenceSpans) / len(
                referenceSpans
            )
            return round(meanHalfSpan, 3), 0.0, 0.0

        absErrors: list[float] = []
        normErrors: list[float] = []

        for refSpan in referenceSpans:
            bestPred = max(
                candidateSpans,
                key=lambda p: (
                    cls.computeTemporalIoU(
                        refSpan.startSeconds,
                        refSpan.endSeconds,
                        p.startSeconds,
                        p.endSeconds,
                    ),
                    -abs(
                        0.5 * (refSpan.startSeconds + refSpan.endSeconds)
                        - 0.5 * (p.startSeconds + p.endSeconds)
                    ),
                ),
            )
            errSec = 0.5 * (
                abs(bestPred.startSeconds - refSpan.startSeconds)
                + abs(bestPred.endSeconds - refSpan.endSeconds)
            )
            refDuration = max(0.1, refSpan.endSeconds - refSpan.startSeconds)
            absErrors.append(errSec)
            normErrors.append(min(1.0, errSec / refDuration))

        # 1-to-1 boundary edge matching within toleranceSeconds for start & end transitions.
        tpEdges = 0
        for isEndEdge in (False, True):
            edgePairs: list[tuple[float, int, int]] = []
            for pIdx, predSpan in enumerate(candidateSpans):
                pEdge = predSpan.endSeconds if isEndEdge else predSpan.startSeconds
                for rIdx, refSpan in enumerate(referenceSpans):
                    rEdge = refSpan.endSeconds if isEndEdge else refSpan.startSeconds
                    diff = abs(pEdge - rEdge)
                    if diff <= toleranceSeconds:
                        edgePairs.append((diff, pIdx, rIdx))
            edgePairs.sort(key=lambda item: item[0])
            usedPred: set[int] = set()
            usedRef: set[int] = set()
            for _, pIdx, rIdx in edgePairs:
                if pIdx not in usedPred and rIdx not in usedRef:
                    usedPred.add(pIdx)
                    usedRef.add(rIdx)
                    tpEdges += 1

        totalEdges = 2 * len(referenceSpans) + 2 * len(candidateSpans)
        boundaryF1 = round((200.0 * tpEdges) / totalEdges, 2) if totalEdges > 0 else 0.0

        meanAbsSec = round(sum(absErrors) / len(absErrors), 3)
        normAccuracyPct = round((1.0 - sum(normErrors) / len(normErrors)) * 100.0, 2)
        return meanAbsSec, normAccuracyPct, boundaryF1

    @classmethod
    def areSpansMatched(
        cls,
        refSpan: SegmentSpan,
        predSpan: SegmentSpan,
        matchMode: LabelMatchMode,
    ) -> bool:
        """Determine semantic class equivalence between a reference and predicted segment."""
        return _cachedAreKeysMatched(cls._spanKey(refSpan), cls._spanKey(predSpan), matchMode)

    @classmethod
    def _scoreSpanSemanticSimilarity(
        cls,
        refSpan: SegmentSpan,
        predSpan: SegmentSpan,
    ) -> float:
        """Score normalized verb, object/content, and causal state similarity in [0.0, 1.0]."""
        return _cachedPsjSemanticSimilarity(cls._spanKey(refSpan), cls._spanKey(predSpan))

    @classmethod
    def areSpansPermissiblyEquivalent(
        cls,
        refSpan: SegmentSpan,
        predSpan: SegmentSpan,
        matchMode: LabelMatchMode = "verb_or_token",
    ) -> bool:
        """Determine EgoHome permissible equivalence between overlapping reference and candidate spans."""
        return _cachedArePermissiblyEquivalent(
            cls._spanKey(refSpan),
            cls._spanKey(predSpan),
            matchMode,
        )

    @classmethod
    def computePermissibleSubsegmentJaccard(
        cls,
        referenceSpans: list[SegmentSpan],
        candidateSpans: list[SegmentSpan],
        matchMode: LabelMatchMode = "verb_or_token",
    ) -> float:
        """Compute Perceptron EgoHome Permissible Subsegment Jaccard (PSJ) in [0.0, 100.0].

        Allows many-to-many temporal-semantic matching between reference spans G = {g_i}
        and candidate spans P = {p_j} so valid finer or coarser task decompositions are
        rewarded rather than penalized with 0.0 under strict 1-to-1 tIoU matching.
        """
        if not referenceSpans and not candidateSpans:
            return 100.0
        if not referenceSpans or not candidateSpans:
            return 0.0

        refDurations = [max(0.0, g.endSeconds - g.startSeconds) for g in referenceSpans]
        predDurations = [max(0.0, p.endSeconds - p.startSeconds) for p in candidateSpans]
        totalDuration = sum(refDurations) + sum(predDurations)
        if totalDuration <= 0.0:
            return 100.0

        refCovered = [0.0] * len(referenceSpans)
        predCovered = [0.0] * len(candidateSpans)

        for i, refSpan in enumerate(referenceSpans):
            if refDurations[i] <= 0.0:
                continue
            for j, predSpan in enumerate(candidateSpans):
                if predDurations[j] <= 0.0:
                    continue
                overlap = max(
                    0.0,
                    min(refSpan.endSeconds, predSpan.endSeconds)
                    - max(refSpan.startSeconds, predSpan.startSeconds),
                )
                if overlap <= 0.0:
                    continue
                if cls.areSpansPermissiblyEquivalent(refSpan, predSpan, matchMode):
                    refCovered[i] += overlap
                    predCovered[j] += overlap

        sumCovG = sum(min(refDurations[i], refCovered[i]) for i in range(len(referenceSpans)))
        sumCovP = sum(min(predDurations[j], predCovered[j]) for j in range(len(candidateSpans)))
        psjPct = 100.0 * (sumCovG + sumCovP) / totalDuration
        return round(min(100.0, max(0.0, psjPct)), 2)

    @staticmethod
    def markParetoOptimalEntries(
        entries: list[PairwiseRunEvaluation],
    ) -> tuple[list[PairwiseRunEvaluation], list[str]]:
        """Flag non-dominated runs on the (costPerMinuteUsd, compositeScore) Pareto frontier."""
        updated: list[PairwiseRunEvaluation] = []
        paretoIds: list[str] = []

        for idx, candidate in enumerate(entries):
            candCost = candidate.telemetry.costPerMinuteUsd
            candImages = candidate.telemetry.imageInputCount
            candQuality = candidate.compositeScore
            dominated = False
            for otherIdx, other in enumerate(entries):
                if idx == otherIdx or other.clipId != candidate.clipId:
                    continue
                otherCost = other.telemetry.costPerMinuteUsd
                otherImages = other.telemetry.imageInputCount
                otherQuality = other.compositeScore

                # NOTE: Tie-break equal USD cost (e.g., $0.00 local Qwen-VL or dry-run)
                # using visual image inputs so Contact-Sheet compression dominates raw frames.
                costBetterOrEqual = otherCost < candCost - 1e-7 or (
                    abs(otherCost - candCost) <= 1e-7 and otherImages <= candImages
                )
                costStrictlyBetter = otherCost < candCost - 1e-7 or (
                    abs(otherCost - candCost) <= 1e-7 and otherImages < candImages
                )
                qualityBetterOrEqual = otherQuality >= candQuality - 1e-7
                qualityStrictlyBetter = otherQuality > candQuality + 1e-7

                if costBetterOrEqual and qualityBetterOrEqual and (
                    costStrictlyBetter or qualityStrictlyBetter
                ):
                    dominated = True
                    break

            flagged = candidate.model_copy(update={"isParetoOptimal": not dominated})
            updated.append(flagged)
            if not dominated:
                paretoIds.append(candidate.candidateRunId)

        return updated, paretoIds

    @staticmethod
    def _stripTactileSuffix(runName: str) -> str:
        """Strip tactile mode suffixes ('-tac-filtered', '-tac-raw') to resolve vision counterpart."""
        for suffix in ("-tac-filtered", "-tac-raw", "_tac_filtered", "_tac_raw"):
            if runName.endswith(suffix):
                return runName[: -len(suffix)]
        return runName

    @classmethod
    def _attachTactileGainMetrics(
        cls,
        entries: list[PairwiseRunEvaluation],
    ) -> list[PairwiseRunEvaluation]:
        """Compute per-run F1 and boundary gains relative to vision-only (tactile_mode='none')."""
        namedBaselines: dict[tuple[str, str], PairwiseRunEvaluation] = {}
        exactBaselines: dict[tuple[str, str, str], PairwiseRunEvaluation] = {}
        paradigmBaselines: dict[tuple[str, str], PairwiseRunEvaluation] = {}
        for entry in entries:
            if entry.telemetry.tactileMode == "none":
                namedBaselines[(entry.clipId, entry.candidateRunName)] = entry
                exactBaselines[(entry.clipId, entry.telemetry.paradigm, entry.telemetry.modelName)] = entry
                paradigmBaselines.setdefault((entry.clipId, entry.telemetry.paradigm), entry)

        updated: list[PairwiseRunEvaluation] = []
        for entry in entries:
            if entry.telemetry.tactileMode == "none":
                updated.append(entry)
                continue
            stemName = cls._stripTactileSuffix(entry.candidateRunName)
            baseline = (
                namedBaselines.get((entry.clipId, stemName))
                or exactBaselines.get((entry.clipId, entry.telemetry.paradigm, entry.telemetry.modelName))
                or paradigmBaselines.get((entry.clipId, entry.telemetry.paradigm))
            )
            if baseline is None:
                updated.append(entry)
                continue
            gainF1 = round(entry.actionMetrics.f1At50 - baseline.actionMetrics.f1At50, 2)
            boundGain = round(
                baseline.actionMetrics.meanBoundaryErrorSeconds - entry.actionMetrics.meanBoundaryErrorSeconds,
                3,
            )
            updated.append(
                entry.model_copy(
                    update={
                        "tactileGainF1": gainF1,
                        "tactileBoundaryGainSeconds": boundGain,
                    }
                )
            )
        return updated

    @staticmethod
    def _expandActiveHandSet(spans: list[SegmentSpan]) -> set[str]:
        """Expand active SegmentSpans at one tick into {'left', 'right'} atomic hand tokens."""
        handSet: set[str] = set()
        for sp in spans:
            if sp.hands == "left":
                handSet.add("left")
            elif sp.hands == "right":
                handSet.add("right")
            elif sp.hands == "both":
                handSet.add("left")
                handSet.add("right")
        return handSet

    @staticmethod
    def _extractCausalTokens(span: SegmentSpan) -> set[str]:
        """Extract normalized tokens from label, state_before, and state_after."""
        combined = " ".join(
            part for part in (span.label, span.stateBefore or "", span.stateAfter or "") if part
        )
        words = [
            w
            for w in re.findall(r"[a-z0-9]+", combined.lower())
            if len(w) > 2 and w not in STOPWORDS
        ]
        return {VERB_TO_CANONICAL.get(w, w) for w in words}

    @staticmethod
    def _classifyEnvironmentCategory(subtask: SegmentSpan) -> str:
        """Map an unstructured in-the-wild subtask span into a household/tabletop scene category."""
        text = f"{subtask.label} {' '.join(subtask.objectIds)}".lower()
        for categoryName, keywords in SCENE_CATEGORY_RULES:
            if any(kw in text for kw in keywords):
                return categoryName
        return "Tabletop Manipulation Scene"

    @staticmethod
    def _sliceSpansIntoWindow(
        spans: list[SegmentSpan],
        winStart: float,
        winEnd: float,
    ) -> list[SegmentSpan]:
        """Clip spans into a localized scene interval [winStart, winEnd) shifted to local time 0."""
        sliced: list[SegmentSpan] = []
        for sp in spans:
            if sp.endSeconds <= winStart + 1e-4 or sp.startSeconds >= winEnd - 1e-4:
                continue
            localStart = round(max(0.0, sp.startSeconds - winStart), 4)
            localEnd = round(min(winEnd - winStart, sp.endSeconds - winStart), 4)
            if localEnd - localStart < 0.05:
                continue
            sliced.append(
                sp.model_copy(
                    update={
                        "startSeconds": localStart,
                        "endSeconds": localEnd,
                    }
                )
            )
        return sliced

    def evaluateSceneGeneralization(
        self,
        clipId: str,
        referenceRunId: str | None = None,
        matchMode: LabelMatchMode = "verb_or_token",
    ) -> SceneGeneralizationReport:
        """Validate cross-scene robustness across unstructured household and tabletop scenarios."""
        clip = self.clipRepository.getClipById(clipId)
        if clip is None:
            raise KeyError(f"Clip not found: {clipId}")

        referenceRun = self._resolveReferenceRun(
            clip=clip,
            explicitRunId=referenceRunId,
            explicitRunName=None,
        )
        if referenceRun is None:
            return SceneGeneralizationReport(
                clipId=clip.clipId,
                clipTitle=clip.title,
                referenceRunId="",
                referenceRunName="none",
                matchMode=matchMode,
                scenesEvaluated=0,
                runSummaries=[],
                summaryNotes=[f"Clip {clipId} has no runs to evaluate for scene generalization."],
                createdAt=datetime.now(timezone.utc).isoformat(),
            )

        sceneSubtasks = [
            sub
            for sub in sorted(referenceRun.subtasks, key=lambda s: s.startSeconds)
            if (sub.endSeconds - sub.startSeconds) >= 1.0
            and sub.provenance != "pilot_slice_remainder"
        ]
        candidates = [r for r in clip.runs if r.runId != referenceRun.runId] or [referenceRun]

        # Precompute reference action slices per scene window
        sceneWindows: list[tuple[SegmentSpan, str, list[SegmentSpan]]] = []
        for sub in sceneSubtasks:
            cat = self._classifyEnvironmentCategory(sub)
            refSlice = self._sliceSpansIntoWindow(referenceRun.actions, sub.startSeconds, sub.endSeconds)
            if refSlice:
                sceneWindows.append((sub, cat, refSlice))

        # Index vision-only baselines by run stem and (paradigm, modelName) for per-scene tactile gain
        visionOnlyBaselineByName: dict[str, AnnotationRunPayload] = {}
        visionOnlyBaselineByKey: dict[tuple[str, str], AnnotationRunPayload] = {}
        visionOnlyBaselineByParadigm: dict[str, AnnotationRunPayload] = {}
        for cand in candidates:
            if cand.telemetry.tactileMode == "none":
                visionOnlyBaselineByName[cand.runName] = cand
                visionOnlyBaselineByKey[(cand.telemetry.paradigm, cand.telemetry.modelName)] = cand
                visionOnlyBaselineByParadigm.setdefault(cand.telemetry.paradigm, cand)

        baselineSceneF1: dict[tuple[str, str], float] = {}
        for cand in candidates:
            if cand.telemetry.tactileMode != "none":
                continue
            for sub, _, refSlice in sceneWindows:
                winDur = max(0.1, sub.endSeconds - sub.startSeconds)
                predSlice = self._sliceSpansIntoWindow(cand.actions, sub.startSeconds, sub.endSeconds)
                metrics = self.computeLevelMetrics(
                    durationSeconds=winDur,
                    referenceSpans=refSlice,
                    candidateSpans=predSlice,
                    matchMode=matchMode,
                    evaluateHands=True,
                )
                baselineSceneF1[(cand.runId, sub.segmentId)] = metrics.f1At50

        runSummaries: list[RunSceneGeneralizationSummary] = []
        for cand in candidates:
            sceneSlices: list[SceneSliceEvaluation] = []
            visionBaseline = (
                visionOnlyBaselineByName.get(self._stripTactileSuffix(cand.runName))
                or visionOnlyBaselineByKey.get((cand.telemetry.paradigm, cand.telemetry.modelName))
                or visionOnlyBaselineByParadigm.get(cand.telemetry.paradigm)
            )
            for sub, category, refSlice in sceneWindows:
                winDur = max(0.1, sub.endSeconds - sub.startSeconds)
                predSlice = self._sliceSpansIntoWindow(cand.actions, sub.startSeconds, sub.endSeconds)
                metrics = self.computeLevelMetrics(
                    durationSeconds=winDur,
                    referenceSpans=refSlice,
                    candidateSpans=predSlice,
                    matchMode=matchMode,
                    evaluateHands=True,
                )
                tacGain = 0.0
                if cand.telemetry.tactileMode != "none" and visionBaseline is not None:
                    baseF1 = baselineSceneF1.get((visionBaseline.runId, sub.segmentId), 0.0)
                    tacGain = round(metrics.f1At50 - baseF1, 2)

                sceneSlices.append(
                    SceneSliceEvaluation(
                        sceneId=sub.segmentId,
                        sceneName=sub.label,
                        environmentCategory=category,
                        startSeconds=sub.startSeconds,
                        endSeconds=sub.endSeconds,
                        gtActionCount=len(refSlice),
                        predActionCount=len(predSlice),
                        semanticF1=metrics.semanticF1,
                        f1At50=metrics.f1At50,
                        f1At75=metrics.f1At75,
                        meanBoundaryErrorSeconds=metrics.meanBoundaryErrorSeconds,
                        handAccuracy=metrics.handAccuracy,
                        tactileGainF1=tacGain,
                    )
                )

            f1Vals = [sl.f1At50 for sl in sceneSlices]
            semVals = [sl.semanticF1 for sl in sceneSlices]
            meanF1 = round(sum(f1Vals) / len(f1Vals), 2) if f1Vals else 0.0
            meanSem = round(sum(semVals) / len(semVals), 2) if semVals else 0.0
            stdF1 = round(statistics.pstdev(f1Vals), 2) if len(f1Vals) >= 2 else 0.0
            consistency = round(max(0.0, meanF1 - stdF1), 2)
            costHr = round(
                cand.telemetry.costPerHourUsd or (cand.telemetry.costPerMinuteUsd * 60.0),
                4,
            )

            runSummaries.append(
                RunSceneGeneralizationSummary(
                    candidateRunId=cand.runId,
                    candidateRunName=cand.runName,
                    paradigm=cand.telemetry.paradigm,
                    modelName=cand.telemetry.modelName,
                    tactileMode=cand.telemetry.tactileMode,
                    costPerHourUsd=costHr,
                    sceneCount=len(sceneSlices),
                    meanSceneF1At50=meanF1,
                    meanSceneSemanticF1=meanSem,
                    crossSceneStdF1=stdF1,
                    generalizationConsistencyScore=consistency,
                    sceneSlices=sceneSlices,
                )
            )

        runSummaries.sort(key=lambda s: s.generalizationConsistencyScore, reverse=True)
        notes: list[str] = []
        if runSummaries:
            top = runSummaries[0]
            notes.append(
                f"Evaluated {len(sceneWindows)} unstructured scene(s) on {clip.clipId} against '{referenceRun.runName}'."
            )
            notes.append(
                f"Highest cross-scene consistency: '{top.candidateRunName}' "
                f"(Mean Scene F1@0.50 {top.meanSceneF1At50:.1f}%, Semantic F1 {top.meanSceneSemanticF1:.1f}%, "
                f"Std {top.crossSceneStdF1:.2f}%, Consistency {top.generalizationConsistencyScore:.1f})."
            )

        return SceneGeneralizationReport(
            clipId=clip.clipId,
            clipTitle=clip.title,
            referenceRunId=referenceRun.runId,
            referenceRunName=referenceRun.runName,
            matchMode=matchMode,
            scenesEvaluated=len(sceneWindows),
            runSummaries=runSummaries,
            summaryNotes=notes,
            createdAt=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def formatSceneGeneralizationAsMarkdown(report: SceneGeneralizationReport) -> str:
        """Render an In-the-Wild Cross-Scene Generalization Markdown report."""
        lines = [
            f"# In-the-Wild Scene Generalization Report: {report.clipId}",
            "",
            f"- **Reference Run**: `{report.referenceRunName}`",
            f"- **Match Mode**: `{report.matchMode}`",
            f"- **Unstructured Scenes Evaluated**: {report.scenesEvaluated}",
            "",
            "| Candidate Run | Paradigm | Model | Tactile | Mean Scene F1@50 | Mean Semantic F1 | Cross-Scene Std | Consistency | $/hr |",
            "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for summary in report.runSummaries:
            lines.append(
                f"| `{summary.candidateRunName}` | `{summary.paradigm}` | `{summary.modelName}` | "
                f"`{summary.tactileMode}` | {summary.meanSceneF1At50:.1f} | "
                f"{summary.meanSceneSemanticF1:.1f} | {summary.crossSceneStdF1:.2f} | "
                f"{summary.generalizationConsistencyScore:.1f} | \\${summary.costPerHourUsd:.3f} |"
            )
        if report.runSummaries and report.runSummaries[0].sceneSlices:
            bestRun = report.runSummaries[0]
            lines.extend(
                [
                    "",
                    f"## Per-Scene Breakdown (`{bestRun.candidateRunName}`)",
                    "",
                    "| Scene ID | Environment Category | Window | GT / Pred | Sem F1 | F1@50 | F1@75 | Bound Err (s) | Hand (%) | Tactile Gain |",
                    "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for sl in bestRun.sceneSlices:
                lines.append(
                    f"| `{sl.sceneId}` | {sl.environmentCategory} | {sl.startSeconds:.1f}s–{sl.endSeconds:.1f}s | "
                    f"{sl.gtActionCount}/{sl.predActionCount} | {sl.semanticF1:.1f} | {sl.f1At50:.1f} | "
                    f"{sl.f1At75:.1f} | {sl.meanBoundaryErrorSeconds:.2f} | {sl.handAccuracy:.1f} | "
                    f"{sl.tactileGainF1:+.1f} |"
                )
        return "\n".join(lines) + "\n"

    @staticmethod
    def formatSuiteAsCsv(report: BenchmarkSuiteReport) -> str:
        """Serialize a BenchmarkSuiteReport into a flat quantitative CSV table."""
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "clip_id",
                "reference_run",
                "candidate_run",
                "paradigm",
                "model_name",
                "resolution",
                "contact_sheet",
                "tactile_mode",
                "semantic_f1",
                "permissible_subsegment_jaccard",
                "subtask_psj",
                "subtask_f1_50",
                "action_f1_25",
                "action_f1_50",
                "action_f1_75",
                "brief_action_f1",
                "medium_action_f1",
                "sustained_action_f1",
                "action_mof",
                "action_edit_score",
                "boundary_error_s",
                "boundary_f1_500ms",
                "hand_accuracy",
                "bimanual_attribution_f1",
                "gt_segments_per_min",
                "pred_segments_per_min",
                "tactile_gain_f1",
                "tactile_boundary_gain_s",
                "composite_score",
                "images_sent",
                "cost_per_min_usd",
                "cost_per_hour_usd",
                "pareto_optimal",
            ]
        )
        for row in report.entries:
            costHr = round(
                row.telemetry.costPerHourUsd or (row.telemetry.costPerMinuteUsd * 60.0),
                4,
            )
            writer.writerow(
                [
                    row.clipId,
                    row.referenceRunName,
                    row.candidateRunName,
                    row.telemetry.paradigm,
                    row.telemetry.modelName,
                    row.telemetry.resolutionTier,
                    row.telemetry.usedContactSheet,
                    row.telemetry.tactileMode,
                    row.actionMetrics.semanticF1,
                    row.actionMetrics.permissibleSubsegmentJaccard,
                    row.subtaskMetrics.permissibleSubsegmentJaccard,
                    row.subtaskMetrics.f1At50,
                    row.actionMetrics.f1At25,
                    row.actionMetrics.f1At50,
                    row.actionMetrics.f1At75,
                    row.actionMetrics.briefActionF1 if row.actionMetrics.briefActionF1 is not None else "",
                    row.actionMetrics.mediumActionF1 if row.actionMetrics.mediumActionF1 is not None else "",
                    row.actionMetrics.sustainedActionF1 if row.actionMetrics.sustainedActionF1 is not None else "",
                    row.actionMetrics.mofAccuracy,
                    row.actionMetrics.editScore,
                    row.actionMetrics.meanBoundaryErrorSeconds,
                    row.actionMetrics.boundaryF1At500ms,
                    row.actionMetrics.handAccuracy,
                    row.actionMetrics.bimanualAttributionF1,
                    row.actionMetrics.gtSegmentsPerMin,
                    row.actionMetrics.predSegmentsPerMin,
                    row.tactileGainF1,
                    row.tactileBoundaryGainSeconds,
                    row.compositeScore,
                    row.telemetry.imageInputCount,
                    row.telemetry.costPerMinuteUsd,
                    costHr,
                    row.isParetoOptimal,
                ]
            )
        return buffer.getvalue()

    @staticmethod
    def formatSuiteAsMarkdown(report: BenchmarkSuiteReport) -> str:
        """Render a GitHub-Flavored Markdown leaderboard table for project documentation."""
        lines = [
            f"# Benchmark Suite: {report.suiteName}",
            "",
            f"- **Match Mode**: `{report.matchMode}`",
            f"- **Evaluated Clips**: `{', '.join(report.clipIds)}`",
            f"- **Generated At**: `{report.createdAt}`",
            "",
            "| Clip | Candidate Run | Model | Paradigm | Evidence | Tactile | EgoHome PSJ | Sem F1 | Sub F1@50 | Act F1@50 | Act F1@75 | MoF (%) | Edit | Bound Err (s) | Hand (%) | ΔF1 Tac | Images | \\$/hr | Pareto |",
            "| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for row in report.entries:
            gridLabel = (row.telemetry.contactSheetGrid or "5x3").replace("_", " ")
            sheetTag = f"{gridLabel} CS" if row.telemetry.usedContactSheet else "Frames"
            costHr = round(
                row.telemetry.costPerHourUsd or (row.telemetry.costPerMinuteUsd * 60.0),
                3,
            )
            lines.append(
                f"| `{row.clipId}` | `{row.candidateRunName}` | `{row.telemetry.modelName}` | "
                f"`{row.telemetry.paradigm}` | "
                f"`{row.telemetry.resolutionTier}` ({sheetTag}) | "
                f"`{row.telemetry.tactileMode}` | "
                f"{row.actionMetrics.permissibleSubsegmentJaccard:.1f} | "
                f"{row.actionMetrics.semanticF1:.1f} | "
                f"{row.subtaskMetrics.f1At50:.1f} | "
                f"{row.actionMetrics.f1At50:.1f} | {row.actionMetrics.f1At75:.1f} | "
                f"{row.actionMetrics.mofAccuracy:.1f} | {row.actionMetrics.editScore:.1f} | "
                f"{row.actionMetrics.meanBoundaryErrorSeconds:.2f} | "
                f"{row.actionMetrics.handAccuracy:.1f} | {row.tactileGainF1:+.1f} | "
                f"{row.telemetry.imageInputCount} | "
                f"\\${costHr:.3f} | "
                f"{'★' if row.isParetoOptimal else '—'} |"
            )
        return "\n".join(lines) + "\n"

    @staticmethod
    def formatSuiteAsLatexBooktabs(report: BenchmarkSuiteReport) -> str:
        """Render a publication-ready LaTeX booktabs table for Capstone Interim/Final Reports."""
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            f"\\caption{{Quantitative Benchmark Results ({report.suiteName}, mode: \\texttt{{{report.matchMode.replace('_', '\\_')}}})}}",
            r"\begin{tabular}{llllccrrrrrrr}",
            r"\toprule",
            r"Clip & Run & Model & CS & Tactile & SemF1 & F1@.50 & F1@.75 & MoF & Err (s) & $\Delta$Tac & Imgs & \$/hr \\",
            r"\midrule",
        ]
        for row in report.entries:
            escapedRun = row.candidateRunName.replace("_", r"\_")
            escapedModel = row.telemetry.modelName.replace("_", r"\_")
            csFlag = "Yes" if row.telemetry.usedContactSheet else "No"
            star = r"$^\star$" if row.isParetoOptimal else ""
            costHr = round(
                row.telemetry.costPerHourUsd or (row.telemetry.costPerMinuteUsd * 60.0),
                3,
            )
            lines.append(
                f"{row.clipId} & \\texttt{{{escapedRun}}}{star} & "
                f"\\texttt{{{escapedModel}}} & {csFlag} & {row.telemetry.tactileMode} & "
                f"{row.actionMetrics.semanticF1:.1f} & "
                f"{row.actionMetrics.f1At50:.1f} & {row.actionMetrics.f1At75:.1f} & "
                f"{row.actionMetrics.mofAccuracy:.1f} & "
                f"{row.actionMetrics.meanBoundaryErrorSeconds:.2f} & "
                f"{row.tactileGainF1:+.1f} & "
                f"{row.telemetry.imageInputCount} & "
                f"{costHr:.3f} \\\\"
            )
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
            ]
        )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _resolveReferenceRun(
        clip: ClipRecord,
        explicitRunId: str | None,
        explicitRunName: str | None,
    ) -> AnnotationRunPayload | None:
        """Select Ground-Truth run, explicitly named/ID'd run, or first imported baseline."""
        if not clip.runs:
            return None
        if explicitRunId:
            foundById = next((r for r in clip.runs if r.runId == explicitRunId), None)
            if foundById is not None:
                return foundById
        if explicitRunName:
            foundByName = next((r for r in clip.runs if r.runName == explicitRunName), None)
            if foundByName is not None:
                return foundByName
        gtRun = next((r for r in clip.runs if r.isGroundTruth), None)
        if gtRun is not None:
            return gtRun
        trsRun = next((r for r in clip.runs if r.telemetry.paradigm == "trs-import"), None)
        return trsRun or clip.runs[0]

    @staticmethod
    def _canonicalVerb(span: SegmentSpan) -> str:
        """Map an action's verb or leading label verb into a canonical synonym cluster."""
        rawVerb = (span.verb or "").strip().lower()
        if not rawVerb:
            words = re.findall(r"[a-z]+", span.label.lower())
            rawVerb = words[0] if words else ""
        return VERB_TO_CANONICAL.get(rawVerb, rawVerb)

    @staticmethod
    def _extractContentTokens(span: SegmentSpan) -> set[str]:
        """Extract normalized content words and object slugs from a segment span."""
        words = [
            w
            for w in re.findall(r"[a-z0-9]+", span.label.lower())
            if len(w) > 2 and w not in STOPWORDS
        ]
        mappedWords = [VERB_TO_CANONICAL.get(w, w) for w in words]
        objSlugs = [oid.split(".")[-1].lower() for oid in span.objectIds]
        if span.verb:
            mappedWords.append(VERB_TO_CANONICAL.get(span.verb.lower(), span.verb.lower()))
        return set(mappedWords + objSlugs)

    @staticmethod
    def _buildSummaryNotes(
        clipIds: list[str],
        entries: list[PairwiseRunEvaluation],
        refLabel: str,
    ) -> list[str]:
        """Generate concise analytical takeaways for the UI summary header."""
        if not entries:
            return ["No candidate runs available for comparison."]
        bestEntry = max(entries, key=lambda e: e.compositeScore)
        cheapestPareto = min(
            (e for e in entries if e.isParetoOptimal),
            key=lambda e: (e.telemetry.costPerMinuteUsd, -e.compositeScore),
            default=bestEntry,
        )
        bestTacEntry = max(entries, key=lambda e: e.tactileGainF1)
        cheapestHourly = round(
            cheapestPareto.telemetry.costPerHourUsd
            or (cheapestPareto.telemetry.costPerMinuteUsd * 60.0),
            3,
        )
        notes = [
            f"Evaluated {len(entries)} candidate run(s) across {len(clipIds)} clip(s) against reference '{refLabel}'.",
            f"Highest composite quality: '{bestEntry.candidateRunName}' on {bestEntry.clipId} "
            f"(Composite {bestEntry.compositeScore:.1f}, EgoHome PSJ {bestEntry.actionMetrics.permissibleSubsegmentJaccard:.1f}%, "
            f"Semantic F1 {bestEntry.actionMetrics.semanticF1:.1f}%, "
            f"F1@0.50 {bestEntry.actionMetrics.f1At50:.1f}%, F1@0.75 {bestEntry.actionMetrics.f1At75:.1f}%, "
            f"MoF {bestEntry.actionMetrics.mofAccuracy:.1f}%).",
            f"Most cost-efficient Pareto frontier run: '{cheapestPareto.candidateRunName}' "
            f"({cheapestPareto.telemetry.imageInputCount} visual inputs, "
            f"${cheapestHourly:.3f}/hr).",
        ]
        if bestTacEntry.tactileGainF1 > 0.0:
            notes.append(
                f"Peak 2x11 tactile gain: '{bestTacEntry.candidateRunName}' "
                f"(+{bestTacEntry.tactileGainF1:.1f} F1@0.50, "
                f"{bestTacEntry.tactileBoundaryGainSeconds:+.2f}s boundary reduction vs. vision-only)."
            )
        return notes
