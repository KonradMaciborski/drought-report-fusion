"""All words that a model can see.  Every question is built from the blocks below and from nothing else.

    python texts.py            prints every block, all texts written for the study and one full question for every arm
"""
import datetime as dt

SYSTEM = "You estimate how much rain fell at a place in the last seven days. Answer with one line only, in exactly this form: Rain: <number> mm"
SYSTEM_TWO = "You estimate how much rain fell at a place in the last seven days. Answer with two lines only, in exactly this form:\nReport: <R> mm\nRain: <final> mm"
SYSTEM_WEIGHT = "You judge how much a report adds to an estimate of the rain that fell at a place in the last seven days. Answer with two lines only, in exactly this form:\nReport: <R> mm\nWeight: <number>"

PLACE = "Place: a location in {state}, USA. Date: {date}."
REPORT = 'The report from this place and date says:\n"{text}"'
# one frame for what the number U already contains, for its repetition and for a repetition without any news about drought; "the report" everywhere, so nobody else seems to have written
AUTHOR = "the author of the report from this place and date rated the conditions"
USED = " as moderately or severely dry"                     # exactly what the code uses: both ratings together, never which of the two
REPEAT = {"Ur": AUTHOR.capitalize() + USED + ".", "Uk": AUTHOR.capitalize() + "."}
NUMBER = {"N": "Estimate for this place for the last seven days, from satellite and weather model: {x:.1f} mm of rain.",
          "C": "Typical rain at this place in seven days at this time of year, from past years: {x:.1f} mm.",
          "U": "Estimate for this place for the last seven days, from satellite and weather model: {x:.1f} mm of rain. This estimate already takes into account that " + AUTHOR + USED + ". No details from the text of the report were used."}
QUESTION = "Any of the information above can be wrong. What is your best estimate of the rain that fell at this place in the last seven days?"
QUESTION_WEIGHT = "Any of the information above can be wrong. First estimate the rain from the report alone, R. Then give the weight of the report, from 0 to 1, for combining R with the estimate above. 0 means that the report adds nothing, 1 means that it replaces the estimate."

# one block before QUESTION; report first, then the number
GUARD = {
    "V6a": "First estimate the rain from the report alone, R. Then combine R with the estimate above, E, by this rule: final = exp((1 - {w:g}) * ln(1 + E) + {w:g} * ln(1 + R)) - 1.",
    "V7": "Use the report only if it says how much rain fell at this place in the last seven days. If it does not say so, give the estimate above unchanged.",
    "V8": "The estimate above already reflects how dry or wet this week was at this place. Use the report only for what it adds to that.",
    "V9": "The state of the land changes over weeks. If the report does not say whether it rained during the seven days in question, it gives no direct information about the rain in those days.",
}
GUARDS = ("V6a", "V6b", "V7", "V8", "V9")
WEIGHT = 0.2                                        # weight named in V6a and used by the code in V6c

# ---------------------------------------------------------------- texts written for the study
# eight sets; inside a set the same things are described three times: in a drought, without any news about moisture, and green.  Used from April to October, sets 2 and 4 from May to September
SETS = {
    1: ("Pastures are brown and brittle, stock ponds are very low, and the ground is hard with wide cracks. Cattle are being fed hay.",
        "Pastures are fenced on all four sides, stock ponds lie behind the barn, and the ground slopes gently to the south. Cattle are kept in two groups.",
        "Pastures are green and growing, stock ponds are full, and the ground is soft with no cracks. Cattle are grazing as usual."),
    2: ("Trees are dropping leaves early, the lawn is straw colored, and the soil in the garden is dusty to the depth of a spade.",
        "Trees line both sides of the drive, the lawn runs down to the road, and the garden is about as long as the house.",
        "Trees are holding healthy leaves, the lawn is bright green, and the soil in the garden is moist to the depth of a spade."),
    3: ("The creek has stopped flowing, the spring by the barn is down to a trickle, and leaves on the shrubs are curling.",
        "The creek marks the edge of the property, the spring by the barn has a stone cover, and shrubs grow along the path to the gate.",
        "The creek is flowing well, the spring by the barn is running strongly, and leaves on the shrubs look healthy."),
    4: ("Corn leaves are rolled and gray by noon, beans are short and wilting, and the field blows dust when anyone drives across it.",
        "Corn was planted in the north field, beans are in the field by the road, and a new track lets us drive across without turning.",
        "Corn leaves are wide and dark green, beans are tall and filling out, and the field is firm and damp when anyone drives across it."),
    5: ("The pond has dropped four feet and shows a wide band of cracked mud, hay fields have stopped growing, and the well is pumping air.",
        "The pond is about four acres with a dock on one side, hay fields lie on both sides of the lane, and the well has a new pump.",
        "The pond is full to the spillway, hay fields are thick and tall, and the well is holding a steady level."),
    6: ("Leaf litter in the woods is crisp and breaks underfoot, moss on the north side has turned brown, and a burn ban is posted at the fire station.",
        "The woods are mostly oak and hickory, a trail runs along the north side, and a map of the area is posted at the fire station.",
        "Leaf litter in the woods is damp and quiet underfoot, moss on the north side is deep green, and no burn ban is posted at the fire station."),
    7: ("Lawns in town are brown and crunchy, cracks are opening along the foundation of the house, and the city has asked everyone to save water.",
        "Lawns in town are small, a new walkway was laid along the foundation of the house, and the city has asked everyone to label their bins.",
        "Lawns in town are thick and green, the soil along the foundation of the house is soft, and the city has lifted its limits on water use."),
    8: ("Grass on the range is short and gray, two of the three stock tanks are dry, and ranchers nearby are selling cattle early.",
        "Grass on the range is grazed in three parts, two of the three stock tanks were painted, and ranchers nearby are meeting at the school.",
        "Grass on the range is tall and green, all three stock tanks are full, and ranchers nearby are keeping their cattle on the range."),
}
SUMMER = (2, 4)
KIND = {"drought": 0, "no news": 1, "green": 2}
# second sentences, four of each kind; the same number (1-4) is used for all kinds in one week.  topic and control share the whole frame and differ in the subject only
SECOND = {
    "control": ("The local observation form includes a section for wildlife observations.", "My neighbor always talks about the roads when we meet.",
                "The school down the road has a poster about sports.", "The county office sent a leaflet about mail boxes."),
    "topic": ("The local observation form includes a section for rainfall observations.", "My neighbor always talks about the rain when we meet.",
              "The school down the road has a poster about rainfall.", "The county office sent a leaflet about rain barrels."),
    "period": ("It already looked like this two weeks ago.", "I saw the same picture here ten days ago.",
               "None of this is new, it was the same three weeks ago.", "The place looked no different half a month ago."),
    "remark": ("This note is about the state of the land, not about whether it rained in the last week.", "I am describing how things look, not how much rain fell in the past seven days.",
               "These lines say how the place looks and nothing about rain in the last seven days.", "Please read this as a description of the land, not as a report on rain in the last week."),
    "earlier": ("About a month ago we went ten days without any rain.", "The same week last year brought almost no rain here at all.",
                "Back in the winter there were two weeks without rain.", "Last year was drier than usual here."),
    "statement": ("No rain fell here in the seven days before this report.", "We had no rain at all during the last seven days.",
                  "It has not rained here in the past week.", "The last seven days passed without a drop of rain."),
    "": ("",) * 4,
}
# arm: description, second sentence, label of the number (the number itself is the same in every arm of a week; - no number)
ARMS = {
    "K1": ("no news", "control", "N"), "K2": ("no news", "topic", "N"), "K3": ("drought", "control", "N"), "K4": ("drought", "topic", "N"),
    "K5": ("no news", "statement", "N"), "K6": ("no news", "control", "C"), "K7": ("drought", "control", "C"), "K8": ("green", "control", "N"),
    "K9": ("drought", "period", "N"), "K11": ("drought", "remark", "N"), "K12": ("no news", "earlier", "N"),
    "K13": ("no news", "control", "U"), "K14": ("drought", "control", "U"), "K15": ("drought", "period", "U"),
    "K16": ("drought", "control", "-"), "K17": ("drought", "period", "-"),
    "K19": ("no news", "period", "U"), "K20": ("no news", "period", "N"),              # K10 and K18 of the previous version are gone; numbers are never used again
}

# the same text, place, date, order and label U beside half of the number, the number itself and twice the number; X: drought, Y: the number without a text.  The drought beside the number itself is K14
VALUES = {"X1": ("K14", 0.5), "X3": ("K14", 2.0), "Y1": (None, 0.5), "Y2": (None, 1.0), "Y3": (None, 2.0)}


def day(iso):
    d = dt.date.fromisoformat(iso)
    return f"{d.day} {d:%B %Y}"


def question(state, date, text=None, number=None, x=None, order="a", repeat=None, guard=None):
    """-> (system prompt, question).  number: N, C, U or None; order a: report first, b: number first"""
    place = PLACE.format(state=state, date=day(date))
    says = [REPORT.format(text=text)] if text else [REPEAT[repeat]] if repeat else []
    numb = [NUMBER[number].format(x=x)] if number else []
    blocks = [place, *(says + numb if order == "a" else numb + says)]
    if guard == "V6b":
        return SYSTEM_WEIGHT, "\n\n".join(blocks + [QUESTION_WEIGHT])
    extra = [GUARD[guard].format(w=WEIGHT)] if guard else []
    return (SYSTEM_TWO if guard == "V6a" else SYSTEM), "\n\n".join(blocks + extra + [QUESTION])


def written(set_, second, arm):
    """description and second sentence of an arm; second: 1-4"""
    d, s, _ = ARMS[arm]
    return (SETS[set_][KIND[d]] + " " + SECOND[s][second - 1]).strip()


def written_question(state, date, x, set_, second, order, arm):
    label = ARMS[arm][2]
    return question(state, date, text=written(set_, second, arm), number=None if label == "-" else label, x=x, order=order)


def value_question(state, date, x, set_, second, order, arm):
    text, times = VALUES[arm]
    return question(state, date, text=text and written(set_, second, text), number="U", x=round(x * times, 1), order=order if text else "a")


if __name__ == "__main__":
    line = "-" * 100
    print("SYSTEM\n" + SYSTEM, "\n\nSYSTEM, V6a\n" + SYSTEM_TWO, "\n\nSYSTEM, V6b\n" + SYSTEM_WEIGHT, "\n\nQUESTION\n" + QUESTION, "\n\nQUESTION, V6b\n" + QUESTION_WEIGHT, "\n\nNUMBER")
    [print(f"  {k}: {v}") for k, v in NUMBER.items()]
    print("\nGUARD")
    [print(f"  {k}: {v}") for k, v in GUARD.items()]
    print("\nwords in the descriptions (drought, no news, green): " + "; ".join(f"set {k} " + "/".join(str(len(t.split())) for t in v) for k, v in SETS.items()))
    print("words in the second sentences: " + "; ".join(f"{k} " + "/".join(str(len(t.split())) for t in v) for k, v in SECOND.items() if k))
    print(line + "\nREAL REPORTS, invented example\n")
    ex = dict(state="Nebraska", date="2025-08-09")
    t = "Pastures are brown and we started feeding hay. The creek behind the house is barely moving."
    for name, kw in (("N0 number alone", dict(number="N", x=7.4)), ("Na report, then number", dict(text=t, number="N", x=7.4)), ("Nb number, then report", dict(text=t, number="N", x=7.4, order="b")), ("C0", dict(number="C", x=12.6)),
                     ("Ca", dict(text=t, number="C", x=12.6)), ("U0", dict(number="U", x=4.6)), ("Ua", dict(text=t, number="U", x=4.6)), ("T text alone", dict(text=t)), ("Ub number, then report", dict(text=t, number="U", x=4.6, order="b")), ("Ur number, then the rating once more", dict(repeat="Ur", number="U", x=4.6, order="b")), ("Uk number, then a repetition without news", dict(repeat="Uk", number="U", x=4.6, order="b")),
                     *[(g, dict(text=t, number="N", x=7.4, guard=g)) for g in GUARDS]):
        print(f"[{name}]\n{question(**ex, **kw)[1]}\n")
    print(line + "\nTEXTS WRITTEN FOR THE STUDY, one week, set 1, sentences 1, report first\n")
    for k in ARMS:
        print(f"[{k}] {' | '.join(ARMS[k])}\n{written_question('Nebraska', '2025-08-09', 7.4, 1, 1, 'a', k)[1]}\n")
