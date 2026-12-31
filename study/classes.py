"""What a report says about rain in the seven days before it: a rule with whole words, no model.

    kind(text, date) -> "none"    no word about rainfall
                        "dry"     says that none or almost none fell in the whole window (the last seven days)
                        "wet"     says that some rain fell in the window; a text with both is "wet"
                        "other"   speaks about rain, but of another or an open time

Main group: drought rated severe or moderate by the author and kind "none" or "other".  Written on the texts of the pilot; its quality is not known until two people have read 200 texts.
"""
import datetime as dt, re
MON = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]; M3 = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
NUMW = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several|few|couple(?: of)?|many)"
R = r"(?:rain(?!\s*(?:gauge|gage|barrel|water|fed|coat|bow|\s*crow))(?:fall|falls|s|ed|ing|y|storms?)?(?:of)?|precip\w*|ppt|\w*showers?|thunder\w*|(?:rain|thunder)?storms?|downpours?|drizzl\w*|sprinkl(?:e|es|ed)|(?<!soil )(?<!ground )(?<!subsoil )(?<!surface )(?<!deeper soil )moisture)"
WORD = re.compile(r"\b(?:rain(?!\s*(?:gauge|gage|barrel|coat|bow|collection|water\b))\w*|\w*showers?|precip\w*|ppt|thunder\w*|(?!dust)\w*storm\w*|downpours?|drizzl\w*|sprinkl(?:e|es|ed)|(?:no|any|without|little|need|needed|significant) moisture(?! (?:in|what|for|found|left|at|to|down|deep))|moisture (?:fell|occurred|is needed|this week)|delug\w*|soaking)\b", re.I)
GAUGE = re.compile(r"\b(?:gauge|gage)s?\b", re.I)
ADJ = r"(?:(?:any|the|a|an|a single|single|drop|drops|of|on|measurable|measurably|measureable|significant|appreciable|substantial|real|recorded|additional|more|good|amounts?|consequence|decent|beneficial|useful|effective|soaking|to no|or no|no|little|very little|had|have|has|been|received|receive|seen|gotten|got|a trace of|trace of|other)\s+){0,6}"
NO = rf"\b(?:no|zero|without|w/o|not|haven.?t|hasn.?t|didn.?t|never|(?:very )?little|little to no|little or no|almost no|virtually no|only (?:had |got )?a trace(?: of)?|just a trace(?: of)?|t of|nary|hardly any)\s+{ADJ}{R}"
SINCE = rf"\b(?:last|since)\s+(?:our\s+|the\s+|a\s+)?(?:last\s+)?(?:measurable\s+|significant\s+|good\s+|real\s+)?{R}"
LONG = rf"(?:\b(?:in|for|over|past|last|the|these|now|been|with|at|on|day|been at)?\s*(?:at least |about |over |nearly |almost |well over |more than |right at |the last |the past |over the past |the entire |a )*(?:{NUMW}\s*(?:plus|\+|or more)?\s*(?:\+\s*)?(?:straight |consecutive |entire )?(?:days?|weeks?|months?)|week and (?:a )?half|weeks|months|month|(?:quite )?(?:some time|a ?while)|(?:all|entire|whole) (?:summer|spring|fall|month|season)|year)\b|\bsince\b|\b(?:last|latest) (?:measurable |significant )?rain\w* (?:was|fell)|\bso far this month|\bthis month|\bthrough the month)"
WEEK = r"\b(?:(?:this|past|last|another|whole|entire|dry|windy|hot|the)\s+(?:(?:past|last|reporting|entire|whole|hot|dry|warm|windy|,|and)\s*)*(?:week|period)|(?:past|last)\s+(?:seven|7|eight|8|nine|9|ten|10)\s+days|week (?:of|with) no)\b"
NOTWEEK = r"\b(?:next|coming|following|late next|until|late)\s+(?:\w+\s+)?week\b"
INSIDE = r"\b(?:yesterday|today|tonight|this morning|last night|this (?:past )?(?:week|weekend)|(?:past|last) (?:week|weekend|few days|couple (?:of )?days|two days|three days|several days)|over the weekend|mid-?week|(?:mon|tues|wednes|thurs|fri|satur|sun)day|(?:one|two|three|four|five|six|a|couple|couple of|few|1|2|3|4|5|6) days? ago|past (?:24|48|72) hours|just (?:had|got|received)|finally (?:had|got|received)|less than 24 hours)\b"
AWAY = r"\b(?:need|needs|needed|need of|forecast\w*|chance|chances|hop(?:e|ing|efully)|pray\w*|expect\w*|predict\w*|if|would|will|could|next|until|normally|usually|normal|average|deficit|below|total|lack of|earlier|spring|year to date|last year|previous)\b"
FUTURE = r"\b(?:no|little|any|without)\s+(?:\w+\s+){0,2}rain\w*\s+(?:is\s+|are\s+)?(?:expected|forecast\w*|forcast\w*|predicted|in (?:the (?:next|coming|near|forecast)|our forecast|sight)|on the (?:way|horizon))|\brain\w*\s+in the (?:next|forecast)|\b(?:next|coming|\d more)\s+(?:\d+[- \d]*\s+|few\s+|couple\s+(?:of\s+)?|two\s+|week or so)?(?:days?|weeks?)?\b.{0,60}\b(?:no|without|if)\b.{0,25}\brain|\bif\b.{0,30}\b(?:no|not|don.t|doesn.t)\b.{0,20}\brain|\b(?:week|days?) or so no rain"
DAYS = re.compile(rf"\b(\d+)\s*(?:plus|\+)?\s*(?:straight |consecutive )?days?\b", re.I)


DIGIT = {w: str(i + 1) for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split())}


def sentences(t):
    """sentences, and the parts of a sentence before and after "but" or "then": one part may deny rain and the other report it"""
    return [s for s in re.split(r"(?<=[.!?;])\s+|\n+|\s--\s|,?\s+(?:but|then)\s+", t) if s.strip()]


def month_covers(s, day):
    """'in August', 'during July': covers the window when the report was written at least a week into that month, or in the first days of the next one"""
    for m in re.finditer(rf"\b(?:in|of|during|month of|through|into)\s+({M3})", s, re.I):
        k = m.group(1).lower()[:3]; i = next((j for j, x in enumerate(MON) if x.startswith(k)), None)
        if i is not None and (i + 1 == day.month and day.day >= 8 or (i + 1) % 12 + 1 == day.month and day.day <= 3): return True
    return False


def kind(text, date):
    day = date if isinstance(date, dt.date) else dt.date.fromisoformat(date)
    text = re.sub(r"\bstorm[- ](?:drain|door|shelter|cellar|window|water)s?\b", "drain", text, flags=re.I)
    text = re.sub(rf"\b({'|'.join(DIGIT)})(?= (?:straight |consecutive )?days?\b)", lambda m: DIGIT[m.group(1).lower()], text, flags=re.I)
    if not WORD.search(text) and not re.search(rf"\b(?:single drop|a drop|measurable gauge reading)\b", text, re.I): return "none"
    dry = wet = False
    for s in sentences(text):
        no = bool(re.search(NO, s, re.I) or re.search(rf"\b(?:days?|weeks?|months?|been|long|time)\b.{{0,40}}{SINCE}", s, re.I) or re.search(rf"\b(?:last|latest)\s+(?:measurable\s+|significant\s+|good\s+)?{R}\s+(?:was|fell)", s, re.I) or re.search(r"\brain\w* has (?:shut off|stopped|quit)|single drop|did(?:n.t| not) (?:\w+ )?rain|(?:has|have)(?:n.t| not) (?:\w+ )?rained|rain\w* (?:missed|passed) us", s, re.I)); w = bool(WORD.search(s)) or bool(re.search(r"single drop|gauge reading", s, re.I))
        if not w: continue
        ago = bool(re.search(rf"\b(?:been|it.?s|its|gone|now)\b.{{0,45}}\b(?:days?|weeks?|months?|while|time)\b.{{0,25}}\bsince\b.{{0,40}}\brain", s, re.I)); few = [int(x) for x in DAYS.findall(s)]
        if ago and not (few and max(few) < 7 and not re.search("week|month", s, re.I)): dry = True; continue
        if re.search(FUTURE, s, re.I): continue
        week = re.search(WEEK, s, re.I) and not re.search(NOTWEEK, s, re.I); n = [int(x) for x in DAYS.findall(s)]; long = bool(re.search(LONG, s, re.I)) and not (n and max(n) < 7 and not re.search(r"\bsince\b|weeks|month", s, re.I))
        if no and (week or long or month_covers(s, day)): dry = True; continue
        if not no and re.search(rf"\b{R}", s, re.I) and re.search(INSIDE, s, re.I):
            i = re.search(INSIDE, s, re.I); near = s[max(0, i.start() - 90):i.end() + 90]
            if re.search(rf"\b{R}", near, re.I) and not re.search(AWAY, re.sub(r"\b(?:much|badly)[- ]needed\b", "", near), re.I): wet = True
    return "wet" if wet else "dry" if dry else "other"


# invented sentences, report of 20 August 2024: words that contain "rain" without meaning it, errors of time, mixed cases
CASES = [("The grain dried down early and the terrain is dusty.", "none"), ("The storm drain is dry and the drainage ditch is empty.", "none"), ("Cattle were moved to rough terrain near the train line.", "none"), ("The strain on the well is high.", "none"),
         ("Grain yields are poor and we need rain.", "other"), ("June was wetter than this month.", "none"), ("We had good rain in June.", "other"), ("Rain is expected next week.", "other"), ("No rain is expected this week.", "other"),
         ("No rain this week and the grain is light.", "dry"), ("It has been 12 days without rain.", "dry"), ("Three days without rain.", "other"), ("We have not had any rain since July.", "dry"),
         ("It rained on Tuesday and the drainage ditch filled.", "wet"), ("Rained out the grain harvest yesterday.", "wet"), ("No rain until Thursday, then a short storm yesterday.", "wet"), ("Another week without rain, but a shower came last night.", "wet")]
if __name__ == "__main__":
    for text, k in CASES:
        got = kind(text, "2024-08-20"); print("ok   " if got == k else "WRONG", k, got, text)
