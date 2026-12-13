"""Final-answer contracts derived solely from the user's question wording."""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FinalContract:
    shape: str
    rule: str


# Match requests for an answer, rather than time literals or a mention of an object.
_CUES = {
    'count': r'\bhow many\b(?!\s+(?:seconds?|minutes?|hours?|percent)\b)|'
             r'\b(?:what (?:is|was)|give|provide|report) the (?:total )?(?:number|count) of\b'
             r'(?!\s+(?:seconds?|minutes?|hours?)\b)',
    'percentage': r'\b(?:what|which) (?:(?:is|was) the )?(?:percentage|percent)\b|\bhow many percent\b|'
                  r'\b(?:as a percentage\b|in percent(?:age)?\b|in %|xx%)',
    'classes': r'\b(?:what|which) (?:types?|kinds?|classes|class|(?:foreign )?objects?|instruments?|tools?)\b|'
               r'\b(?:provide|list|give|name|what (?:is|are)) (?:the |all )?(?:class names?|classes|foreign objects?)\b',
    'yes_no': r'\byes\s*(?:/|or)\s*no\b',
    'single_timestamp': r'\b(?:at which|(?:at )?what) (?:time(?: point)?|timestamp)\b'
                        r'(?!\s+(?:points?|intervals?|periods?|ranges?|span)\b|\(s\))|'
                        r'\bhow many seconds into (?:the|this) video\b|'
                        r'\b(?:give|provide|report|what (?:is|was)) (?:the |a )?(?:single |first |last )?timestamp\b(?!\(s\))',
    'timestamp_list': r'\b(?:what|which) (?:(?:are|were) (?:all )?the )?(?:times|time points|timestamps)\b|'
                      r'\b(?:list|give|provide|report) (?:all |the )*(?:timestamps|time points|times)\b|'
                      r'\b(?:what|which|list|give|provide) (?:the )?(?:timestamp|time point|time)\(s\)',
    'duration': r'\b(?:how long|how much time|how many (?:seconds?|minutes?|hours?)(?!\s+into\b)|'
                r'(?:what (?:is|was)|give|provide|report) the (?:total time|(?:total )?duration|'
                r'(?:total )?number of (?:seconds|minutes|hours)))\b',
}


def final_contract(question):
    wording = ' '.join(question.casefold().split())
    # "Could you describe ...?" requests a description, not a yes/no answer.
    wording = re.sub(r'^(?:can|could|would|will) you (?:please )?'
                     r'(?=tell|give|list|name|provide|report|describe|identify|explain|specify)', '', wording)
    # A single scalar contract cannot represent two separately requested answers.
    if re.search(r'\b(?:and|or)\s+(?:when|how|what|which|where|why|explain|describe)\b|\bif so,?\s+\w', wording):
        return FinalContract('fallback', 'multiple requested answers')
    # "In %, how many of the frames ..." explicitly asks for one percentage.
    wording = re.sub(r'\b(in (?:%|percent))\s*,?\s*how many\b', r'\1', wording)
    matches = {shape: match.group() for shape, cue in _CUES.items()
               if (match := re.search(cue, wording))}
    if re.match(r'^(?:is|are|was|were|does|do|did|has|have|can|could|will|would)\b', wording):
        if 'yes_no' in matches or not re.search(r'\bor\b', wording):
            matches.setdefault('yes_no', 'polar question')
    if re.match(r'^when\s+(?:did|was|is|does)\b', wording) and re.search(r'\b(first|last)\b', wording):
        matches.setdefault('single_timestamp', 'when first/last')
    if 'single_timestamp' in matches and re.search(r'\bfirst and (?:the )?last\b', wording):
        return FinalContract('fallback', 'multiple requested event times')
    if 'yes_no' in matches and re.search(r'\btrue\s*(?:/|or)\s*false\b', wording):
        return FinalContract('fallback', 'requested boolean spelling differs from yes/no')
    clock_request = re.search(r'\b(?:in|as|format) (?:the format )?hh:mm:ss\b', wording)
    if clock_request and matches.keys() - {'duration', 'single_timestamp', 'timestamp_list'}:
        return FinalContract('fallback', 'clock format conflicts with non-temporal answer cue')

    if len(matches) == 1:
        shape, rule = next(iter(matches.items()))
        return FinalContract(shape, rule)
    reason = 'conflicting cues: ' + ', '.join(sorted(matches)) if matches else 'no unambiguous cue'
    return FinalContract('fallback', reason)
