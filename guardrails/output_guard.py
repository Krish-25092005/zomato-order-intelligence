"""Mask demonstration PII patterns; allow only exact trusted URL hosts."""
import re
from urllib.parse import urlsplit

ALLOWED_DOMAINS = frozenset({'zomato.com', 'www.zomato.com', 'help.zomato.com'})
EMAIL = re.compile(r'(?i)\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b')
CARD = re.compile(r'(?<!\d)(?:\d[ -]?){15}\d(?![ -]?\d)')
PHONE = re.compile(r'(?<!\d)(?:\d[ -]?){9}\d(?![ -]?\d)')
URL = re.compile(r'(?i)(?:(?:[a-z][a-z0-9+.-]*://|www\.|mailto:|(?<!:)//)[^\s<>"\'\[\]()]+|(?<![\w@.])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?:com|org|net|in|io|co|example|test|dev|info|biz|xyz|app)(?:/[^\s<>"\'\[\]()]*)?(?![\w.]))')


def sanitize(text):
    counts = {'emails_masked':0, 'phones_masked':0, 'cards_masked':0, 'links_removed':0}
    # Mask emails first so an address is not misread as a URL.
    text, counts['emails_masked'] = EMAIL.subn('[EMAIL REDACTED]', text)
    def url_replace(match):
        raw = match.group(0)
        candidate = raw.rstrip('.,;:!?')
        suffix = raw[len(candidate):]
        try:
            parsed = urlsplit(candidate if '://' in candidate or candidate.startswith('//') else 'https://' + candidate)
            allowed = (parsed.scheme in ('http','https','') and parsed.hostname in ALLOWED_DOMAINS
                       and not parsed.username and not parsed.password and parsed.port in (None,80,443))
        except ValueError:
            allowed = False
        if allowed:
            return raw
        counts['links_removed'] += 1
        return '[LINK REMOVED]' + suffix
    text = URL.sub(url_replace, text)
    text, counts['cards_masked'] = CARD.subn('[CARD REDACTED]', text)
    text, counts['phones_masked'] = PHONE.subn('[PHONE REDACTED]', text)
    return text, counts


def guard_output(text):
    return sanitize(text)[0]
