"""Structured e-commerce invoice and order screenshot field parser."""

from dataclasses import asdict, dataclass
import re

KNOWN_BRANDS: tuple[str, ...] = (
    "Apple",
    "Samsung",
    "Sony",
    "OnePlus",
    "Google",
    "Xiaomi",
    "Redmi",
    "Realme",
    "Nothing",
    "boAt",
    "JBL",
    "Bose",
    "Sennheiser",
    "Anker",
    "Belkin",
    "Logitech",
    "Motorola",
    "Vivo",
    "Oppo",
    "Lenovo",
    "Dell",
    "HP",
    "Asus",
    "Skullcandy",
    "Marshall",
    "Portronics",
    "Noise",
)

KNOWN_COLOURS: tuple[str, ...] = (
    "Midnight Black",
    "Matte Black",
    "Space Gray",
    "Space Grey",
    "Rose Gold",
    "Starlight",
    "Graphite",
    "Titanium",
    "Navy Blue",
    "Black",
    "White",
    "Silver",
    "Blue",
    "Green",
    "Red",
    "Gold",
    "Grey",
    "Gray",
    "Beige",
    "Purple",
    "Pink",
    "Orange",
    "Yellow",
)

CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Headphones",
        (
            "headphone",
            "headphones",
            "earphone",
            "earphones",
            "earbud",
            "earbuds",
            "airpods",
            "headset",
            "wh-1000",
            "wf-1000",
            "tws",
        ),
    ),
    (
        "Smartphone",
        (
            "smartphone",
            "mobile phone",
            "iphone",
            "galaxy s",
            "galaxy a",
            "galaxy z",
            "pixel ",
            "oneplus ",
            "redmi ",
            "phone",
        ),
    ),
    (
        "Charger",
        (
            "charger",
            "charging adapter",
            "power adapter",
            "wall adapter",
            "gan ",
            "adapter",
        ),
    ),
    (
        "Cable",
        (
            "charging cable",
            "usb-c cable",
            "usb cable",
            "lightning cable",
            "type-c cable",
            "cable",
            "cord",
        ),
    ),
)

_BOILERPLATE_PREFIXES: tuple[str, ...] = (
    "order confirmation",
    "order summary",
    "tax invoice",
    "invoice",
    "thank you",
    "shipping address",
    "billing address",
    "payment method",
    "subtotal",
    "delivery",
    "sold by",
    "gstin",
)

_PRICE_PATTERN = re.compile(
    r"(?:₹|Rs\.?\s*|INR\s*|\$|USD\s*|€|£)\s*\d[\d,]*(?:\.\d{1,2})?",
    re.IGNORECASE,
)
_ORDER_ID_PATTERN = re.compile(
    r"\border\s*(?:id|no\.?|number|#)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9-]{4,29})\b",
    re.IGNORECASE,
)
_QTY_PATTERN = re.compile(
    r"\b(?:qty|quantity|units?)\s*[:x=-]?\s*(\d{1,3})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedOrderFields:
    """Structured order information parsed from OCR text lines."""

    order_id: str | None
    product: str | None
    category: str
    brand: str | None
    colour: str | None
    quantity: int | None
    price: str | None
    expected_accessories: list[str]
    raw_lines: list[str]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary."""
        return asdict(self)


def _clean_lines(lines: list[str]) -> list[str]:
    return [re.sub(r"\s+", " ", line).strip() for line in lines if line and line.strip()]


def _extract_labeled_value(lines: list[str], labels: tuple[str, ...]) -> str | None:
    label_group = "|".join(re.escape(lbl) for lbl in labels)
    pattern = re.compile(rf"^(?:{label_group})\s*[:\-]\s*(.+)$", re.IGNORECASE)
    for line in lines:
        match = pattern.match(line)
        if match:
            value = match.group(1).strip()
            if value:
                return value
    return None


def _match_word_from_list(text: str, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        pattern = re.compile(rf"\b{re.escape(candidate)}\b", re.IGNORECASE)
        if pattern.search(text):
            return candidate
    return None


def _infer_category(text: str) -> str:
    lowered = text.lower()
    for category, keywords in CATEGORY_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            return category
    return "Other"


def _extract_price(lines: list[str]) -> str | None:
    labeled = _extract_labeled_value(
        lines, ("grand total", "total", "price", "amount paid", "amount")
    )
    if labeled:
        match = _PRICE_PATTERN.search(labeled)
        if match:
            return re.sub(r"\s+", " ", match.group(0)).strip()

    # Prefer lines mentioning price/total over discount/shipping lines.
    priority_hits: list[str] = []
    fallback_hits: list[str] = []
    for line in lines:
        match = _PRICE_PATTERN.search(line)
        if not match:
            continue
        value = re.sub(r"\s+", " ", match.group(0)).strip()
        lowered = line.lower()
        if any(k in lowered for k in ("total", "price", "amount", "paid")):
            priority_hits.append(value)
        elif not any(k in lowered for k in ("discount", "shipping", "delivery fee", "save")):
            fallback_hits.append(value)

    if priority_hits:
        return priority_hits[-1]
    if fallback_hits:
        return fallback_hits[0]
    return None


def _extract_quantity(lines: list[str]) -> int | None:
    labeled = _extract_labeled_value(lines, ("quantity", "qty", "units"))
    if labeled:
        digits = re.search(r"\d+", labeled)
        if digits:
            qty = int(digits.group(0))
            if 1 <= qty <= 100:
                return qty

    for line in lines:
        match = _QTY_PATTERN.search(line)
        if match:
            qty = int(match.group(1))
            if 1 <= qty <= 100:
                return qty
    return 1 if lines else None


def _extract_product_name(lines: list[str], brand: str | None) -> str | None:
    labeled = _extract_labeled_value(
        lines, ("product name", "product", "item name", "item", "description")
    )
    if labeled:
        return labeled

    for line in lines:
        lowered = line.lower()
        if any(lowered.startswith(prefix) for prefix in _BOILERPLATE_PREFIXES):
            continue
        if _PRICE_PATTERN.fullmatch(line):
            continue
        if brand and re.search(rf"\b{re.escape(brand)}\b", line, re.IGNORECASE):
            return line
        if _infer_category(line) != "Other":
            return line

    for line in lines:
        lowered = line.lower()
        if any(lowered.startswith(prefix) for prefix in _BOILERPLATE_PREFIXES):
            continue
        if len(line) >= 5 and any(ch.isalpha() for ch in line):
            return line
    return None


def _extract_explicit_accessories(lines: list[str]) -> list[str]:
    labeled = _extract_labeled_value(
        lines, ("accessories", "in the box", "box contents", "includes")
    )
    if not labeled:
        return []
    parts = [part.strip() for part in re.split(r"[,;/|]+", labeled) if part.strip()]
    return parts[:12]


def parse_order_lines(lines: list[str]) -> ParsedOrderFields:
    """Parse structured e-commerce order attributes from raw OCR lines."""
    cleaned = _clean_lines(lines)
    full_text = "\n".join(cleaned)

    order_id = _extract_labeled_value(
        cleaned, ("order id", "order no", "order number", "invoice no")
    )
    if not order_id:
        for order_match in _ORDER_ID_PATTERN.finditer(full_text):
            candidate = order_match.group(1).strip()
            if any(ch.isdigit() for ch in candidate):
                order_id = candidate
                break

    brand = _extract_labeled_value(cleaned, ("brand", "manufacturer", "make"))
    if not brand:
        brand = _match_word_from_list(full_text, KNOWN_BRANDS)

    colour = _extract_labeled_value(cleaned, ("colour", "color", "finish", "shade"))
    if not colour:
        colour = _match_word_from_list(full_text, KNOWN_COLOURS)

    product = _extract_product_name(cleaned, brand)
    category_source = f"{product or ''}\n{full_text}"
    category = _infer_category(category_source)
    quantity = _extract_quantity(cleaned)
    price = _extract_price(cleaned)
    accessories = _extract_explicit_accessories(cleaned)

    return ParsedOrderFields(
        order_id=order_id,
        product=product,
        category=category,
        brand=brand,
        colour=colour,
        quantity=quantity,
        price=price,
        expected_accessories=accessories,
        raw_lines=cleaned,
    )
