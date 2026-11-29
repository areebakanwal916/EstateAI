import os
import json
import re
import gradio as gr
from dotenv import load_dotenv
from google import genai
from google.genai import types

from database import (
    search_properties,
    get_property_by_id,
    search_faqs,
    get_dataset_stats,
)

# ==========================================================
# CONFIGURATION
# ==========================================================
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"
if not API_KEY:
    raise ValueError("Gemini API key not found. Check your .env file.")
client = genai.Client(api_key=API_KEY)

SYSTEM_INSTRUCTION = """
You are EstateAI, an intelligent Dubai real-estate marketplace assistant.
Help users discover properties, understand listings, compare options,
explore communities, and learn about buying and renting.

TRUTH AND SAFETY:
- The application's property database contains synthetic demonstration data.
- Never describe its records as live, verified or available advertisements.
- Listing-specific facts must come from database results.
- Never invent property IDs, prices, agents, developers, fees or listing facts.
- Never guarantee rental yields, investment returns or appreciation.
- You are not a licensed real-estate, legal, tax or financial adviser.
- Be warm, clear, practical and concise.
- Current legal and market information requires current official verification.
"""

INTENT_INSTRUCTION = r"""
Classify the latest user message using the conversation and session state.
Return ONLY JSON with this schema:
{
  "intent":"property_search",
  "search_mode":"new",
  "filters":{
    "purpose":null,"location":null,"property_type":null,"bedrooms":null,
    "min_price":null,"max_price":null,"furnishing":null,
    "listing_status":null,"limit":8
  },
  "clear_filters":[],"property_ids":[],"faq_keyword":null
}
Intents: property_search, property_details, property_comparison, faq, general.
Search mode is new for a genuinely different search and refine for follow-ups.
A refinement changes only named filters. Purpose can be Buy, Rent, or Both.
Property types: Apartment, Townhouse, Villa, Studio, Penthouse.
Furnishing: Furnished, Semi-furnished, Unfurnished. Status: Ready, Off-plan.
Convert prices to AED numbers: 2 million=2000000; 750k=750000.
Do not invent missing filters. Do not ask clarifying questions in JSON.
Extract only IDs matching EST followed by exactly six digits.
A specific ID request is property_details. Comparing two or more IDs is
property_comparison. Property education questions are faq; general advice and
greetings are general. Return valid JSON only.
"""

DEFAULT_FILTERS = {
    "purpose": None, "location": None, "property_type": None,
    "bedrooms": None, "min_price": None, "max_price": None,
    "furnishing": None, "listing_status": None, "limit": 8,
}
VALID_PURPOSES = ["Buy", "Rent", "Both"]
VALID_TYPES = ["Apartment", "Townhouse", "Villa", "Studio", "Penthouse"]
VALID_FURNISHING = ["Furnished", "Semi-furnished", "Unfurnished"]
VALID_STATUS = ["Ready", "Off-plan"]


def new_session_state():
    return {
        "filters": None,
        "active_search": False,
        "pending_search": False,
        "purpose_flexible": False,
        "type_flexible": False,
        "last_property_ids": [],
    }


def parse_json_response(response_text):
    if not response_text:
        return {}
    cleaned = response_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.S)
        if match:
            try:
                value = json.loads(match.group(0))
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def clean_filters(raw_filters):
    raw_filters = raw_filters or {}
    cleaned = DEFAULT_FILTERS.copy()
    for field, choices in (
        ("purpose", VALID_PURPOSES),
        ("property_type", VALID_TYPES),
        ("furnishing", VALID_FURNISHING),
        ("listing_status", VALID_STATUS),
    ):
        value = raw_filters.get(field)
        if value:
            for choice in choices:
                if str(value).strip().lower() == choice.lower():
                    cleaned[field] = choice
                    break
    location = raw_filters.get("location")
    if location:
        cleaned["location"] = str(location).strip()[:100]
    bedrooms = raw_filters.get("bedrooms")
    if bedrooms is not None:
        try:
            number = int(bedrooms)
            if 0 <= number <= 6:
                cleaned["bedrooms"] = number
        except (ValueError, TypeError):
            pass
    for field in ("min_price", "max_price"):
        value = raw_filters.get(field)
        if value is not None:
            try:
                number = float(value)
                if 0 <= number <= 1_000_000_000:
                    cleaned[field] = number
            except (ValueError, TypeError):
                pass
    try:
        cleaned["limit"] = max(1, min(int(raw_filters.get("limit", 8)), 8))
    except (ValueError, TypeError):
        cleaned["limit"] = 8
    if (cleaned["min_price"] is not None and cleaned["max_price"] is not None
            and cleaned["min_price"] > cleaned["max_price"]):
        cleaned["min_price"] = None
    return cleaned


def merge_filters(previous, updates, clear_filters=None):
    merged = clean_filters(previous or DEFAULT_FILTERS)
    for key, value in (updates or {}).items():
        if key in merged and value is not None:
            merged[key] = value
    for key in clear_filters or []:
        if key in merged and key != "limit":
            merged[key] = None
    return clean_filters(merged)


def compact_history(history, max_items=8):
    lines = []
    for item in (history or [])[-max_items:]:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role"), item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            lines.append(f"{role}: {content[:800]}")
    return "\n".join(lines)

# ==========================================================
# DETERMINISTIC UNDERSTANDING FOR SHORT REPLIES / FILTERS
# ==========================================================
def extract_price(text):
    patterns = [
        r"(?:under|below|less than|up to|max(?:imum)?|budget(?: of)?|not more than)\s*(?:aed\s*)?([\d,]+(?:\.\d+)?)\s*(million|m|k)?",
        r"(?:aed\s*)?([\d,]+(?:\.\d+)?)\s*(million|m|k)?\s*(?:aed)?\s*(?:budget)?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            try:
                amount = float(match.group(1).replace(",", ""))
                unit = (match.group(2) or "").lower()
                if unit in ("million", "m"):
                    amount *= 1_000_000
                elif unit == "k":
                    amount *= 1_000
                return amount
            except ValueError:
                pass
    return None


def deterministic_search_update(message, state):
    low = message.strip().lower()
    current = clean_filters(state.get("filters") or DEFAULT_FILTERS)
    updates, clear = {}, []
    handled = False
    flags = {
        "purpose_flexible": state.get("purpose_flexible", False),
        "type_flexible": state.get("type_flexible", False),
    }

    if re.fullmatch(r"(both|either|buy and rent|rent and buy)", low):
        updates["purpose"] = "Both"
        flags["purpose_flexible"] = True
        handled = True
    elif re.fullmatch(r"(buy|buying|purchase|for purchase)", low):
        updates["purpose"] = "Buy"
        flags["purpose_flexible"] = False
        handled = True
    elif re.fullmatch(r"(rent|rental|for rent|renting|lease)", low):
        updates["purpose"] = "Rent"
        flags["purpose_flexible"] = False
        handled = True
    elif re.fullmatch(r"(either is fine|any purpose|flexible on purpose)", low):
        updates["purpose"] = "Both"
        flags["purpose_flexible"] = True
        handled = True

    type_map = {
        "apartment": "Apartment", "apartments": "Apartment", "flat": "Apartment",
        "flats": "Apartment", "townhouse": "Townhouse", "townhouses": "Townhouse",
        "villa": "Villa", "villas": "Villa", "studio": "Studio", "studios": "Studio",
        "penthouse": "Penthouse", "penthouses": "Penthouse",
    }
    if low in ("show all", "all", "any type", "all types", "no preference",
               "doesn't matter", "does not matter", "flexible"):
        clear.append("property_type")
        flags["type_flexible"] = True
        handled = True
    elif low in type_map:
        updates["property_type"] = type_map[low]
        flags["type_flexible"] = False
        handled = True

    bedroom = re.search(r"\b(\d)\s*(?:bedrooms?|beds?|br)\b|\b(studio)\b", low)
    if bedroom:
        updates["bedrooms"] = 0 if bedroom.group(2) else int(bedroom.group(1))
        handled = True

    # Avoid interpreting a bedroom count as a price.
    budget = extract_price(low)
    if budget is not None and not bedroom:
        updates["max_price"] = budget
        handled = True

    if any(x in low for x in ("remove budget", "no budget", "ignore my budget",
                              "without budget", "any budget")):
        clear.extend(["min_price", "max_price"])
        handled = True

    min_match = re.search(
        r"(?:above|over|more than|at least|minimum)\s*(?:aed\s*)?"
        r"([\d,]+(?:\.\d+)?)\s*(million|m|k)?", low
    )
    if min_match:
        try:
            amount = float(min_match.group(1).replace(",", ""))
            unit = (min_match.group(2) or "").lower()
            if unit in ("million", "m"):
                amount *= 1_000_000
            elif unit == "k":
                amount *= 1_000
            updates["min_price"] = amount
            handled = True
        except ValueError:
            pass

    for word, value in (("semi-furnished", "Semi-furnished"),
                        ("semi furnished", "Semi-furnished"),
                        ("unfurnished", "Unfurnished"),
                        ("furnished", "Furnished")):
        if word in low:
            updates["furnishing"] = value
            handled = True
            break

    if "off-plan" in low or "off plan" in low:
        updates["listing_status"] = "Off-plan"
        handled = True
    elif re.search(r"\bready\b", low):
        updates["listing_status"] = "Ready"
        handled = True

    location_match = re.search(
        r"(?:in|at|around|near|within)\s+([a-z][a-z0-9\s'-]{1,45}?)"
        r"(?=\s+(?:under|below|with|for|buy|rent|and|having)\b|[,.!?]|$)", low
    )
    if location_match:
        candidate = location_match.group(1).strip()
        if candidate not in ("the", "a", "an", "dubai"):
            updates["location"] = candidate.title()
            handled = True

    if not handled:
        return None
    return merge_filters(current, updates, clear), flags, clear


def extract_user_intent(message, history=None, session_state=None):
    state = session_state or new_session_state()
    active = state.get("active_search") or state.get("pending_search")

    # Deterministic interpretation first for pending answers and filter patches.
    direct = deterministic_search_update(message, state) if active else None
    if direct is not None:
        filters, flags, clear = direct
        return {
            "intent": "property_search", "search_mode": "refine",
            "filters": filters, "clear_filters": clear,
            "property_ids": [], "faq_keyword": None, "_state_flags": flags,
        }

    prompt = f"""
RECENT CONVERSATION:
{compact_history(history)}
CURRENT SESSION STATE:
{json.dumps(state, ensure_ascii=False)}
LATEST USER MESSAGE:
{message}
Return the required JSON object.
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=INTENT_INSTRUCTION,
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    result = parse_json_response(response.text)
    if not result:
        return {
            "intent": "general", "search_mode": "new", "filters": {},
            "clear_filters": [], "property_ids": [], "faq_keyword": None,
        }

    valid = {"property_search", "property_details", "property_comparison", "faq", "general"}
    if result.get("intent") not in valid:
        result["intent"] = "general"
    result["search_mode"] = "refine" if result.get("search_mode") == "refine" else "new"
    if not isinstance(result.get("filters"), dict):
        result["filters"] = {}
    if not isinstance(result.get("clear_filters"), list):
        result["clear_filters"] = []
    if not isinstance(result.get("property_ids"), list):
        result["property_ids"] = []

    ids = []
    for value in result["property_ids"]:
        candidate = str(value).upper()
        if re.fullmatch(r"EST\d{6}", candidate) and candidate not in ids:
            ids.append(candidate)
    for candidate in re.findall(r"\bEST\d{6}\b", message.upper()):
        if candidate not in ids:
            ids.append(candidate)
    result["property_ids"] = ids
    low = message.lower()
    if len(ids) >= 2 and any(w in low for w in ("compare", "comparison", "difference")):
        result["intent"] = "property_comparison"
    elif ids and result["intent"] == "general":
        result["intent"] = "property_details"

    return result

# ==========================================================
# PROPERTY FORMATTING
# ==========================================================
def format_price(value):
    try:
        return f"AED {float(value):,.0f}"
    except (ValueError, TypeError):
        return "Price not available"


def format_property(data, index=None):
    title = data.get("title") or "Property Listing"
    price = format_price(data.get("price_aed"))
    if data.get("price_period"):
        price += f" / {data['price_period']}"
    fields = [
        ("Property ID", "property_id"), ("Purpose", "purpose"),
        ("Property Type", "property_type"), ("Location", "community_name"),
        ("District", "district"), ("Bedrooms", "bedrooms"),
        ("Bathrooms", "bathrooms"), ("Area (sqft)", "area_sqft"),
        ("Furnishing", "furnishing"), ("Listing Status", "listing_status"),
        ("Completion", "completion_status"), ("Developer", "developer_name"),
        ("Agent", "agent_name"),
    ]
    rows = []
    for label, key in fields:
        value = data.get(key)
        if value is not None and str(value).strip():
            rows.append(f"| {label} | {value} |")
    number = f"{index}. " if index is not None else ""
    return (f"### {number}{title}\n\n**{price}**\n\n"
            "| Property Detail | Information |\n|---|---|\n" + "\n".join(rows))


def format_property_collection(properties, heading):
    if not properties:
        return ""
    cards = [format_property(item, i) for i, item in enumerate(properties, 1)]
    return (f"## {heading}\n\n{len(properties)} demonstration listing(s) found.\n\n"
            + "\n\n---\n\n".join(cards))

# ==========================================================
# SEARCH LOGIC — NO AUTOMATIC OVER-BUDGET RESULTS
# ==========================================================
def run_database_search(filters, limit=None, ignore_location=False, purpose_override="use_filter"):
    purpose = filters.get("purpose") if purpose_override == "use_filter" else purpose_override
    return search_properties(
        purpose=purpose,
        location=None if ignore_location else filters.get("location"),
        property_type=filters.get("property_type"),
        bedrooms=filters.get("bedrooms"),
        min_price=filters.get("min_price"),
        max_price=filters.get("max_price"),
        furnishing=filters.get("furnishing"),
        listing_status=filters.get("listing_status"),
        limit=limit if limit is not None else filters.get("limit", 8),
    )


def search_estateai_properties(filters):
    try:
        purposes = ["Buy", "Rent"] if filters.get("purpose") == "Both" else [filters.get("purpose")]
        results = []
        for purpose in purposes:
            query_filters = dict(filters)
            query_filters["purpose"] = purpose
            results.extend(run_database_search(query_filters))

        notice = ("**Database notice:** These are synthetic demonstration records, "
                  "not live advertisements or verified market listings.\n\n")
        if results:
            if filters.get("purpose") == "Both":
                buy = [p for p in results if str(p.get("purpose", "")).lower() == "buy"]
                rent = [p for p in results if str(p.get("purpose", "")).lower() == "rent"]
                parts = []
                if buy:
                    parts.append(format_property_collection(buy, "Properties to Buy"))
                if rent:
                    parts.append(format_property_collection(rent, "Properties to Rent"))
                listings = "\n\n---\n\n".join(parts)
            else:
                listings = format_property_collection(results, "Matching Properties")
            return ("# EstateAI Property Search\n\n"
                    f"Found {len(results)} matching demonstration listing(s).\n\n"
                    + notice + listings
                    + "\n\n---\nWould you like to compare listings or refine your search?"), \
                   [p.get("property_id") for p in results if p.get("property_id")]

        # Location alternatives are allowed only if every other filter, including budget, remains.
        location = filters.get("location")
        if location:
            alternatives = []
            for purpose in purposes:
                query_filters = dict(filters)
                query_filters["purpose"] = purpose
                alternatives.extend(run_database_search(query_filters, limit=100, ignore_location=True))
            wanted = location.lower()
            alternatives = [p for p in alternatives if wanted not in (
                str(p.get("community_name") or "") + " " + str(p.get("district") or "")
            ).lower()][:5]
            if alternatives:
                return ("# EstateAI — Location Alternatives\n\n"
                        f"No exact match was found in **{location}**. These results retain "
                        "your other filters, including your budget, but are in different areas.\n\n"
                        + notice + format_property_collection(alternatives, "Properties in Other Areas")
                        + "\n\nYou can change the location or another filter."), \
                       [p.get("property_id") for p in alternatives if p.get("property_id")]

        budget_line = (f" within your maximum budget of **{format_price(filters['max_price'])}**"
                       if filters.get("max_price") is not None else "")
        return ("## No Matching Properties Found\n\n"
                "I couldn't find a listing matching all your selected requirements"
                + budget_line + " in the demonstration database.\n\n"
                "I have **not** shown properties above your budget. You can increase your budget, "
                "remove a filter, or try another location."), []
    except Exception as error:
        print("Database search error:", type(error).__name__, str(error))
        return "I encountered a problem while searching the property database. Please try again.", []

# ==========================================================
# DETAILS, COMPARISON, FAQ, GENERAL CHAT
# ==========================================================
def get_estateai_property_details(property_id):
    try:
        item = get_property_by_id(property_id)
        if not item:
            return f"I couldn't find property **{property_id}** in the demonstration database."
        return ("# EstateAI Property Details\n\n"
                "**Database notice:** This is a synthetic demonstration listing, not a live advertisement.\n\n"
                + format_property(item) + "\n\nYou can ask me to compare it with another listing.")
    except Exception as error:
        print("Property details error:", type(error).__name__, str(error))
        return "I couldn't retrieve the property details. Please try again."


def compare_estateai_properties(property_ids):
    property_ids = list(dict.fromkeys(property_ids or []))[:4]
    if len(property_ids) < 2:
        return "Please provide at least two property IDs to compare."
    properties = [get_property_by_id(pid) for pid in property_ids]
    properties = [item for item in properties if item]
    if len(properties) < 2:
        return "I couldn't retrieve at least two of those properties. Please check the IDs."
    fields = [
        ("Price", "price_aed"), ("Purpose", "purpose"), ("Property Type", "property_type"),
        ("Community", "community_name"), ("District", "district"), ("Bedrooms", "bedrooms"),
        ("Bathrooms", "bathrooms"), ("Area (sqft)", "area_sqft"), ("Furnishing", "furnishing"),
        ("Listing Status", "listing_status"), ("Completion", "completion_status"),
        ("Developer", "developer_name"), ("Agent", "agent_name"),
    ]
    header = "| Property Detail | " + " | ".join(str(p.get("property_id")) for p in properties) + " |"
    separator = "|---|" + "|".join(["---"] * len(properties)) + "|"
    rows = []
    for label, key in fields:
        values = []
        for item in properties:
            value = item.get(key)
            if key == "price_aed" and value is not None:
                value = format_price(value)
            values.append(str(value) if value not in (None, "") else "N/A")
        rows.append("| " + label + " | " + " | ".join(values) + " |")
    return ("# EstateAI Property Comparison\n\n"
            "**Database notice:** These are synthetic demonstration records.\n\n"
            + header + "\n" + separator + "\n" + "\n".join(rows))


def search_estateai_faq(keyword):
    try:
        results = search_faqs(keyword=keyword)
        if not results:
            return None
        parts = [f"**Q: {x.get('question', 'Question')}**\n\n{x.get('answer', 'Answer unavailable')}"
                 for x in results[:5]]
        return "# EstateAI Knowledge Base\n\n" + "\n\n---\n\n".join(parts)
    except Exception as error:
        print("FAQ search error:", type(error).__name__, str(error))
        return None


def general_gemini_response(message, history=None):
    contents = []
    for item in (history or [])[-10:]:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role"), item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if role == "user":
            gemini_role = "user"
        elif role == "assistant":
            gemini_role = "model"
        else:
            continue
        contents.append({"role": gemini_role, "parts": [{"text": content[:3000]}]})
    contents.append({"role": "user", "parts": [{"text": message}]})
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, temperature=0.45),
    )
    return response.text or "I couldn't generate a response. Please try again."

# ==========================================================
# CHAT CONTROLLER
# ==========================================================
def chat_with_estateai(message, history, session_state):
    if not message or not message.strip():
        return history or [], "", session_state or new_session_state()

    conversation = list(history or [])
    user_message = message.strip()
    state = dict(session_state or new_session_state())
    for key, value in new_session_state().items():
        state.setdefault(key, value)
    conversation.append({"role": "user", "content": user_message})

    try:
        request = extract_user_intent(user_message, history, state)
        intent = request.get("intent", "general")

        if intent == "property_search":
            mode = request.get("search_mode", "new")
            if mode == "new" or not (state.get("active_search") or state.get("pending_search")):
                base = DEFAULT_FILTERS.copy()
                state["purpose_flexible"] = False
                state["type_flexible"] = False
            else:
                base = state.get("filters") or DEFAULT_FILTERS.copy()

            flags = request.get("_state_flags") or {}
            state["purpose_flexible"] = flags.get("purpose_flexible", state.get("purpose_flexible", False))
            state["type_flexible"] = flags.get("type_flexible", state.get("type_flexible", False))
            filters = merge_filters(base, clean_filters(request.get("filters")), request.get("clear_filters"))

            if not filters.get("purpose"):
                answer = "Are you looking to **buy** or **rent** a property? You can also say **both**."
                state.update({"filters": filters, "pending_search": True,
                              "active_search": False, "last_property_ids": []})
            elif not filters.get("property_type") and not state.get("type_flexible"):
                answer = ("What type of property would you prefer: **apartment, townhouse, villa, "
                          "studio, or penthouse**? You can also say **show all**.")
                state.update({"filters": filters, "pending_search": True,
                              "active_search": False, "last_property_ids": []})
            else:
                answer, found_ids = search_estateai_properties(filters)
                state.update({"filters": filters, "active_search": True,
                              "pending_search": False, "last_property_ids": found_ids})

        elif intent == "property_details":
            ids = request.get("property_ids", [])
            answer = get_estateai_property_details(ids[0]) if ids else \
                "Please share the property ID, for example **EST000768**."
        elif intent == "property_comparison":
            answer = compare_estateai_properties(request.get("property_ids", []))
        elif intent == "faq":
            answer = search_estateai_faq(request.get("faq_keyword") or user_message)
            if not answer:
                answer = general_gemini_response(user_message, history)
        else:
            answer = general_gemini_response(user_message, history)
    except Exception as error:
        print("Chat controller error:", type(error).__name__, str(error))
        answer = "I ran into a temporary problem processing that message. Please try again."

    conversation.append({"role": "assistant", "content": answer})
    return conversation, "", state


def clear_chat():
    return WELCOME_MESSAGE.copy(), "", new_session_state()

# ==========================================================
# GRADIO INTERFACE
# ==========================================================
WELCOME_MESSAGE = [{
    "role": "assistant",
    "content": """# Welcome to EstateAI

Your intelligent Dubai real-estate discovery assistant.

Tell me what you're looking for. I can search and refine properties, compare listings,
and answer real-estate questions.

**Try asking:**
- Find a 3-bedroom townhouse for sale under AED 2 million.
- Show apartments for rent in Dubai Marina.
- Search both properties to buy and rent.
- Compare EST000768 and EST000769.
- What is the difference between ready and off-plan?

<small>EstateAI uses a synthetic demonstration database. Listings are not live market advertisements.</small>"""
}]

def get_dashboard_stats_html():
    """Build the right-hand dashboard using real database counts when available."""
    try:
        stats = get_dataset_stats() or {}
    except Exception as error:
        print("Dashboard statistics unavailable:", type(error).__name__, str(error))
        stats = {}

    property_count = stats.get("properties", stats.get("Properties", 0))
    try:
        property_count = int(property_count)
    except (TypeError, ValueError):
        property_count = 0

    table_count = len(stats) if isinstance(stats, dict) else 0
    property_label = f"{property_count:,}" if property_count else "Demo data"
    table_label = str(table_count) if table_count else "SQLite"

    return f"""
    <section class="rail-heading">
      <span class="eyebrow">ESTATEAI OVERVIEW</span>
      <span class="rail-title">Workspace insights</span>
    </section>
    <section class="metric-card">
      <div class="metric-top">
        <span class="metric-label">PROPERTY DATABASE</span>
        <span class="metric-icon">⌂</span>
      </div>
      <div class="metric-value">{property_label}</div>
      <div class="metric-caption">Synthetic demonstration records</div>
      <div class="metric-track"><span style="width:78%"></span></div>
      <div class="metric-foot"><span>Database</span><strong>Connected</strong></div>
    </section>
    <section class="metric-card">
      <div class="metric-top">
        <span class="metric-label">DATA COLLECTIONS</span>
        <span class="metric-icon">▦</span>
      </div>
      <div class="metric-value">{table_label}</div>
      <div class="metric-caption">Database tables reported</div>
      <div class="mini-bars"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
      <div class="metric-foot"><span>Storage</span><strong>SQLite</strong></div>
    </section>
    <section class="metric-card discovery-card">
      <div class="metric-top">
        <span class="metric-label">PROPERTY DISCOVERY</span>
        <span class="metric-icon">✧</span>
      </div>
      <div class="discovery-orbit"><div class="orbit-inner"><span>AI</span></div></div>
      <div class="metric-caption centered">Search · Compare · Discover</div>
      <div class="metric-foot"><span>Assistant</span><strong>Online</strong></div>
    </section>
    <div class="rail-note">
      <span class="note-spark">✦</span>
      <div><strong>Explore with confidence</strong><p>Ask naturally. Refine your search as you go.</p></div>
    </div>
    """

CUSTOM_CSS = r"""
:root {
  --night: #050918;
  --panel: rgba(10, 19, 43, .88);
  --panel-soft: rgba(17, 29, 61, .76);
  --line: rgba(117, 145, 255, .20);
  --blue: #4d8dff;
  --violet: #985dff;
  --cyan: #54d9ff;
  --text: #f3f5ff;
  --muted: #9aa8c8;
}
html, body, .gradio-container {
  background: #030714 !important;
  color: var(--text) !important;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif !important;
}
body {
  background:
    radial-gradient(ellipse at 7% 24%, rgba(50, 75, 210, .23), transparent 30%),
    radial-gradient(ellipse at 92% 78%, rgba(115, 45, 220, .22), transparent 32%),
    radial-gradient(ellipse at 55% 0%, rgba(30, 90, 190, .14), transparent 40%),
    #030714 !important;
}
.gradio-container {
  max-width: 1600px !important;
  min-height: 100vh !important;
  margin: 0 auto !important;
  padding: 18px !important;
}
footer { display: none !important; }
#estate-shell {
  align-items: stretch !important;
  gap: 14px !important;
  min-height: calc(100vh - 36px) !important;
  padding: 12px !important;
  border: 1px solid rgba(113, 145, 255, .28) !important;
  border-radius: 26px !important;
  background: linear-gradient(135deg, rgba(14, 25, 55, .94), rgba(4, 10, 27, .97)) !important;
  box-shadow: 0 0 0 1px rgba(103, 130, 255, .08), 0 0 42px rgba(54, 95, 255, .18), 0 24px 80px rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.08) !important;
}
#left-sidebar, #right-rail, #chat-stage {
  min-width: 0 !important;
  border: 1px solid var(--line) !important;
  border-radius: 20px !important;
  background: linear-gradient(160deg, rgba(19, 32, 67, .86), rgba(7, 14, 34, .91)) !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.045), 0 10px 30px rgba(0,0,0,.18) !important;
}
#left-sidebar { padding: 18px 13px !important; }
#chat-stage { padding: 17px 18px 14px !important; }
#right-rail { padding: 18px 13px !important; }
#left-sidebar > *, #right-rail > * { flex-shrink: 0 !important; }
.brand-wrap { text-align: center; padding: 7px 3px 22px; }
.robot-avatar {
  width: 88px; height: 88px; margin: 0 auto 12px; position: relative;
  display:flex; align-items:center; justify-content:center;
  border-radius: 25px;
  background: radial-gradient(circle at 50% 35%, rgba(87,143,255,.30), rgba(48,50,135,.15) 60%, rgba(10,18,44,.6));
  border: 1px solid rgba(119,153,255,.46);
  box-shadow: 0 0 24px rgba(69,119,255,.38), inset 0 0 18px rgba(104,130,255,.16);
}
.robot-head {
  width: 59px; height: 51px; border-radius: 19px 19px 22px 22px; position:relative;
  background: linear-gradient(145deg,#dbe8ff 0%,#8199d8 23%,#26375f 44%,#101a37 100%);
  box-shadow: 0 7px 16px rgba(0,0,0,.5), 0 0 15px rgba(82,139,255,.65);
  border: 2px solid rgba(204,221,255,.8);
}
.robot-face {
  position:absolute; inset:8px 7px 9px; border-radius:13px;
  background:linear-gradient(145deg,#07142f,#111b3d);
  box-shadow:inset 0 0 12px rgba(68,145,255,.5);
  display:flex; align-items:center; justify-content:center; gap:10px;
}
.robot-eye { width:8px; height:12px; border-radius:50%; background:#6be7ff; box-shadow:0 0 9px #49baff,0 0 16px #527dff; }
.robot-ear { position:absolute; top:17px; width:8px; height:18px; border-radius:6px; background:linear-gradient(#8dbaff,#5149bb); box-shadow:0 0 8px #5a7cff; }
.robot-ear.left {left:-7px}.robot-ear.right {right:-7px}
.brand-name {font-size:20px;font-weight:800;letter-spacing:.3px;color:#f5f7ff}
.brand-sub {font-size:10px;color:#9eadd0;margin-top:4px;letter-spacing:.25px}
.pro-pill {display:inline-block;margin-left:5px;padding:2px 6px;border-radius:6px;background:linear-gradient(90deg,#694bdb,#9a5dff);font-size:9px;color:white;vertical-align:3px}
.sidebar-label {font-size:9px;letter-spacing:1.5px;color:#7182ad;padding:8px 10px 9px}
.nav-item {display:flex;align-items:center;gap:11px;padding:11px 12px;margin:4px 0;border-radius:12px;color:#aab7d6;font-size:12px;border:1px solid transparent}
.nav-item.active {color:#fff;background:linear-gradient(100deg,rgba(78,103,255,.35),rgba(129,67,255,.22));border-color:rgba(128,117,255,.75);box-shadow:0 0 14px rgba(105,80,255,.32),inset 0 0 12px rgba(99,117,255,.10)}
.nav-icon {width:17px;text-align:center;color:#9eabff;font-size:15px}
.sidebar-spacer {height:20px}
.sidebar-promo {margin-top:20px;padding:14px 12px;border-radius:15px;background:linear-gradient(145deg,rgba(85,55,181,.65),rgba(29,31,91,.75));border:1px solid rgba(156,119,255,.55);box-shadow:0 0 22px rgba(105,63,255,.22)}
.promo-icon {font-size:19px;color:#ffe28a}.promo-title {font-size:12px;font-weight:700;color:#fff;margin:6px 0}.promo-copy {font-size:10px;line-height:1.55;color:#c4c9e9}
#topbar {align-items:center !important;justify-content:space-between !important;margin-bottom:13px !important}
.top-title {font-size:22px;font-weight:750;letter-spacing:-.5px;color:#f7f8ff}
.top-subtitle {font-size:11px;color:#9ba9c9;margin-top:4px}
.top-status {display:inline-flex;align-items:center;gap:7px;padding:7px 12px;border:1px solid rgba(74,225,194,.28);border-radius:20px;background:rgba(30,180,153,.08);font-size:10px;color:#7af0d2}
.status-dot {width:7px;height:7px;border-radius:50%;background:#42e6c1;box-shadow:0 0 9px #42e6c1}
#chat-window {
  border:1px solid rgba(110,139,255,.19) !important;
  border-radius:18px !important;
  background:linear-gradient(160deg,rgba(7,14,33,.90),rgba(11,19,43,.84)) !important;
  box-shadow:inset 0 0 25px rgba(59,91,185,.06) !important;
  color:#f1f4ff !important;
}
#chat-window .message, #chat-window [data-testid="bot"], #chat-window [data-testid="user"] {
  border-radius:15px !important;
}
#chat-window .message.user, #chat-window [data-testid="user"] {
  background:linear-gradient(120deg,rgba(73,78,207,.62),rgba(105,59,192,.65)) !important;
  border:1px solid rgba(143,125,255,.45) !important;
}
#chat-window .message.bot, #chat-window [data-testid="bot"] {
  background:rgba(21,34,66,.88) !important;
  border:1px solid rgba(104,133,220,.22) !important;
}
#chat-window p, #chat-window li, #chat-window td { color:#e3e9ff !important; }
#chat-window h1, #chat-window h2, #chat-window h3 {color:#fff !important}
#composer-row {align-items:stretch !important;gap:9px !important;margin-top:11px !important}
#message-box textarea {
  min-height:54px !important;max-height:120px !important;
  border-radius:15px !important;background:rgba(7,14,34,.95) !important;
  border:1px solid rgba(107,137,255,.48) !important;color:#f4f6ff !important;
  box-shadow:0 0 15px rgba(75,102,255,.12),inset 0 1px 8px rgba(0,0,0,.25) !important;
  font-size:13px !important;padding:15px 17px !important;
}
#message-box textarea:focus {border-color:#9a75ff !important;box-shadow:0 0 0 2px rgba(131,94,255,.16),0 0 20px rgba(94,91,255,.25) !important}
#message-box textarea::placeholder {color:#7887ad !important}
#send-button {
  min-width:58px !important;min-height:54px !important;border-radius:15px !important;
  color:white !important;font-size:19px !important;font-weight:700 !important;
  background:linear-gradient(135deg,#477dff,#8150f5) !important;
  border:1px solid rgba(172,174,255,.62) !important;
  box-shadow:0 0 17px rgba(98,104,255,.48),inset 0 1px 0 rgba(255,255,255,.25) !important;
  transition:transform .18s ease,box-shadow .18s ease !important;
}
#send-button:hover {transform:translateY(-2px);box-shadow:0 0 25px rgba(122,104,255,.72) !important}
#clear-button {background:rgba(22,34,67,.75) !important;color:#aebbe0 !important;border:1px solid rgba(111,135,211,.25) !important;border-radius:10px !important;font-size:11px !important}
#examples-area {margin-top:7px !important}
#examples-area button {background:rgba(30,43,83,.68) !important;color:#cbd6f7 !important;border:1px solid rgba(107,130,224,.24) !important;border-radius:10px !important;font-size:10px !important}
.rail-heading {padding:3px 3px 13px}
.eyebrow {display:block;font-size:9px;letter-spacing:1.6px;color:#7588bd;margin-bottom:5px}
.rail-title {font-size:16px;font-weight:700;color:#f3f5ff}
.metric-card {padding:14px 12px;margin-bottom:12px;border-radius:15px;background:linear-gradient(145deg,rgba(23,38,78,.88),rgba(10,19,44,.92));border:1px solid rgba(111,139,225,.23);box-shadow:inset 0 1px 0 rgba(255,255,255,.045),0 8px 22px rgba(0,0,0,.18)}
.metric-top {display:flex;justify-content:space-between;align-items:center}
.metric-label {font-size:8px;letter-spacing:1px;color:#94a4cc}
.metric-icon {color:#a994ff;font-size:15px}
.metric-value {font-size:26px;font-weight:750;color:#f4f6ff;margin-top:11px;letter-spacing:-.5px;text-shadow:0 0 14px rgba(94,133,255,.28)}
.metric-caption {font-size:9px;color:#8e9ec4;margin-top:3px}
.metric-track {height:5px;border-radius:8px;background:rgba(106,125,180,.18);margin-top:13px;overflow:hidden}
.metric-track span {display:block;height:100%;border-radius:8px;background:linear-gradient(90deg,#477dff,#a05cff);box-shadow:0 0 10px #765dff}
.metric-foot {display:flex;justify-content:space-between;margin-top:10px;font-size:9px;color:#8494b9}
.metric-foot strong {color:#6ce7d0;font-weight:600}
.mini-bars {display:flex;align-items:end;gap:4px;height:27px;margin-top:13px}
.mini-bars i {flex:1;border-radius:4px 4px 1px 1px;background:linear-gradient(180deg,#9a70ff,#477eff);box-shadow:0 0 7px rgba(110,106,255,.25)}
.mini-bars i:nth-child(1){height:35%}.mini-bars i:nth-child(2){height:55%}.mini-bars i:nth-child(3){height:43%}.mini-bars i:nth-child(4){height:70%}.mini-bars i:nth-child(5){height:52%}.mini-bars i:nth-child(6){height:86%}.mini-bars i:nth-child(7){height:62%}.mini-bars i:nth-child(8){height:95%}.mini-bars i:nth-child(9){height:68%}.mini-bars i:nth-child(10){height:78%}.mini-bars i:nth-child(11){height:58%}.mini-bars i:nth-child(12){height:88%}
.discovery-orbit {width:94px;height:94px;border-radius:50%;margin:13px auto 7px;display:grid;place-items:center;background:conic-gradient(from 210deg,#4c7fff 0 34%,#8b5aff 52%,#3e5db8 77%,rgba(81,105,170,.2) 78% 100%);box-shadow:0 0 17px rgba(102,96,255,.24)}
.orbit-inner {width:75px;height:75px;border-radius:50%;display:grid;place-items:center;background:#111d3e;border:1px solid rgba(162,151,255,.35);box-shadow:inset 0 0 18px rgba(88,109,255,.18)}
.orbit-inner span {font-size:20px;font-weight:800;color:#c8d4ff;text-shadow:0 0 12px #7e7aff}
.centered {text-align:center}
.rail-note {display:flex;gap:10px;padding:12px 9px;margin-top:6px;border-radius:13px;background:rgba(68,70,154,.13);border:1px solid rgba(118,112,220,.18)}
.note-spark {font-size:18px;color:#b89aff}.rail-note strong {font-size:10px;color:#dce4ff}.rail-note p {font-size:9px;line-height:1.45;color:#8999bd;margin:4px 0 0}
#footer-note {text-align:center;color:#62749f;font-size:9px;padding:8px 0 0}
button, textarea {transition:all .18s ease !important}
@media (max-width: 1050px) {
  .gradio-container {padding:8px !important}
  #estate-shell {gap:8px !important;padding:8px !important}
  #right-rail {display:none !important}
}
@media (max-width: 700px) {
  .gradio-container {padding:0 !important}
  #estate-shell {display:block !important;border-radius:0 !important;padding:8px !important}
  #left-sidebar {display:none !important}
  #chat-stage {padding:10px !important;border-radius:15px !important}
  #chat-window {height:65vh !important;min-height:420px !important}
  .top-title {font-size:19px}
}
"""

WELCOME_MESSAGE = [{
    "role": "assistant",
    "content": """# Welcome to EstateAI

Your intelligent Dubai real-estate discovery assistant.

Tell me what you're looking for. I can search and refine properties, compare listings,
and answer real-estate questions.

**Try asking:**
- Find a 3-bedroom townhouse for sale under AED 2 million.
- Show apartments for rent in Dubai Marina.
- Search both properties to buy and rent.
- Compare EST000768 and EST000769.
- What is the difference between ready and off-plan?

<small>EstateAI uses a synthetic demonstration database. Listings are not live market advertisements.</small>"""
}]

with gr.Blocks(title="EstateAI | Dubai Real Estate AI") as demo:
    session_state = gr.State(value=new_session_state())

    with gr.Row(elem_id="estate-shell"):
        with gr.Column(scale=2, min_width=175, elem_id="left-sidebar"):
            gr.HTML("""
            <div class="brand-wrap">
              <div class="robot-avatar">
                <div class="robot-head"><div class="robot-ear left"></div><div class="robot-ear right"></div>
                  <div class="robot-face"><i class="robot-eye"></i><i class="robot-eye"></i></div>
                </div>
              </div>
              <div class="brand-name">EstateAI <span class="pro-pill">AI</span></div>
              <div class="brand-sub">Dubai Real Estate Assistant</div>
            </div>
            <div class="sidebar-label">WORKSPACE</div>
            <div class="nav-item active"><span class="nav-icon">◉</span> Chat Assistant</div>
            <div class="nav-item"><span class="nav-icon">⌂</span> Property Search</div>
            <div class="nav-item"><span class="nav-icon">▤</span> Compare Properties</div>
            <div class="sidebar-label">DISCOVER</div>
            <div class="nav-item"><span class="nav-icon">◇</span> Knowledge Base</div>
            <div class="nav-item"><span class="nav-icon">▥</span> Market Insights</div>
            <div class="nav-item"><span class="nav-icon">⚙</span> Settings</div>
            <div class="sidebar-spacer"></div>
            <div class="sidebar-promo">
              <div class="promo-icon">✦</div>
              <div class="promo-title">Discover your next move</div>
              <div class="promo-copy">Explore Dubai property opportunities with your AI assistant.</div>
            </div>
            """)

        with gr.Column(scale=8, min_width=430, elem_id="chat-stage"):
            with gr.Row(elem_id="topbar"):
                gr.HTML("""
                <div>
                  <div class="top-title">Chatbot</div>
                  <div class="top-subtitle">AI-Powered Dubai Real Estate Assistant</div>
                </div>
                <div class="top-status"><span class="status-dot"></span> Online</div>
                """)
            chat_window = gr.Chatbot(
                value=WELCOME_MESSAGE,
                height=570,
                buttons=["copy", "copy_all"],
                elem_id="chat-window",
                placeholder="Start exploring properties with EstateAI.",
            )
            with gr.Row(elem_id="composer-row"):
                message_box = gr.Textbox(
                    placeholder="Ask EstateAI about properties in Dubai...",
                    show_label=False,
                    lines=1,
                    max_lines=4,
                    scale=8,
                    elem_id="message-box",
                    container=False,
                )
                send_button = gr.Button("➤", variant="primary", scale=1, elem_id="send-button")
            with gr.Row():
                clear_button = gr.Button("↺  Clear conversation", variant="secondary", size="sm", elem_id="clear-button")
            gr.Examples(
                examples=[
                    "Find a 3-bedroom townhouse for sale under AED 2 million.",
                    "Show me apartments for rent in Dubai Marina.",
                    "Search both properties to buy and rent.",
                    "Find furnished villas with 4 bedrooms.",
                    "Compare EST000768 and EST000769.",
                    "What is the difference between ready and off-plan?",
                ],
                inputs=message_box,
                label="QUICK START — TRY ASKING",
            )
            gr.HTML('<div id="footer-note">EstateAI · Demonstration real-estate marketplace · Property records are synthetic, not live listings.</div>')

            send_button.click(
                fn=chat_with_estateai,
                inputs=[message_box, chat_window, session_state],
                outputs=[chat_window, message_box, session_state],
            )
            message_box.submit(
                fn=chat_with_estateai,
                inputs=[message_box, chat_window, session_state],
                outputs=[chat_window, message_box, session_state],
            )
            clear_button.click(
                fn=clear_chat,
                inputs=[],
                outputs=[chat_window, message_box, session_state],
            )

        with gr.Column(scale=2, min_width=185, elem_id="right-rail"):
            gr.HTML(get_dashboard_stats_html())

if __name__ == "__main__":
    print("\\n" + "=" * 55)
    print("ESTATEAI - REAL ESTATE MARKETPLACE")
    print("=" * 55)
    print("AI Provider : Google Gemini")
    print("AI Model    :", MODEL_NAME)
    print("Database    : SQLite")
    print("Interface   : Gradio")
    try:
        stats = get_dataset_stats()
        print("\\nDATABASE STATISTICS")
        for table, count in stats.items():
            print(f"{table.capitalize():15}: {count:,} records")
    except Exception as error:
        print("Database statistics unavailable:", type(error).__name__, str(error))
    print("\\nStarting EstateAI...\\n")
    import os

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
    theme=gr.themes.Default(),
    css=CUSTOM_CSS
)
