from __future__ import annotations

import html
import re

from online_dfs_agent.modules.state.gui_state import (
    GUIElement,
    GUIState,
)


def action_context_keywords(
    element: GUIElement,
    state: GUIState,
    max_keywords: int = 4,
) -> list[str]:
    """
    Return the same semantic context used when presenting an action
    candidate to the LLM.

    Example for an unnamed checkbox:

        [
            "Add Attribute",
            "Options",
            "↓ Attribute Code: color",
            "Attribute Label: Color",
        ]
    """
    target = element_text(
        element,
        state,
    )

    keywords = context_keywords(
        element,
        state,
    )

    # The candidate formatter displays target separately,
    # so remove it from context.
    if target:
        target_key = target.casefold()

        keywords = [
            keyword
            for keyword in keywords
            if keyword.casefold() != target_key
        ]

    # Page title is already global context and should not be used
    # to distinguish elements on the same page.
    page_title = clean_context_keyword(
        state.title or ""
    )

    if page_title:
        page_title_key = page_title.casefold()

        keywords = [
            keyword
            for keyword in keywords
            if keyword.casefold() != page_title_key
        ]

    return keywords[:max_keywords]


def context_keywords(
    element: GUIElement,
    state: GUIState,
    max_keywords: int = 8,
) -> list[str]:
    """
    Build a compact, task-independent description of an action target.

    Keywords may come from:
    - surrounding named sections and menus
    - labels immediately preceding structural containers
    - the same structured row/group when available
    - the target element itself

    The executable action is never modified.
    """
    target_label = element_text(
        element,
        state,
    )

    surrounding = surrounding_context_keywords(
        element,
        state,
    )
    structured = structured_context_keywords(
        element,
        state,
    )

    # Keep the surrounding context compact. When it is deep, preserve
    # one broad label and the two nearest labels.
    if len(surrounding) > 3:
        surrounding = [
            surrounding[0],
            *surrounding[-2:],
        ]

    # Reserve space for the target itself.
    keyword_limit_before_target = (
        max_keywords - 1
        if target_label
        else max_keywords
    )

    keywords = deduplicate_keywords(
        surrounding + structured
    )[:keyword_limit_before_target]

    if target_label:
        target_key = target_label.casefold()

        if all(
            keyword.casefold() != target_key
            for keyword in keywords
        ):
            keywords.append(target_label)

    if not keywords:
        # A role is useful only as a final fallback for unlabeled
        # controls such as icon-only buttons or empty checkboxes.
        keywords.append(element.role.lower())

    return keywords[:max_keywords]

def surrounding_context_keywords(
    element: GUIElement,
    state: GUIState,
) -> list[str]:
    """
    Collect broad-to-local context from the accessibility hierarchy.

    A preceding sibling label is especially important for structures like:

        StaticText 'Reviews'
        menu
            link 'By Customers'
            link 'By Products'

    where 'Reviews' is not an ancestor of the target link.
    """
    ancestors: list[GUIElement] = []
    current = parent(element, state)

    while current is not None:
        ancestors.append(current)
        current = parent(current, state)

    ancestors.reverse()

    keywords: list[str] = []

    for ancestor in ancestors:
        preceding_label = preceding_context_label(
            ancestor,
            state,
        )

        if preceding_label:
            keywords.append(preceding_label)

        ancestor_label = own_context_text(ancestor)

        if (
            ancestor_label
            and ancestor.role.lower()
            in {
                "heading",
                "region",
                "navigation",
                "tab",
                "tabpanel",
                "dialog",
                "form",
                "group",
                "fieldset",
                "menuitem",
                "treeitem",
            }
        ):
            keywords.append(ancestor_label)

    # Inputs sometimes have a separate label immediately before them.
    if (
        not own_context_text(element)
        and element.role.lower()
        in {
            "textbox",
            "searchbox",
            "combobox",
            "spinbutton",
            "checkbox",
            "radio",
            "switch",
            "slider",
        }
    ):
        direct_label = preceding_context_label(
            element,
            state,
        )

        if direct_label:
            keywords.append(direct_label)

    return deduplicate_keywords(keywords)

def structured_context_keywords(
    element: GUIElement,
    state: GUIState,
    max_items: int = 4,
) -> list[str]:
    """
    Add compact context from the same structured row when one exists.

    This is schema-independent: headers and values are read directly from
    the accessibility tree. The output remains a flat keyword list.
    """
    row_roles = {"row", "tablerow"}
    cell_roles = {
        "gridcell",
        "cell",
        "tablecell",
        "rowheader",
        "columnheader",
    }
    table_roles = {"table", "grid", "treegrid"}

    row = nearest_ancestor(
        element,
        state,
        row_roles,
    )

    if row is None:
        return []

    target_cell = nearest_ancestor(
        element,
        state,
        cell_roles,
    )
    table = nearest_ancestor(
        row,
        state,
        table_roles,
    )

    row_cells = descendants_with_roles(
        row,
        state,
        cell_roles,
        max_items=20,
    )

    if not row_cells:
        return []

    headers: list[str] = []

    if table is not None:
        table_rows = descendants_with_roles(
            table,
            state,
            row_roles,
            max_items=50,
        )

        for possible_header_row in table_rows:
            header_cells = descendants_with_roles(
                possible_header_row,
                state,
                {"columnheader"},
                max_items=20,
            )

            if header_cells:
                headers = [
                    element_text(cell, state)
                    for cell in header_cells
                ]
                break

    keywords: list[str] = []

    # Include the target column first when it can be identified.
    if target_cell is not None:
        for index, cell in enumerate(row_cells):
            if cell.element_id != target_cell.element_id:
                continue

            if index < len(headers) and headers[index]:
                keywords.append(headers[index])

            break

    # Then include short header/value pairs from the same row.
    for index, cell in enumerate(row_cells):
        value = element_text(cell, state)

        if not value:
            continue

        header = (
            headers[index]
            if index < len(headers)
            else ""
        )

        keyword = (
            f"{header}: {value}"
            if header and header.casefold() != value.casefold()
            else value
        )

        cleaned = clean_context_keyword(keyword)

        if cleaned:
            keywords.append(cleaned)

        if len(
            deduplicate_keywords(keywords)
        ) >= max_items:
            break

    return deduplicate_keywords(
        keywords
    )[:max_items]

def preceding_context_label(
    element: GUIElement,
    state: GUIState,
) -> str | None:
    parent_element = parent(element, state)

    if parent_element is None:
        return None

    siblings = list(parent_element.children_ids)

    try:
        index = siblings.index(element.element_id)
    except ValueError:
        return None

    label_roles = {
        "statictext",
        "heading",
        "label",
        "legend",
        "tab",
        "button",
        "link",
        "menuitem",
        "rowheader",
        "columnheader",
    }

    # Check only a few nearby siblings to avoid pulling unrelated text
    # from distant parts of the page.
    for sibling_id in reversed(
        siblings[max(0, index - 3):index]
    ):
        sibling = state.elements.get(sibling_id)

        if sibling is None:
            continue

        if sibling.role.lower() not in label_roles:
            continue

        label = element_text(
            sibling,
            state,
        )

        if label:
            return label

    return None

def element_text(
    element: GUIElement,
    state: GUIState,
) -> str:
    """
    Return one concise accessible label.

    Prefer the element's own accessible name. For an unnamed interactive
    control, use the first meaningful descendant label instead of joining
    all descendant text.
    """
    own_text = own_context_text(element)

    if own_text:
        return own_text

    for descendant in descendants(
        element,
        state,
        max_items=12,
    ):
        descendant_text = own_context_text(
            descendant
        )

        if descendant_text:
            return descendant_text

    return ""

def own_context_text(
    element: GUIElement,
) -> str:
    return clean_context_keyword(
        element.name
    ) or ""

def clean_context_keyword(
    value: str,
    max_chars: int = 120,
) -> str | None:
    if not isinstance(value, str):
        return None

    value = html.unescape(value)
    value = value.replace("\xa0", " ")
    # Remove literal escaped non-breaking spaces, e.g. "\\xa0".
    value = re.sub(
        r"\\xa0",
        " ",
        value,
        flags=re.IGNORECASE,
    )

    # Remove literal escaped private-use characters, e.g. "\\ue60c".
    value = re.sub(
        r"\\u(?:e[0-9a-f]{3}|f[0-8][0-9a-f]{2})",
        " ",
        value,
        flags=re.IGNORECASE,
    )

    # Remove actual Unicode private-use characters, e.g. "\ue60c".
    value = re.sub(
        r"[\ue000-\uf8ff]",
        " ",
        value,
    )

    # Remove invisible Unicode formatting characters.
    value = re.sub(
        r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f]",
        " ",
        value,
    )

    # Remove ASCII control characters.
    value = re.sub(
        r"[\x00-\x1f\x7f]",
        " ",
        value,
    )

    value = re.sub(r"\s+", " ", value).strip()

    if not value:
        return None

    # Remove unlabeled generic remnants such as ": Any".
    if re.fullmatch(
        r"[:;|,.\-–—]\s*(?:any|undefined|none|null|n/?a)",
        value,
        flags=re.IGNORECASE,
    ):
        return None

    # Remove values consisting only of repeated "undefined".
    words = value.casefold().split()

    if words and all(word == "undefined" for word in words):
        return None

    # Remove punctuation left behind after deleting icons.
    value = value.strip(" '\"\t:;|,.-–—")

    if not value:
        return None

    if value.lower().startswith(
        ("http://", "https://")
    ):
        return None

    normalized = value.casefold()

    noise_fragments = (
        "loading...",
        "the information in this tab has been changed",
        "this tab contains invalid data",
        "please resolve this before saving",
    )

    if any(
        fragment in normalized
        for fragment in noise_fragments
    ):
        return None

    # Avoid aggregate accessibility names containing entire sections.
    if len(value) > max_chars:
        return None

    # Reject strings containing only punctuation or symbols.
    if not re.search(r"[A-Za-z0-9]", value):
        return None

    return value

def deduplicate_keywords(
    keywords: list[str],
) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()

    for keyword in keywords:
        key = keyword.casefold()

        if key in seen:
            continue

        seen.add(key)
        result.append(keyword)

    return result

def nearest_ancestor(
    element: GUIElement,
    state: GUIState,
    roles: set[str],
) -> GUIElement | None:
    current: GUIElement | None = element

    while current is not None:
        if current.role.lower() in roles:
            return current

        current = parent(current, state)

    return None

def parent(
    element: GUIElement,
    state: GUIState,
) -> GUIElement | None:
    if element.parent_id is None:
        return None

    return state.elements.get(element.parent_id)

def descendants(
    element: GUIElement,
    state: GUIState,
    max_items: int,
) -> list[GUIElement]:
    result: list[GUIElement] = []
    pending = list(element.children_ids)

    while pending and len(result) < max_items:
        child_id = pending.pop(0)
        child = state.elements.get(child_id)

        if child is None:
            continue

        result.append(child)
        pending.extend(child.children_ids)

    return result

def descendants_with_roles(
    element: GUIElement,
    state: GUIState,
    roles: set[str],
    max_items: int,
) -> list[GUIElement]:
    return [
        descendant
        for descendant in descendants(
            element,
            state,
            max_items=max_items * 4,
        )
        if descendant.role.lower() in roles
    ][:max_items]
