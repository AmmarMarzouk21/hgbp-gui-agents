from __future__ import annotations

import re

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import GUIElement, GUIState
from online_dfs_agent.modules.actions.element_context import (
    action_context_keywords,
)
from online_dfs_agent.modules.actions.actions_errors import (
    ActionRebindingError,
)


def rebind_action(
    *,
    action: GUIAction,
    old_state: GUIState,
    new_state: GUIState,
) -> GUIAction:
    """
    Rebind an action from the element layout of old_state
    to the equivalent semantic element in new_state.
    """
    if action.element_id is None:
        return action

    try:
        old_element_id = int(action.element_id)
    except (TypeError, ValueError) as exc:
        raise ActionRebindingError(
            f"Invalid element ID: {action.element_id!r}"
        ) from exc

    old_element = old_state.elements.get(old_element_id)

    if old_element is None:
        raise ActionRebindingError(
            f"Element {old_element_id} does not exist in "
            f"source state {old_state.state_id}"
        )

    old_role = canonical_element_role(old_element.role)
    old_name = normalize_element_text(old_element.name)

    same_role_candidates = [
        new_element
        for new_element in new_state.elements.values()
        if canonical_element_role(
            new_element.role
        ) == old_role
    ]

    name_candidates = [
        candidate
        for candidate in same_role_candidates
        if normalize_element_text(
            candidate.name
        ) == old_name
    ]
    
    if len(name_candidates) == 1:
        candidates = name_candidates
    else:
        # If the name produced duplicates, use those duplicates.
        #
        # If the name produced zero candidates, broaden to all elements
        # with the same role. This is important for dynamic Magento names
        # such as notice-ABC123.
        candidates = (
            name_candidates
            if name_candidates
            else same_role_candidates
        ) 
        
        candidates = disambiguate_by_action_context(
            old_element=old_element,
            old_state=old_state,
            candidates=candidates,
            new_state=new_state,
        )
        
        if len(candidates) > 1:
            candidates = disambiguate_element_candidates(
                old_element=old_element,
                old_state=old_state,
                candidates=candidates,
                new_state=new_state,
            )


    if len(candidates) != 1:
        raise ActionRebindingError(
            f"Could not uniquely rebind {action.to_raw()!r}. "
            f"Expected role={old_role!r}, name={old_name!r}; "
            f"found {len(candidates)} matches."
        )

    new_element_id = candidates[0].element_id

    rebound_raw = re.sub(
        r"^([a-z_]+\s+\[)\d+(\])",
        rf"\g<1>{new_element_id}\2",
        action.to_raw(),
        count=1,
    )
    
    if (
        new_element_id != old_element_id
        and rebound_raw == action.to_raw()
    ):
        raise ActionRebindingError(
            "Could not replace the element ID in action: "
            f"{action.to_raw()!r}"
        )

    try:
        return GUIAction.from_raw(rebound_raw)
    except Exception as exc:
        raise ActionRebindingError(
            f"Could not rebuild action: {rebound_raw!r}"
        ) from exc
        
        
def disambiguate_element_candidates(
    *,
    old_element: GUIElement,
    old_state: GUIState,
    candidates: list[GUIElement],
    new_state: GUIState,
) -> list[GUIElement]:
    """
    Resolve duplicate role/name elements using only lightweight structural
    context.

    First use the nearest named table row. If that is unavailable, use the
    named ancestor path. Complete row contents are not stored.
    """
    old_row_name = nearest_named_row(
        element=old_element,
        state=old_state,
    )

    if old_row_name:
        row_matches = [
            candidate
            for candidate in candidates
            if nearest_named_row(
                element=candidate,
                state=new_state,
            )
            == old_row_name
        ]

        if len(row_matches) == 1:
            return row_matches

        if row_matches:
            candidates = row_matches

    old_ancestor_path = (
        named_ancestor_path(
            element=old_element,
            state=old_state,
        )
    )

    path_matches = [
        candidate
        for candidate in candidates
        if named_ancestor_path(
            element=candidate,
            state=new_state,
        )
        == old_ancestor_path
    ]

    if path_matches:
        return path_matches

    return candidates


def nearest_named_row(
    *,
    element: GUIElement,
    state: GUIState,
) -> str | None:
    current: GUIElement | None = element

    while current is not None:
        role = canonical_element_role(
            current.role
        )

        if role == "tablerow":
            return row_identifier(
                row=current,
                state=state,
            )

        if current.parent_id is None:
            return None

        current = state.elements.get(
            current.parent_id
        )

    return None


def row_identifier(
    *,
    row: GUIElement,
    state: GUIState,
) -> str | None:
    """
    Build a temporary identifier from meaningful names inside the row.

    It is calculated only when rebinding ambiguous elements and is not
    permanently stored with every action.
    """
    names: list[str] = []
    pending = list(row.children_ids)

    while pending:
        child_id = pending.pop(0)
        child = state.elements.get(child_id)

        if child is None:
            continue

        name = normalize_element_text(
            child.name
        )

        if name and name not in names:
            names.append(name)

        pending.extend(child.children_ids)

    if not names:
        return None

    return " | ".join(names)


def named_ancestor_path(
    *,
    element: GUIElement,
    state: GUIState,
    max_depth: int = 5,
) -> tuple[tuple[str, str], ...]:
    """
    Return a small stable structural context for duplicate elements.
    """
    path: list[
        tuple[str, str]
    ] = []

    parent_id = element.parent_id

    while (
        parent_id is not None
        and len(path) < max_depth
    ):
        parent = state.elements.get(
            parent_id
        )

        if parent is None:
            break

        parent_role = (
            canonical_element_role(
                parent.role
            )
        )
        parent_name = (
            normalize_element_text(
                parent.name
            )
        )

        if parent_name:
            path.append(
                (
                    parent_role,
                    parent_name,
                )
            )

        parent_id = parent.parent_id

    return tuple(path)


def normalize_element_text(
    value: str,
) -> str:
    return re.sub(
        r"\s+",
        " ",
        value,
    ).strip().casefold()


def canonical_element_role(
    role: str,
) -> str:
    normalized_role = role.strip().casefold()

    role_mapping = {
        "row": "tablerow",
        "tablerow": "tablerow",
        "layouttablerow": "tablerow",

        "cell": "tablecell",
        "gridcell": "tablecell",
        "layouttablecell": "tablecell",
        "columnheader": "tablecell",
        "rowheader": "tablecell",
    }

    return role_mapping.get(
        normalized_role,
        normalized_role,
    )  
    

def disambiguate_by_action_context(
    *,
    old_element: GUIElement,
    old_state: GUIState,
    candidates: list[GUIElement],
    new_state: GUIState,
) -> list[GUIElement]:
    """
    Disambiguate elements using the same semantic context shown
    to the LLM by the action generator.
    """

    old_context = _normalized_context(
        old_element,
        old_state,
    )

    if not old_context:
        return candidates

    # First try an exact semantic-context match.
    exact_matches = [
        candidate
        for candidate in candidates
        if _normalized_context(
            candidate,
            new_state,
        ) == old_context
    ]

    if len(exact_matches) == 1:
        print(
            "ActionRebinder: uniquely rebound using "
            "exact action context:",
            old_context,
        )
        return exact_matches

    if exact_matches:
        candidates = exact_matches

    # If tiny replay differences changed one context field,
    # rank by context overlap.
    scored: list[
        tuple[int, GUIElement]
    ] = []

    old_context_set = set(old_context)

    for candidate in candidates:
        candidate_context = set(
            _normalized_context(
                candidate,
                new_state,
            )
        )

        score = len(
            old_context_set
            & candidate_context
        )

        scored.append(
            (score, candidate)
        )

    if not scored:
        return candidates

    best_score = max(
        score
        for score, _candidate in scored
    )

    # Do not rebind based on only one weak shared word such as
    # "Add Attribute".
    if best_score < 2:
        return candidates

    best_candidates = [
        candidate
        for score, candidate in scored
        if score == best_score
    ]

    if len(best_candidates) == 1:
        print(
            "ActionRebinder: uniquely rebound using "
            f"context overlap score={best_score}:",
            old_context,
        )

        return best_candidates

    return best_candidates


def _normalized_context(
    element: GUIElement,
    state: GUIState,
) -> tuple[str, ...]:
    return tuple(
        normalize_element_text(keyword)
        for keyword in action_context_keywords(
            element,
            state,
            max_keywords=4,
        )
        if normalize_element_text(keyword)
    )