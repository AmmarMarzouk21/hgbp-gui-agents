from __future__ import annotations

import re

from online_dfs_agent.modules.actions.gui_action import GUIAction
from online_dfs_agent.modules.state.gui_state import GUIElement, GUIState


class ActionRebindingError(RuntimeError):
    pass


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

    candidates = [
        new_element
        for new_element in new_state.elements.values()
        if (
            canonical_element_role(new_element.role) == old_role
            and normalize_element_text(new_element.name) == old_name
        )
    ]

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