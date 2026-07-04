from __future__ import annotations

import re
from enum import IntEnum
from dataclasses import dataclass

from browser_env.actions import Action, create_id_based_action


class ActionTypes(IntEnum):
    """Valid action types for browser env."""

    NONE = 0
    # mouse wheel and keyboard, universal across all action spaces
    SCROLL = 1
    KEY_PRESS = 2

    # low level mouse and keyboard actions
    MOUSE_CLICK = 3
    KEYBOARD_TYPE = 4
    MOUSE_HOVER = 5

    # mid level mouse and keyboard actions
    CLICK = 6
    TYPE = 7
    HOVER = 8

    # page level actions, universal across all action spaces
    PAGE_FOCUS = 9
    NEW_TAB = 10
    GO_BACK = 11
    GO_FORWARD = 12
    GOTO_URL = 13
    PAGE_CLOSE = 14

    # high-leval actions that playwright support
    CHECK = 15
    SELECT_OPTION = 16

    STOP = 17

    def __str__(self) -> str:
        return f"ACTION_TYPES.{self.name}"
    
@dataclass(frozen=True)
class GUIAction:
    raw: str
    action_type: ActionTypes

    element_id: str | None = None
    text: str | None = None
    direction: str | None = None
    key_comb: str | None = None
    url: str | None = None
    answer: str | None = None

    @classmethod
    def from_raw(cls, raw: str) -> "GUIAction":
        raw = cls._normalize_raw(raw)

        env_action = create_id_based_action(raw)
        action_type = ActionTypes(env_action["action_type"])

        return cls(
            raw=raw,
            action_type=action_type,
            element_id=env_action["element_id"] or None,
            text=cls._extract_text(raw),
            direction=env_action["direction"] or None,
            key_comb=env_action["key_comb"] or None,
            url=env_action["url"] or None,
            answer=env_action["answer"] or None,
        )

    def to_raw(self) -> str:
        return self.raw

    def to_webarena_action(self) -> Action:
        return create_id_based_action(self.raw)

    @property
    def is_stop(self) -> bool:
        return self.action_type == ActionTypes.STOP

    @staticmethod
    def _normalize_raw(raw: str) -> str:
        raw = raw.strip()

        # WebArena source uses close_tab, while some tables/docs say tab_close.
        if raw == "tab_close":
            return "close_tab"

        return raw

    @staticmethod
    def _extract_text(raw: str) -> str | None:
        """
        WebArena official id-based type format:
            type [element_id] [text] [enter_flag]

        Example:
            type [10] [admin] [1]
        """
        match = re.fullmatch(
            r"type\s+\[(\d+)\]\s+\[(.*)\]\s+\[([01])\]",
            raw,
            flags=re.DOTALL,
        )

        if not match:
            return None

        return match.group(2)