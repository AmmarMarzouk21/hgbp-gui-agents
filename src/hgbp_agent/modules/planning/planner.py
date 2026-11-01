from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field

from hgbp_agent.llm.llm_client import (
    LLMClientProtocol,
    OllamaNativeLLMClient,
)
from hgbp_agent.modules.planning.task_plan import (
    PlanStep,
    TaskPlan,
)

IMPORTANT_ELEMENT_ROLES = {
    "rootwebarea",
    "heading",
    "navigation",
    "menubar",
    "menu",
    "menuitem",
    "toolbar",
    "link",
    "button",
    "textbox",
    "searchbox",
    "combobox",
    "listbox",
    "option",
    "checkbox",
    "radio",
    "spinbutton",
    "tab",
    "tabpanel",
    "treeitem",
    "form",
    "dialog",
    "region",
    "group",
    "columnheader",
}


@dataclass
class LLMPlanner:
    """
    Produce a minimal, high-level plan that guides GUI exploration.

    The planner receives a compact selection of important visible elements
    instead of the complete accessibility-tree observation.

    The plan guides exploration but does not define task completion.
    """

    llm_client: LLMClientProtocol = field(default_factory=OllamaNativeLLMClient)
    max_steps: int = 4
    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 8192
    max_context_elements: int = 60
    max_step_chars: int = 240
    reasoning_effort: str = "medium"

    def plan(
        self,
        task_instruction: str,
        initial_observation: str | None = None,
        initial_url: str | None = None,
        *,
        replanning_context: str | None = None,
    ) -> TaskPlan:
        system_prompt = self._system_prompt()

        user_prompt = self._user_prompt(
            task_instruction=task_instruction,
            initial_observation=initial_observation,
            initial_url=initial_url,
            replanning_context=replanning_context,
        )

        # print("--- LLM Planner System Prompt ---")
        # print(system_prompt)
        # print("--- End of LLM Planner System Prompt ---")

        # print("--- LLM Planner User Prompt ---")
        # print(user_prompt)
        # print("--- End of LLM Planner User Prompt ---")

        response = self.llm_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            reasoning_effort=self.reasoning_effort,
            module="planner",
            phase="agent",
        )
        print("--- LLM Planner Raw Response ---")
        print(response)
        print("--- End of LLM Planner Raw Response ---")

        substeps = self._parse_substeps(response)

        # A usable plan is safer than silently returning an empty plan.
        if not substeps:
            substeps = [task_instruction.strip()]

        substeps = substeps[: self.max_steps]

        steps = tuple(
            PlanStep(
                index=index,
                description=description,
            )
            for index, description in enumerate(
                substeps,
                start=1,
            )
        )

        return TaskPlan(
            task_instruction=task_instruction,
            steps=steps,
        )

    def _system_prompt(self) -> str:
        return (
            "You are the high-level planner of a GUI agent. "
            "Create the smallest useful set of intermediate outcomes needed "
            "to satisfy the exact original user task. "
            "The supplied website context contains selected important visible "
            "elements from the current page. It is partial and may include "
            "elements unrelated to the task. Use it to understand the website "
            "and possible directions, but do not create a plan step merely "
            "because an element is visible. The task may require navigating "
            "beyond the current screen. "
            "First determine what direct evidence or visible outcome would "
            "satisfy the task. Prefer direct evidence and direct task outcomes "
            "over indirect signals, proxies, statistics, popularity, inferred "
            "behavior, or speculative analysis. "
            "When the website context supports a relevant direction, you may "
            "refer to it at a high level. When the route is uncertain, describe "
            "what information or outcome must be found rather than inventing "
            "an exact route. "
            "Do not output browser actions, click/type/scroll commands, "
            "element IDs, or a final-answer step. "
            "Return JSON only."
        )

    def _user_prompt(
        self,
        task_instruction: str,
        initial_observation: str | None,
        initial_url: str | None,
        replanning_context: str | None = None,

    ) -> str:
        context_block = self._build_website_context(
            initial_observation=initial_observation,
            initial_url=initial_url,
        )

        schema = PLANNER_PROMPT.format(MAX_STEPS=self.max_steps)

        if not replanning_context:
            return textwrap.dedent(f"""
                Original task:
                {task_instruction}

                Website context:
                {context_block}

                {schema}
                """).strip()

        return (
            f"Original task:\n{task_instruction}\n\n"
            f"Website context:\n{context_block}\n\n"
            f"Replanning context:\n{replanning_context}\n\n"
            "Revise the previous plan using the current GUI evidence "
            "and information from unsuccessful exploration.\n"
            "Preserve objectives supported by completed work.\n"
            "If the previous plan is still appropriate, reproduce its substeps "
            "exactly without rewording them. Otherwise, revise only what "
            "the new evidence requires.\n"
            "Avoid repeating ineffective approaches.\n"
            "Return only the remaining high-level objectives.\n\n"
            f"{schema}"
        )

    def _build_website_context(
        self,
        initial_observation: str | None,
        initial_url: str | None,
    ) -> str:
        parts: list[str] = []

        if initial_url:
            parts.append(f"Initial URL:\n{initial_url}")

        if initial_observation:
            important_elements = self._extract_important_elements(initial_observation)

            if important_elements:
                parts.append(
                    "Important visible elements:\n"
                    + "\n".join(f"- {element}" for element in important_elements)
                )
            else:
                parts.append("Important visible elements:\n" "None extracted.")

        if not parts:
            return "No website context provided."

        return "\n\n".join(parts)

    def _extract_important_elements(
        self,
        observation: str,
    ) -> list[str]:
        """
        Extract generally useful elements from the accessibility tree.

        Element IDs, static text, rows, and grid cells are not included.
        """
        elements: list[str] = []
        seen: set[str] = set()

        for raw_line in observation.splitlines():
            line = raw_line.strip()

            match = re.match(
                r"\[\d+\]\s+" r"([A-Za-z][A-Za-z0-9]*)\s*" r"(.*)",
                line,
            )

            if not match:
                continue

            role = match.group(1)
            remainder = match.group(2).strip()

            if role.casefold() not in IMPORTANT_ELEMENT_ROLES:
                continue

            name = self._extract_accessible_name(remainder)

            if not name:
                continue

            item = f"{role}: {name}"
            normalized = item.casefold()

            if normalized in seen:
                continue

            seen.add(normalized)
            elements.append(item)

            if len(elements) >= self.max_context_elements:
                break

        return elements

    @staticmethod
    def _extract_accessible_name(
        remainder: str,
    ) -> str:
        """
        Extract the quoted accessible name from an observation line.
        """
        if not remainder or remainder[0] not in {"'", '"'}:
            return ""

        quote = remainder[0]
        end_index = remainder.find(
            quote,
            1,
        )

        if end_index == -1:
            return ""

        name = remainder[1:end_index]

        return re.sub(
            r"\s+",
            " ",
            name,
        ).strip()

    def _parse_substeps(
        self,
        response: str,
    ) -> list[str]:
        data = self._parse_json(response)
        raw_substeps = data.get("substeps")

        if not isinstance(raw_substeps, list):
            raise TypeError(
                "Planner response missing list field " f"'substeps': {response}"
            )

        substeps: list[str] = []
        seen: set[str] = set()

        for item in raw_substeps:
            if not isinstance(item, str):
                continue

            item = re.sub(
                r"\s+",
                " ",
                item,
            ).strip()

            if not item:
                continue

            item = item[: self.max_step_chars].rstrip()

            normalized = item.casefold()

            if normalized in seen:
                continue

            seen.add(normalized)
            substeps.append(item)

        return substeps

    def _parse_json(
        self,
        text: str,
    ) -> dict:
        text = text.strip()

        try:
            parsed = json.loads(text)

        except json.JSONDecodeError:
            # Repair a common model formatting error:
            # {"substeps": [...}  ->  {"substeps": [...]}
            if (
                text.startswith('{"substeps":[')
                and text.endswith("}")
                and text.count("[") == text.count("]") + 1
            ):
                repaired_text = text[:-1] + "]}"
                parsed = json.loads(repaired_text)

            else:
                match = re.search(
                    r"\{.*\}",
                    text,
                    flags=re.DOTALL,
                )

                if not match:
                    raise ValueError(
                        "Could not parse planner JSON " f"response: {text}"
                    )

                parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise TypeError("Planner JSON response must be " f"an object: {text}")

        return parsed


PLANNER_PROMPT = """
Return JSON only using this exact schema:
{{
  "substeps": [
    "necessary high-level outcome"
  ]
}}

Planning procedure:
1. Determine the minimum direct evidence or visible outcome needed to satisfy
   the exact original task.
2. Use the website context only to understand the website and possible
   directions.
3. Exclude indirect, optional, speculative, or merely related information.
4. Produce the fewest necessary high-level substeps.
5. Do not add info on possible actions, tabs, buttons, or any GUI element, keep the steps general.

Rules:
- Return between 1 and {MAX_STEPS} substeps.
- Every substep must be necessary for satisfying the original task.
- If removing a substep would still allow the task to be completed, omit it.
- The website context is partial and may contain unrelated elements.
- The task may require navigating beyond the current screen.
- Do not create one substep for every visible element or data type.
- When a route is uncertain, describe what must be found rather than
  inventing an exact route.
- Each substep must be short, simple, task-specific, and high-level.
- Describe outcomes, not concrete GUI actions.
- Do not include a step to summarize, answer, report, or return the result.
  The completion detector handles the final response.
- No element IDs.
- No markdown.
- No explanation outside JSON.
""".strip()
