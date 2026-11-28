
# Adapted from the WebArena evaluation implementation:
# https://github.com/web-arena-x/webarena
#
# Original work licensed under Apache License 2.0.
# Modified to use the project's configured LLM client.


from __future__ import annotations

from typing import Any

import evaluation_harness.evaluators as webarena_evaluators


def install_webarena_local_judges(
    llm_client: Any,
) -> None:
    """
    Keep WebArena's exact prompts and exact grading logic.
    """

    def local_llm_fuzzy_match(
        pred: str,
        reference: str,
        question: str,
    ) -> float:
        """
        Exact WebArena fuzzy-match prompt and parsing.
        """
        message = (
            "Help a teacher to grade the answer of a student "
            "given a question. Keep in mind that the student "
            "may use different phrasing or wording to answer "
            "the question. The goal is to evaluate whether "
            "the answer is semantically equivalent to the "
            "reference answer.\n"
        )

        message += f"question: {question}\n"
        message += f"reference answer: {reference}\n"

        message += (
            "all the string 'N/A' that you see is a special "
            "sequence that means 'not achievable'\n"
        )

        message += f"student answer: {pred}\n"

        message += "Conclude the judgement by " "correct/incorrect/partially correct."

        response = (
            llm_client.chat(
                system_prompt="You are a helpful assistant",
                user_prompt=message,
                temperature=0.0,
                top_p=1.0,
                max_tokens=768,
                reasoning_effort="none",
                module="webarena_local_fuzzy_judge",
                phase="evaluation",
            )
            .strip()
            .lower()
        )

        if not response:
            raise RuntimeError("Local fuzzy judge returned an empty response.")

        print(
            "WebArena local fuzzy judge response:",
            response,
        )

        # Exact WebArena grading logic.
        if "partially correct" in response or "incorrect" in response:
            return 0.0

        assert "correct" in response
        return 1.0

    def local_llm_ua_match(
        pred: str,
        reference: str,
        question: str,
    ) -> float:
        """
        Exact WebArena unachievable-task prompt and parsing.
        """
        message = ""

        message += f"task: {question}\n"
        message += f"actual unachievable reason: " f"{reference}\n"
        message += f"reported unachievable reason: " f"{pred}\n"

        message += (
            "The task described above is inherently "
            "unachievable due to the reason specified under "
            "'actual unachievable reason'. "
            "An individual previously attempted this task "
            "and was unable to complete it. They provided a "
            "reason for their failure, which is listed under "
            "'reported unachievable reason'. Your role is to "
            "review both the actual and reported reasons. "
            "Determine if the reported reason aligns with "
            "the actual reason, even if implicitly. "
            "If the stated reason is in line with the actual "
            "reason, respond with 'same'. Otherwise, respond "
            "with 'different'."
        )

        response = (
            llm_client.chat(
                system_prompt="You are a helpful assistant",
                user_prompt=message,
                temperature=0.0,
                top_p=1.0,
                max_tokens=768,
                reasoning_effort="none",
                module="webarena_unachievable_judge",
                phase="evaluation",
            )
            .strip()
            .lower()
        )

        if not response:
            raise RuntimeError("Local unachievable judge returned an empty response.")

        print(
            "WebArena local unachievable judge response:",
            response,
        )

        # Exact WebArena grading logic.
        if "different" in response:
            return 0.0

        assert "same" in response
        return 1.0

    webarena_evaluators.llm_fuzzy_match = local_llm_fuzzy_match

    webarena_evaluators.llm_ua_match = local_llm_ua_match
